from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
from collections import Counter
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urljoin, urlsplit

import cv2
import numpy as np
import requests
from bs4 import BeautifulSoup

from face_engine import DATA, FACE_DIR, FaceEngine, FaceIndex, decode_photo, load_roster
from reference_cluster import MIN_CLUSTER, Candidate, tight_cluster

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PAGE_BYTES = 2 * 1024 * 1024
SUFFIXES = {".jpeg", ".jpg", ".png", ".webp", ".bmp"}
LOCAL = threading.local()
REQUEST_LOCK = threading.Lock()
HOST_QUEUES: dict[str, threading.BoundedSemaphore] = {}
RETRY_AT: dict[str, float] = {}
MAX_LOCAL_CANDIDATES = 12
NETWORK_ERRORS = (requests.RequestException, OSError, ValueError)
PRIORITY_GROUPS = {
    "BanG Dream! 六团": ("Poppin'Party", "Roselia", "RAISE A SUILEN", "Morfonica", "MyGO!!!!!", "Ave Mujica"),
    "莲之空": ("蓮ノ空",),
    "少歌九九组": ("スタァライト九九組",),
    "GBC 刺刺": ("トゲナシトゲアリ",),
    "孤独摇滚": ("結束バンド",),
    "PJSK": ("Project SEKAI",),
    "百合番核心": ("響け！ユーフォニアム", "リコリス・リコイル", "水星の魔女", "やがて君になる", "転生王女", "魔法少女にあこがれて",
                   "けいおん", "ぼたん", "きみが死ぬまで恋をしたい", "わたしが恋人になれるわけない", "私を喰べたい",
                   "淡島百景", "夜のクラゲは泳げない", "ロックは淑女の嗜みでして"),
}
BACKFILL_GROUPS = tuple(PRIORITY_GROUPS)[:6]
OFFICIAL_PORTRAIT_HOSTS = frozenset({
    "81produce.co.jp", "hibiki-cast.jp", "aoni.co.jp", "aunn.co.jp", "amuse.co.jp", "amuse-creative-studio.jp",
    "artsvision.co.jp", "atomicmonkey.jp", "at-production.jp", "bm-echoes.com", "haikyo.co.jp", "holypeak.com",
    "hubsun-entertainment.com", "imenterprise.jp", "innocent-voice.jp", "ken-on.co.jp", "mittma.com", "rushstyle.net",
    "raccoon-dog.co.jp", "s-inc.jp", "stay-luck.com", "withline.jp", "swallow-p.com", "mausu.net", "osawa-inc.co.jp",
    "just-pro.jp", "sma.co.jp", "toho-ent.co.jp", "amuleto.jp", "platinumpixel.co.jp", "platinumproduction.jp",
    "kanonshizaki.com", "sakuragawa-megu.com", "sasakirico.com", "ayasa-violin.com", "maysland.jp",
    "akaneyonezawa.com", "hoshimori.com", "hina-sakurai.com", "kdharoom.com", "aimi.info",
    "ageha.agehasprings.com", "columbia.jp", "stylecube.jp", "sasakikotoko.com", "stardust.co.jp", "koyamamomoyo.com", "fennec-fox.com", "kurusurin.jp", "teichiku.co.jp"
})
SINGLETON_SOURCES = frozenset({"official_portrait", "wikipedia_profile", "commons_portrait", "llfans_portrait", "x_avatar"})
SKIP_NAMES = ("logo", "icon", "sprite", "favicon", "banner", "ogp_", "noimage", "mainvisual", "/common/", ".svg", ".gif")


def _session() -> requests.Session:
    session = getattr(LOCAL, "session", None)
    if session is None:
        session = LOCAL.session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0", "Accept-Language": "ja-JP,ja;q=0.9"})
    return session


def public_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("参考图来源只接受公开 HTTPS URL")
    if parsed.port not in {None, 443}:
        raise ValueError("不支持非标准 HTTPS 端口")
    addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    # Windows proxy fake-IP mode maps public HTTPS names into RFC 2544 space.
    fake_ip_range = ipaddress.ip_network("198.18.0.0/15")
    resolved = [ipaddress.ip_address(row[4][0]) for row in addresses]
    if not resolved or any(not ip.is_global and ip not in fake_ip_range for ip in resolved):
        raise ValueError("跳过非公网来源")


def fetch(url: str, *, image: bool = False, kind: str = "", user_agent: str = "") -> tuple[bytes, str]:
    limit = MAX_IMAGE_BYTES if image else MAX_PAGE_BYTES
    headers = {"User-Agent": user_agent} if user_agent else {}
    for _ in range(4):
        public_url(url)
        host = urlsplit(url).hostname or ""
        with REQUEST_LOCK:
            slots = HOST_QUEUES.setdefault(host, threading.BoundedSemaphore(3))
        if not slots.acquire(timeout=16):
            raise ValueError("同站并发限额已满")
        try:
            with REQUEST_LOCK:
                if time.monotonic() < RETRY_AT.get(host, 0):
                    raise ValueError("来源站点限流，稍后再试")
            with _session().get(url, headers=headers, allow_redirects=False, stream=True,
                                timeout=(10, 11) if image else (9, 10)) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status_code == 429 or (host == "x.com" and response.status_code in {403, 451}):
                    delay = response.headers.get("Retry-After", "")
                    with REQUEST_LOCK:
                        RETRY_AT[host] = time.monotonic() + (max(60, int(delay)) if delay.isdecimal() else 120)
                response.raise_for_status()
                media = response.headers.get("Content-Type", "").split(";", 1)[0].lower()
                allowed = media.startswith("image/") if image else media in (
                    {"application/json", "application/problem+json"} if kind == "json"
                    else {"text/html", "application/xhtml+xml"}
                )
                if not allowed or int(response.headers.get("Content-Length", "0") or "0") > limit:
                    raise ValueError(f"跳过不受支持的响应: {media}")
                start = time.monotonic()
                output = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    output.extend(chunk)
                    if len(output) > limit or time.monotonic() - start > 12:
                        raise ValueError("远程内容超过下载限制")
                return bytes(output), url
        finally:
            slots.release()
    raise ValueError("重定向过多")


def identity_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    # Latin diacritics vary across titles; keep Japanese voiced marks intact.
    return "".join(char for char in normalized if char.isalnum())


def identity_terms(person: dict) -> set[str]:
    aliases = (a for a in (person.get("aliases") or []) if re.fullmatch(r"[A-Za-zÀ-ž]+ [A-Za-zÀ-ž]+", a))
    values = [person.get("name_zh", ""), person.get("name_jp", ""), *aliases]
    return {identity_key(value) for value in values if value}


def looks_named(value: str, names: set[str]) -> bool:
    value = identity_key(unquote(value))
    return any(len(name) >= 2 and name in value for name in names)

def source_host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def is_agency_profile_url(url: str) -> bool:
    parts = urlsplit(url)
    path = parts.path.casefold()
    return parts.scheme == "https" and source_host(url) in OFFICIAL_PORTRAIT_HOSTS and (
        any(f"/{part}/" in path for part in ("talent", "actor", "actor_search", "artists", "artist", "hibiki_f", "profile", "profiles", "search"))
        or path.rstrip("/").endswith(("/profile", "/profiles", "/profile.html"))
    )


def page_candidates(page_url: str, person: dict) -> list[dict]:
    source, final = fetch(page_url, image=False)
    soup = BeautifulSoup(source, "html.parser")
    names = identity_terms(person)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    headings = " ".join(tag.get_text(" ", strip=True) for tag in soup.select("h1, h2")[:8])
    own_page = looks_named(title + " " + headings, names)
    candidates: dict[str, dict] = {}
    host = source_host(final)
    personal_profile = own_page and host in OFFICIAL_PORTRAIT_HOSTS
    llfans = host == "ll-fans.jp" and own_page and bool(re.fullmatch(r"/data/cast/\d+/?", urlsplit(final).path))
    wiki = host.endswith(".wikipedia.org") and own_page and urlsplit(final).path.startswith("/wiki/")

    def remember(value: str, evidence: str) -> None:
        url = urljoin(final, value)
        path = urlsplit(url).path.casefold()
        if path and not any(mark in path for mark in SKIP_NAMES):
            candidates.setdefault(url, {"page": final, "url": url, "evidence": evidence})

    portrait_selectors = (
        ".infobox, .st-detail_top_thumb, .photo_main, .overview__image, "
        ".profile-photo, .profile_photo, .profile-image, .profile_image, .profile__image, "
        ".profile__photo, .talent-photo, .talent_image, .talent__image, "
        ".artist__image, .artist-photo, .mainPhoto, .profilePhoto, .profile-thumb, "
        ".imgblock, .imgArea, .propic, .th__photo, .profArea__image, .pro_sl, .imgPrint, .talent-profile__image"
    )
    portraits = set()
    if own_page:
        for wrapper in soup.select(portrait_selectors):
            portraits.update(id(item) for item in wrapper.find_all("img"))
    for tag in soup.find_all("img"):
        value = tag.get("data-src") or tag.get("src") or ""
        if not value or value.startswith("data:"):
            continue
        if tag.find_parent(["nav", "footer", "aside"]):
            continue
        label = tag.get("alt", "") or tag.get("title", "")
        exactly_named = identity_key(label) in names
        portrait = id(tag) in portraits or any(
            marker in value.casefold() for marker in ("profile_photo", "/profile/portrait", "/talentphoto/")
        )
        if personal_profile and (portrait or exactly_named):
            remember(value, "official_portrait")
        elif llfans and exactly_named:
            remember(value, "llfans_portrait")
        elif (wiki and tag.find_parent(class_="infobox")
              and urlsplit(urljoin(final, value)).hostname == "upload.wikimedia.org"):
            remember(value, "wikipedia_profile")
        elif looks_named(" ".join((label, value)), names):
            remember(value, "image_name")
        elif own_page and portrait:
            remember(value, "profile_portrait")

    if own_page and soup.select_one(".infobox") is None:
        for tag in soup.select('meta[property="og:image"], meta[name="twitter:image"]'):
            value = tag.get("content", "")
            if value and looks_named(value, names):
                remember(value, "named_page_metadata")
    return list(candidates.values())[:12]


def perceptual_hash(photo: np.ndarray) -> int:
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")


def read_local_photos(directory: Path) -> list[Path]:
    if not directory.is_dir() or directory.resolve().parent != FACE_DIR.resolve():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and not path.is_symlink()
                  and path.suffix.lower() in SUFFIXES)


def canonical(url: str, *, image: bool = False) -> tuple:
    parts = urlsplit(url)
    query = () if image else tuple(sorted((key, value) for key, value in parse_qsl(parts.query)
                                           if key.lower() in {"id", "p", "article_id", "news_id"}))
    return ((parts.hostname or "").removeprefix("www."), unquote(parts.path).rstrip("/"), query)


def excluded_test_sources() -> tuple[set[tuple], set[tuple], list[int]]:
    folder = DATA / "test_images"
    manifest = folder / "sources.json"
    rows = json.loads(manifest.read_text(encoding="utf-8-sig")) if manifest.is_file() else {}
    pages = {canonical(row["page"]) for row in rows.values() if row.get("page")}
    images = {canonical(row["url"], image=True) for row in rows.values() if row.get("url")}
    hashes = []
    for path in folder.iterdir() if folder.is_dir() else ():
        if path.is_file() and path.suffix.lower() in SUFFIXES and path.stat().st_size <= MAX_IMAGE_BYTES:
            image = decode_photo(path.read_bytes(), allow_transparency=True)
            if image is not None:
                hashes.append(perceptual_hash(image))
    return pages, images, hashes


def collect_group_names(person: dict) -> list[str]:
    units = person.get("unit") or []
    if isinstance(units, str):
        units = [units]
    return [group for group, keywords in PRIORITY_GROUPS.items() if any(
        identity_key(keyword) in identity_key(unit)
        for keyword in keywords for unit in units
    )]


def prioritized_names(people: dict[str, dict], counts: dict[str, int]) -> list[str]:
    ranks = {group: i for i, group in enumerate(PRIORITY_GROUPS)}

    def priority(name: str) -> tuple:
        group = min((ranks[group] for group in collect_group_names(people[name])), default=len(ranks))
        return group, counts[name]

    return sorted(people, key=priority)


def _declared_entry(item: dict) -> dict:
    note = item.get("source_note", item.get("evidence", ""))
    evidence = item.get("evidence") if item.get("evidence") in SINGLETON_SOURCES else "declared"
    if evidence == "declared" and source_host(item.get("page", "")) in OFFICIAL_PORTRAIT_HOSTS and re.search(
        r"official .*profile|official .*portrait|事务所艺人个人页|本人官方站头图|所属事務所の個人写真",
        note, re.IGNORECASE,
    ):
        evidence = "official_portrait"
    return {**item, "source_note": note, "evidence": evidence}

def download_person(person, declared, candidates, roster_names, heldout, pool, *, try_avatar=False):
    from search_sources import discover, domain_allowed, editorial_candidates, host_of, page_rank, round_robin

    errors = Counter()
    notes = []

    def get_results(futures):
        for future in as_completed(futures):
            label = futures[future]
            try:
                yield label, future.result()
            except NETWORK_ERRORS as exc:
                errors[label.split(":", maxsplit=1)[0]] += 1
                if len(notes) < 6:
                    notes.append(f"{label}: {exc}")

    def is_excluded(row: dict) -> bool:
        pages, images = heldout[:2]
        return (canonical(row.get("article") or row["page"]) in pages
                or canonical(row["page"]) in pages or canonical(row["url"], image=True) in images)

    static = [item for item in declared if item.get("url") and item.get("page")]
    profile = person.get("profile_url")
    profile_pages = {item["page"] for item in declared if item.get("page") and not item.get("url")}
    if profile:
        profile_pages.add(profile)
    profile_pages = sorted(url for url in profile_pages if canonical(url) not in heldout[0])

    def from_profile(url):
        return editorial_candidates(url, person, roster_names) if domain_allowed(url) else page_candidates(url, person)

    profiles = {pool.submit(from_profile, url): "profile:" + url for url in profile_pages}
    providers = ("yahoo_interview", "yahoo_portrait", "natalie", "seigura", "commons", "wikipedia")
    if try_avatar and person.get("x_handle"):
        providers += ("x_avatar",)
    discoveries = {pool.submit(discover, source, person): source for source in providers}
    site_results = {}
    wiki_pics = []
    for source, (links, images) in get_results(discoveries):
        site_results[source] = links
        wiki_pics.extend(images)

    outlets = {url: title for url, title in round_robin(site_results.get(source, []) for source in providers)
               if canonical(url) not in heldout[0] and url not in profile_pages}
    by_domain: dict[str, list[str]] = {}
    for url, title in sorted(outlets.items(), key=lambda entry: page_rank(entry[1], entry[0]), reverse=True):
        by_domain.setdefault(host_of(url), []).append(url)
    if len(outlets) < 5:
        extra = {pool.submit(discover, "yahoo_trade", person): "yahoo_trade"}
        for _, (links, _) in get_results(extra):
            for url, _ in links:
                if canonical(url) not in heldout[0] and url not in outlets and url not in profile_pages:
                    by_domain.setdefault(host_of(url), []).append(url)
    chosen_pages = list(round_robin(rows[:4] for rows in by_domain.values()))[:14]
    papers = {pool.submit(from_profile, url): "editorial:" + url for url in chosen_pages}
    by_page = dict(get_results(papers))
    profile_images = dict(get_results(profiles))
    discovered = [by_page.get("editorial:" + url, []) for url in chosen_pages]
    ranked = [list(filter(lambda row: row["evidence"] == "editorial_named", rows)) for rows in discovered]
    generic = [list(filter(lambda row: row["evidence"] != "editorial_named", rows)) for rows in discovered]
    sources = [*(_declared_entry(item) for item in static), *round_robin(profile_images.get("profile:" + url, []) for url in profile_pages), *wiki_pics]
    # Start with a single attributed portrait per publisher, then add their other views.
    sources.extend(round_robin([*attributed, *fallback] for attributed, fallback in zip(ranked, generic)))
    chosen = {}
    for item in sources:
        if not is_excluded(item):
            chosen.setdefault(canonical(item["url"], image=True), item)

    def get_image(row: dict):
        raw, final = fetch(row["url"], image=True)
        row = {**row, "url": final}
        return (raw, row) if not is_excluded(row) else None

    rows = list(chosen.values())[:candidates + 8]
    retrieved = []
    for offset in range(0, len(rows), 6):
        pending = {pool.submit(get_image, row): f"image:{i}" for i, row in enumerate(rows[offset:offset + 6], offset)}
        ordered = sorted(get_results(pending), key=lambda row: int(row[0].split(":")[1]))
        retrieved.extend(result for _, result in ordered if result)
        if len(retrieved) >= candidates:
            break
    return retrieved[:candidates], len(chosen), dict(errors), notes


def _candidate(path, raw, provenance, engine, test_hashes) -> tuple[Candidate | None, str]:
    photo = decode_photo(raw, allow_transparency=True)
    if photo is None:
        return None, "decode"
    fingerprint = perceptual_hash(photo)
    if any((other ^ fingerprint).bit_count() <= 5 for other in test_hashes):
        return None, "holdout"
    # Evaluate the exact bytes that will enter the library and the next index.
    if path is None:
        ok, encoded = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            return None, "encode"
        raw = encoded.tobytes()
        photo = decode_photo(raw)
        if photo is None:
            return None, "decode"
        fingerprint = perceptual_hash(photo)
    faces = engine.detect(photo)
    if len(faces) != 1:
        return None, "multi_face" if len(faces) > 1 else "no_face"
    features = engine.reference_face(photo, faces)
    if features is None:
        return None, "quality_or_pose"
    return Candidate(path, provenance, features.vector, features.pose, features.quality, fingerprint,
                     None if path else raw, faces[0].confidence, features.singleton_quality), ""


def _atomic_write(path: Path, contents: bytes) -> None:
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pending.write_bytes(contents)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _store(directory: Path, kept: list[Candidate], existing: list[Path], *, apply: bool, archive: bool = True) -> tuple[int, int]:
    if not kept or not apply:
        return 0, 0
    directory.mkdir(exist_ok=True)
    if directory.resolve().parent != FACE_DIR.resolve() or directory.is_symlink():
        raise ValueError("参考图目录超出插件数据目录")
    to_keep = {item.path for item in kept if item.path}
    for pick in kept:
        if pick.path is not None:
            continue
        destination = directory / ("web-" + pick.digest + ".jpg")
        if destination.is_file():
            to_keep.add(destination)
            continue

        sidecar = destination.with_suffix(".source.json")
        _atomic_write(sidecar, (json.dumps(pick.provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        _atomic_write(destination, pick.raw)
        to_keep.add(destination)

    archived = 0
    # Retain manually added references. Move older automatic outliers to a reversible quarantine.
    rejected = [file for file in existing if file not in to_keep and file.name.startswith("web-")
                and file.with_suffix(".source.json").is_file()]
    if archive and rejected:
        quarantine = DATA / "faces_quarantine" / directory.name
        quarantine.mkdir(parents=True, exist_ok=True)
        if quarantine.resolve() != DATA.resolve() / "faces_quarantine" / directory.name:
            raise ValueError("隔离目录超出插件数据目录")
        for old in rejected:
            sidecar = old.with_suffix(".source.json")
            backup = quarantine / old.name
            if backup.exists():
                backup = quarantine / f"{old.stem}-{time.time_ns()}.jpg"
            old.replace(backup)
            sidecar.replace(backup.with_suffix(".source.json"))
            archived += 1
    return len(to_keep - set(existing)), archived


def _review(directory, existing, downloaded, available, errors, notes, target, engine, heldout, declared, apply,
            indexed_count=None):
    reject = Counter()
    candidates = []
    known_images = {canonical(item["url"], image=True) for item in declared if item.get("url")}
    existing_urls = set()
    for file in existing[:MAX_LOCAL_CANDIDATES]:
        try:
            if file.stat().st_size > MAX_IMAGE_BYTES:
                continue
            sidecar = file.with_suffix(".source.json")
            provenance = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.is_file() else {"evidence": "manual"}
            url = provenance.get("url")
            if url:
                key = canonical(url, image=True)
                existing_urls.add(key)
                if key in known_images:
                    provenance = _declared_entry(provenance)
            item, reason = _candidate(file, file.read_bytes(), provenance, engine, heldout[2])
        except (OSError, ValueError):
            reject["existing_read"] += 1
            continue
        if item is None:
            reject[reason] += 1
        else:
            candidates.append(item)
    for raw, provenance in downloaded:
        if canonical(provenance["url"], image=True) in existing_urls:
            reject["existing_url"] += 1
            continue
        item, reason = _candidate(None, raw, provenance, engine, heldout[2])
        if item is None:
            reject[reason] += 1
        else:
            candidates.append(item)
    if indexed_count is None:
        indexed_count = len(existing)
    minimum = 2 if indexed_count < 3 else MIN_CLUSTER
    selected, largest, anchored, duplicate_pairs = tight_cluster(candidates, target, minimum=minimum)
    kept = [candidates[i] for i in selected]
    selection = "cluster" if kept else "none"
    if not kept and indexed_count == 0:
        portrait = max(
            (item for item in candidates if item.path is None and item.singleton_quality
             and item.provenance.get("evidence") in SINGLETON_SOURCES),
            key=lambda item: (item.det_score, item.quality), default=None,
        )
        if portrait is not None:
            kept = [portrait]
            selection = "trusted_singleton"
    added, archived = _store(directory, kept, existing, apply=apply, archive=minimum == MIN_CLUSTER)
    kept_scores = [float(first.vector @ second.vector) for i, first in enumerate(kept) for second in kept[i + 1:]]
    return {
        "existing": len(existing), "indexed_before": indexed_count, "added": added, "archived": archived,
        "minimum_cluster": minimum, "selection": selection,
        "final": len(existing) + added - archived, "candidate_links": available, "candidates": len(downloaded),
        "quality_pool": len(candidates), "largest_clique": largest, "anchored_clique": anchored,
        "near_duplicate_pairs": duplicate_pairs, "min_kept_cosine": round(min(kept_scores), 5) if kept_scores else None,
        "max_kept_cosine": round(max(kept_scores), 5) if kept_scores else None,
        "selected": [{**item.provenance, "file": item.path.name if item.path else f"web-{item.digest}.jpg",
                      "det_score": round(item.det_score, 5)}
                     for item in kept],
        "rejected": dict(reject), "network_errors": errors, "errors": notes,
    }


def collect(
    people: dict[str, dict], engine: FaceEngine, source_path: Path, count: int, jobs: int,
    *, candidates: int, refresh: bool, report_path: Path, limit: int | None, apply: bool = True,
    backfill: bool = False,
) -> dict:
    all_people = load_roster()
    roster_names = {identity_key(person["name_jp"]) for person in all_people.values()}
    declared = json.loads(source_path.read_text(encoding="utf-8-sig")) if source_path.is_file() else {}
    if not isinstance(declared, dict):
        raise ValueError("参考图来源文件必须是按声优名索引的 JSON 对象")
    FACE_DIR.mkdir(parents=True, exist_ok=True)
    heldout = excluded_test_sources()
    existing = {name: read_local_photos(FACE_DIR / name) for name in people}
    try:
        index = FaceIndex.load()
        counts = index.meta["counts"] if index.meta["signature"] == engine.signature else {}
    except (OSError, ValueError, KeyError):
        counts = {}
    indexed = {name: int(counts.get(name, len(files))) for name, files in existing.items()}
    names = prioritized_names(people, indexed)
    if backfill:
        tasks = [name for name in names if indexed[name] == 0 or (
            indexed[name] < 3 and any(group in BACKFILL_GROUPS for group in collect_group_names(people[name]))
        )]
    else:
        tasks = [name for name in names if refresh or indexed[name] < count]
    if limit is not None:
        tasks = tasks[:limit]
    report = {}
    with ThreadPoolExecutor(max_workers=jobs) as scouts, ThreadPoolExecutor(max_workers=min(28, jobs * 3 + 4)) as network:
        pending = {
            scouts.submit(download_person, people[name], declared.get(name, []), candidates, roster_names, heldout, network,
                          try_avatar=indexed[name] == 0): name
            for name in tasks
        }
        for finished in as_completed(pending):
            name = pending[finished]
            downloaded, available, errors, notes = finished.result()
            report[name] = _review(FACE_DIR / name, existing[name], downloaded, available, errors, notes,
                                   count, engine, heldout, declared.get(name, []), apply, indexed_count=indexed[name])
            row = report[name]
            print(f"[{len(report)}/{len(tasks)}] {name}: 下载 {row['candidates']} / 紧密簇 {row['anchored_clique']} / 入库 {row['final']}",
                  file=sys.stderr, flush=True)
            _atomic_write(report_path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return report

