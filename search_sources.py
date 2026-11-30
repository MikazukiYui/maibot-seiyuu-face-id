from __future__ import annotations

import json
import re
from collections.abc import Iterable
from urllib.parse import quote, urlencode, urljoin, urlsplit

from bs4 import BeautifulSoup

from references import fetch, identity_key, identity_terms, is_agency_profile_url, looks_named

EDITORIAL = (
    "natalie.mu", "seigura.com", "animatetimes.com", "famitsu.com",
    "realsound.jp", "encount.press", "crank-in.net", "oricon.co.jp", "walkerplus.com",
    "lisani.jp", "billboard-japan.com", "spice.eplus.jp", "prtimes.jp", "townwork.net",
    "ddnavi.com", "mantan-web.jp", "times.abema.tv", "wpb.shueisha.co.jp",
    "animeanime.jp", "animedia.jp", "cho-animedia.jp", "animageplus.jp",
    "news.kingrecords.co.jp", "bushiroad-music.com", "bang-dream.com", "lovelive-anime.jp",
    "press.moview.jp", "thetv.jp", "akiba-souken.com", "anime-recorder.com",
    "cinematoday.jp", "hobby.dengeki.com", "moca-news.net", "4gamer.net", "1st-generation.com",
    "guitarmagazine.jp", "bassmagazine.jp", "stagegear.jp", "shimamura.co.jp", "seimaga.jp",
    "vocalmagazine.jp", "skream.jp", "utapass.auone.jp", "universal-music.co.jp",
)
WIKI_UA = "LocalSeiyuuFaceId/1.1 (local reference curation; MediaWiki Action API; Python requests)"
ARTICLE_SELECTORS = (
    "article, [itemprop='articleBody'], .articleBody, .article-body, .article__body, .post_content, "
    ".post-content, .article-content, .article__content, .NA_article, .article-detail, "
    ".entry-content, .entry__body, .news-content, .news_detail, .main-editor-content, .content-main, main"
)
INTERVIEW_WORDS = ("インタビュー", "対談", "撮り下ろし", "撮りおろし", "アー写", "アーティスト写真", "宣材写真", "写真集", "声優図鑑")
SKIP_BRANCHES = ("related", "recommend", "ranking", "sidebar", "footer", "widget", "ad-banner")
SKIP_TEXT = ("ロゴ", "バナー", "アニメビジュアル", "キービジュアル", "キャラクターイラスト", "イラスト", "商品画像")
MEDIA_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def search_url(base: str, **params: object) -> str:
    return base + "?" + urlencode(params)


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").removeprefix("www.").lower()


def visible_text(tag) -> str:
    return tag.get_text(" ", strip=True) if tag else ""


def domain_allowed(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and any(
        host_of(url) == domain or host_of(url).endswith("." + domain) for domain in EDITORIAL
    )


def result_links(raw: bytes, base: str, person: dict) -> list[tuple[str, str]]:
    soup = BeautifulSoup(raw, "html.parser")
    names = identity_terms(person)
    results = {}
    for link in soup.find_all("a", href=True):
        url = urljoin(base, link["href"]).split("#")[0]
        title = visible_text(link)
        if not (domain_allowed(url) or is_agency_profile_url(url)) or not looks_named(title, names):
            continue
        path = urlsplit(url).path
        if not path or path.startswith(("/tag/", "/search", "/keyword", "/tags/")) or "search.yahoo" in url:
            continue
        results.setdefault(url, title)
    return list(results.items())[:15]


def discover(provider: str, person: dict) -> tuple[list[tuple[str, str]], list[dict]]:
    name = person["name_jp"]
    if provider.startswith("yahoo"):
        suffix = {
            "yahoo_interview": "声優 インタビュー",
            "yahoo_portrait": "アー写 写真",
            "yahoo_trade": "声優 インタビュー (site:animatetimes.com OR site:famitsu.com OR site:seigura.com)",
        }[provider]
        # Short stage names need project context to avoid namesakes.
        units = person.get("unit") or []
        if len(identity_key(name)) <= 3 or name.isascii():
            suffix += f' "{(units if isinstance(units, str) else next(iter(units), "")).strip()}"' if units else ""
        url = search_url("https://search.yahoo.co.jp/search", p=f'"{name}" {suffix}')
        data, final = fetch(url)
        return result_links(data, final, person), []
    if provider == "natalie":
        url = search_url("https://natalie.mu/search", query=name)
        data, final = fetch(url)
        return result_links(data, final, person), []
    if provider == "seigura":
        data, _ = fetch(search_url("https://seigura.com/wp-json/wp/v2/search", search=name, per_page=12), kind="json")
        return [
            (row["url"], row["title"]) for row in json.loads(data)
            if domain_allowed(row.get("url", "")) and looks_named(row.get("title", ""), identity_terms(person))
        ], []
    if provider == "x_avatar":
        return [], official_x_avatar(person)
    return [], wikimedia(person, provider)


def official_x_avatar(person: dict) -> list[dict]:
    handle = (person.get("x_handle") or "").strip().lstrip("@")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,15}", handle):
        return []
    raw, final = fetch(f"https://x.com/{handle}")
    if host_of(final) not in {"x.com", "twitter.com"} or urlsplit(final).path.strip("/").casefold() != handle.casefold():
        return []
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.select_one('meta[property="og:title"]')
    canonical = soup.select_one('link[rel="canonical"], meta[property="og:url"]')
    profile = canonical.get("href", canonical.get("content", "")) if canonical else ""
    canonical_matches = host_of(profile) in {"x.com", "twitter.com"} and urlsplit(profile).path.strip("/").casefold() == handle.casefold()
    if not canonical_matches and not (title and re.search(
        rf"(?<![\w@])@{re.escape(handle)}(?![\w])", title.get("content", ""), re.IGNORECASE
    )):
        return []
    for tag in soup.select('meta[property="og:image"], meta[name="twitter:image"]'):
        value = urlsplit(tag.get("content", ""))
        if value.scheme == "https" and value.hostname == "pbs.twimg.com" and value.path.startswith("/profile_images/"):
            return [{"page": final, "url": value.geturl(), "evidence": "x_avatar"}]
    return []


def wikimedia(person: dict, provider: str) -> list[dict]:
    japanese = person["name_jp"]
    names = identity_terms(person)
    if provider == "wikipedia":
        endpoint = "https://ja.wikipedia.org/w/api.php"
        params = dict(titles=japanese, redirects=1, prop="pageimages|info", pithumbsize=960, piprop="thumbnail", inprop="url")
    else:
        aliases = person.get("aliases") or []
        roman = next((a for a in aliases if re.fullmatch(r"[A-Za-zÀ-ž]+ [A-Za-zÀ-ž]+", a)), "")
        terms = f'"{japanese}"' + (f' OR "{roman}"' if roman else "")
        endpoint = "https://commons.wikimedia.org/w/api.php"
        params = dict(generator="search", gsrnamespace=6, gsrsearch=f"({terms}) filetype:bitmap", gsrlimit=6,
                      prop="imageinfo", iiprop="url|mime|extmetadata", iiurlwidth=960)
    query = search_url(endpoint, action="query", format="json", formatversion=2, **params)
    data, _ = fetch(query, kind="json", user_agent=WIKI_UA)
    candidates = []
    for page in json.loads(data).get("query", {}).get("pages", []):
        title = page.get("title", "")
        if provider == "wikipedia":
            if identity_key(title) not in names:
                continue
            image = page.get("thumbnail", {}).get("source")
            origin = page.get("fullurl") or "https://ja.wikipedia.org/wiki/" + quote(title)
            if image and "/commons/" in image:
                candidates.append({"page": origin, "url": image, "evidence": "wikipedia_profile"})
        else:
            for image in page.get("imageinfo", []):
                metadata = image.get("extmetadata", {})
                name_proof = " ".join([title, metadata.get("ImageDescription", {}).get("value", ""),
                                       metadata.get("Categories", {}).get("value", "")])
                if image.get("mime") not in {"image/jpeg", "image/png", "image/webp"} or not looks_named(name_proof, names):
                    continue
                url = image.get("thumburl") or image.get("url")
                if url:
                    candidates.append({
                        "page": image["descriptionurl"], "url": url,
                        "evidence": "commons_portrait" if looks_named(title, names) else "commons_attributed",
                        "license": metadata.get("LicenseShortName", {}).get("value", ""),
                        "credit": BeautifulSoup(metadata.get("Artist", {}).get("value", ""), "html.parser").get_text(" ", strip=True)[:200],
                    })
    return candidates


def image_url(tag, base: str) -> str:
    srcset = tag.get("data-srcset") or tag.get("srcset") or ""
    sized = []
    for item in srcset.split(","):
        parts = item.strip().rsplit(" ", 1)
        if len(parts) == 2 and re.fullmatch(r"\d+w", parts[1]):
            sized.append((int(parts[1][:-1]), parts[0]))
    if sized:
        width, value = min(sized, key=lambda item: (item[0] < 600, abs(item[0] - 960)))
        if width >= 360:
            return urljoin(base, value)
    for key in ("data-original", "data-lazy-src", "data-src", "src"):
        value = tag.get(key, "")
        if value and not value.startswith(("data:", "blob:")):
            return urljoin(base, value)
    return ""


def subject_headline(headline: str, person: dict, roster_names: set[str]) -> bool:
    names = identity_terms(person)
    if not looks_named(headline, names):
        return False
    # A short name can be a substring of another actor's name.
    headline_id = identity_key(headline)
    if any(len(other) >= 4 and other in headline_id and not any(other in name for name in names)
           for other in roster_names):
        return False
    return not any(token in headline for token in ("×", "＆", "、ほか", "集合写真", "座談会"))


def blocked_image(url: str, caption: str) -> bool:
    path = urlsplit(url).path.casefold()
    return (not url.startswith("https://") or any(mark in path for mark in
            ("logo", "sprite", "favicon", "noimage", "bnr_", "banner", "/common/", ".gif", ".svg", ".pdf"))
            or any(word in caption for word in SKIP_TEXT))


def editorial_candidates(url: str, person: dict, roster_names: set[str], *, follow_gallery: bool = True) -> list[dict]:
    data, final = fetch(url)
    if not domain_allowed(final):
        return []
    soup = BeautifulSoup(data, "html.parser")
    names = identity_terms(person)
    heading = visible_text(soup.find("h1"))
    title = heading if looks_named(heading, names) else visible_text(soup.title)
    solo = subject_headline(title, person, roster_names)
    subject_evidence = "editorial_interview" if any(word in title for word in INTERVIEW_WORDS) else "editorial_subject"
    article = next((node for selector in ARTICLE_SELECTORS.split(", ") if (node := soup.select_one(selector))), soup)
    candidates = {}

    def remember(value: str, evidence: str) -> None:
        if value and value not in candidates:
            candidates[value] = {"page": final, "url": value, "evidence": evidence}

    section = ""
    for tag in article.find_all(["h2", "h3", "h4", "img"], limit=150):
        if tag.name != "img":
            section = visible_text(tag)
            continue
        ancestry = list(tag.parents)
        if any(part.name in {"nav", "aside", "footer"} or any(
            fragment in " ".join(part.get("class", [])).casefold() for fragment in SKIP_BRANCHES
        ) for part in ancestry if part.name):
            continue
        value = image_url(tag, final)
        figure = tag.find_parent("figure")
        caption = " ".join([tag.get("alt", ""), tag.get("title", ""),
                            visible_text(figure.find("figcaption")) if figure else ""])
        if blocked_image(value, caption):
            continue
        if subject_headline(caption, person, roster_names):
            remember(value, "editorial_named")
        elif host_of(final) == "stagegear.jp" and subject_headline(section, person, roster_names):
            remember(value, "editorial_named")
        elif solo and not any(n in identity_key(caption) for n in roster_names - names if len(n) >= 4):
            remember(value, subject_evidence)
    if solo:
        for tag in soup.select('meta[property="og:image"], meta[name="twitter:image"]'):
            value = urljoin(final, tag.get("content", "")) if tag.get("content") else ""
            if not blocked_image(value, ""):
                remember(value, subject_evidence)
        if follow_gallery and len(candidates) < 8:
            galleries = []
            for link in article.find_all("a", href=True, limit=100):
                value = urljoin(final, link["href"])
                text = visible_text(link)
                if host_of(value) == host_of(final) and value != final and any(
                    keyword in text for keyword in ("フォトギャラリー", "撮り下ろし写真", "撮りおろしカット", "画像一覧")
                ):
                    galleries.append(value)
            for value in dict.fromkeys(galleries):
                try:
                    for row in editorial_candidates(value, person, roster_names, follow_gallery=False):
                        candidates.setdefault(row["url"], {**row, "article": final})
                except (OSError, ValueError):
                    pass
                break
    return sorted(candidates.values(), key=lambda row: row["evidence"] != "editorial_named")[:12]


def page_rank(title: str, url: str) -> tuple[int, int]:
    own_source = host_of(url) in {"natalie.mu", "seigura.com", "animatetimes.com", "famitsu.com"}
    return (4 if is_agency_profile_url(url) else sum(word in title for word in INTERVIEW_WORDS), int(own_source))


def round_robin(groups: Iterable[list]) -> Iterable:
    pending = [iter(group) for group in groups if group]
    while pending:
        active = []
        for group in pending:
            value = next(group, None)
            if value is not None:
                yield value
                active.append(group)
        pending = active

