from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

MIN_SIMILARITY = 0.45
DUPLICATE_SIMILARITY = 0.95
MIN_CLUSTER = 5
ANCHOR_EVIDENCE = {
    "declared", "manual", "profile_portrait", "image_name", "named_page_metadata",
    "wikipedia_profile", "commons_attributed", "commons_portrait", "official_portrait", "llfans_portrait", "x_avatar",
}


@dataclass
class Candidate:
    path: Path | None
    provenance: dict
    vector: np.ndarray
    pose: float
    quality: float
    fingerprint: int
    raw: bytes | None = None
    det_score: float = 0.0
    singleton_quality: bool = False

    @property
    def article(self) -> str:
        return self.provenance.get("article") or self.provenance.get("page", "")

    @property
    def host(self) -> str:
        return (urlsplit(self.article).hostname or "").removeprefix("www.")

    @property
    def proof(self) -> int:
        evidence = self.provenance.get("evidence")
        return 2 if evidence in ANCHOR_EVIDENCE else int(evidence in {"editorial_named", "editorial_interview"})

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()[:16] if self.raw else self.path.stem


def tight_cluster(items: list[Candidate], target: int, *, minimum: int = MIN_CLUSTER) -> tuple[list[int], int, int, int]:
    if not items:
        return [], 0, 0, 0
    vectors = np.stack([candidate.vector for candidate in items])
    similarities = vectors @ vectors.T
    adjacent = []
    near_duplicates = 0
    for i, item in enumerate(items):
        neighbors = 0
        for j, other in enumerate(items):
            if i == j:
                continue
            close = similarities[i, j] > DUPLICATE_SIMILARITY or (item.fingerprint ^ other.fingerprint).bit_count() <= 5
            if close:
                near_duplicates += 1
            if not close and similarities[i, j] >= MIN_SIMILARITY:
                neighbors |= 1 << j
        adjacent.append(neighbors)

    best = []
    largest = 0
    best_key = ()

    def indices(bits):
        while bits:
            bit = bits & -bits
            bits ^= bit
            yield bit.bit_length() - 1

    def visit(chosen: list[int], remaining: int, excluded: int) -> None:
        nonlocal best, largest, best_key
        if len(chosen) + remaining.bit_count() < max(len(best), 1):
            return
        if not remaining and not excluded:
            largest = max(largest, len(chosen))
            rows = [items[i] for i in chosen]
            strong = [row for row in rows if row.proof >= 2]
            named_hosts = {row.host for row in rows if row.proof >= 1 and row.host}
            directly_named = minimum == 2 and sum(row.provenance.get("evidence") == "editorial_named" for row in rows) >= 2
            if len(chosen) < minimum or not (strong or len(named_hosts) >= 2 or directly_named):
                return
            key = (len(chosen), len(strong), len(named_hosts), len({row.host for row in rows if row.host}),
                   sum(row.quality for row in rows))
            if key > best_key:
                best_key = key
                best = chosen
            return
        pivot = max(indices(remaining | excluded), key=lambda i: (remaining & adjacent[i]).bit_count())
        for node in indices(remaining & ~adjacent[pivot]):
            bit = 1 << node
            visit([*chosen, node], remaining & adjacent[node], excluded & adjacent[node])
            remaining ^= bit
            excluded |= bit

    visit([], (1 << len(items)) - 1, 0)
    if not best:
        return [], largest, 0, near_duplicates // 2

    # Keep a named anchor first, then use appearance distance, head angle, and source variety.
    pool = set(best)
    selected = [max(best, key=lambda i: (items[i].proof, items[i].path is not None, items[i].quality, -i))]
    pool.difference_update(selected)
    while pool and len(selected) < target:
        pages = {items[i].article for i in selected}
        hosts = {items[i].host for i in selected}

        def variety(i: int) -> tuple[float, float, int]:
            item = items[i]
            distance = 1 - max(float(similarities[i, j]) for j in selected)
            pose = min(abs(item.pose - items[j].pose) for j in selected)
            diversity = (0.15 if item.article not in pages else 0.0) + (0.08 if item.host not in hosts else 0.0)
            return (distance + 0.30 * pose + diversity, item.quality, -i)

        chosen = max(pool, key=variety)
        pool.remove(chosen)
        selected.append(chosen)
    return selected, largest, len(best), near_duplicates // 2

