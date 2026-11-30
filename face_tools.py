from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import statistics
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from face_engine import (
    DATA, DIMENSION, FACE_DIR, INDEX, ROSTER, FaceEngine, FaceIndex, decode_photo, load_roster, put_index, read_inference,
)

MAX_BYTES = 8 * 1024 * 1024
VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + '.bak'))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_photo(path: Path, limit: int = MAX_BYTES) -> bytes:
    with path.open("rb") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise ValueError("图片超过读取上限")
    return value


def reference_files(people: dict[str, dict]):
    for name in people:
        directory = FACE_DIR / name
        if not directory.is_dir() or directory.resolve().parent != FACE_DIR.resolve():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_symlink() and path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
                yield name, path


def build(engine: FaceEngine, people: dict[str, dict], *, force: bool, index_path: Path = INDEX) -> dict:
    if index_path.exists() and not force:
        try:
            old = FaceIndex.load(index_path)
        except (ValueError, KeyError, OSError):
            old = None
    else:
        old = None
    old_signature = old.meta.get("signature", {}) if old is not None else {}
    compatible = old_signature == engine.signature
    # Policy 3 only widens which poses qualify and leaves alignment and embeddings intact.
    reuse_older = (old_signature.get("reference_policy"), engine.signature["reference_policy"]) == (2, 3)
    same_embeddings = compatible or (reuse_older and all(
        old_signature.get(key) == value for key, value in engine.signature.items() if key != "reference_policy"
    ))
    embedding_cache = {entry["sha256"]: vec for entry, vec in zip(old.entries, old.vectors)} if same_embeddings else {}
    rejected_cache = set(old.meta.get("rejected_sha256", [])) if compatible else set()
    paths = []
    owners: dict[str, set[str]] = {}
    rejected = {}
    for name, path in reference_files(people):
        relative = path.relative_to(FACE_DIR).as_posix()
        try:
            digest = hashlib.sha256(read_photo(path)).hexdigest()
        except (ValueError, OSError) as exc:
            rejected[relative] = str(exc)
            continue
        owners.setdefault(digest, set()).add(name)
        paths.append((name, path, digest, relative))

    used = set()
    reused = 0
    entries = []
    vectors = []
    current_rejected = set()
    by_name = dict.fromkeys(people, 0)
    for name, path, digest, relative in paths:
        if len(owners[digest]) > 1:
            rejected[relative] = "相同文件存在于多个身份目录"
            continue
        if digest in used:
            continue
        used.add(digest)
        try:
            if digest in embedding_cache:
                vector = embedding_cache[digest]
                reused += 1
            elif digest in rejected_cache:
                vector = None
            else:
                raw = read_photo(path)
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("建库中源文件变更，下次重试")
                photo = decode_photo(raw, allow_transparency=True)
                vector = engine.reference(photo, engine.detect(photo)) if photo is not None else None
        except (OSError, ValueError) as exc:
            rejected[relative] = str(exc)
            continue
        if vector is None:
            current_rejected.add(digest)
            rejected[relative] = "未通过单人、姿态或清晰度检查"
            continue
        vectors.append(vector)
        entries.append({"name": name, "file": relative, "sha256": digest})
        by_name[name] += 1
    meta = {
        "schema": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "signature": engine.signature,
        "dimension": DIMENSION,
        "roster_size": len(people),
        "identities": sum(value > 0 for value in by_name.values()),
        "vectors": len(vectors),
        "reused": reused,
        "counts": by_name,
        "people": {name: people[name] for name, count in by_name.items() if count},
        "rejected": rejected,
        "rejected_sha256": sorted(current_rejected),
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    put_index(np.asarray(vectors, dtype=np.float32).reshape((-1, DIMENSION)), entries, meta, index_path)
    if index_path.resolve() == INDEX.resolve():
        save_json(DATA / "meta.json", meta)
    return {key: meta[key] for key in ("roster_size", "identities", "vectors", "reused")} | {"rejected": len(rejected)}


class IndexReader:
    def __init__(self, engine: FaceEngine) -> None:
        self.engine = engine
        self._stamp = None
        self._roster_stamp = None
        self._index = None

    def current(self) -> FaceIndex | None:
        try:
            stamp = INDEX.stat().st_mtime_ns
        except FileNotFoundError:
            self._stamp = None
            self._index = None
            return None
        if stamp != self._stamp:
            index = FaceIndex.load()
            signature = index.meta.get("signature", {})
            self._index = index if all(signature.get(key) == value for key, value in self.engine.signature.items()
                                       if key != "reference_policy") else None
            self._stamp = stamp
        if self._index is not None:
            roster_stamp = ROSTER.stat().st_mtime_ns
            if roster_stamp != self._roster_stamp:
                people = load_roster()
                self._index.meta['people'] = {n: people[n] for n in self._index.names if n in people}
                self._roster_stamp = roster_stamp
        return self._index


def recognize_batch(request, engine, index):
    started = time.perf_counter()
    options = {**getattr(engine, 'settings', {}), **request.get('options', {})}
    budget = float(options.get('max_wait_ms', 170))
    results = []
    for content in request['images'][:8]:
        remaining = budget - (time.perf_counter() - started) * 1000
        if remaining <= 0:
            results.append({'status': 'budget_exhausted', 'faces': []})
            continue
        if not isinstance(content, str) or len(content) > 23 * 1024 * 1024:
            raise ValueError('无效图片内容或图片超过大小限制')
        raw = base64.b64decode(content, validate=True)
        if len(raw) > 16 * 1024 * 1024:
            results.append({'status': 'skipped', 'faces': []})
            continue
        results.append(index.recognize(raw, engine, request['threshold'], request['margin'], request['max_faces'],
                                       options={**options, 'max_wait_ms': remaining}))
    return results


def serve() -> None:
    out = sys.stdout

    def send(value: dict) -> None:
        print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), file=out, flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        engine = FaceEngine(read_inference())
        reader = IndexReader(engine)
        send({"status": "ready", "provider": engine.provider})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get('action', 'infer') != 'infer':
                    from admin import dispatch
                    send(dispatch(request, engine, reader, build))
                    continue
                index = reader.current()
                if index is None or not index.names:
                    send({"status": "empty_index"})
                    continue
                results = recognize_batch(request, engine, index)
                send({"status": "ok", "images": results})
            except (TypeError, ValueError, OSError, KeyError) as exc:
                send({"status": "error", "error": str(exc)})


def benchmark(engine: FaceEngine, args, *, index: FaceIndex | None = None, expected: dict | None = None) -> dict:
    index = index if index is not None else IndexReader(engine).current()
    if index is None or not index.names:
        raise ValueError("当前权重对应的特征库为空，请先建库")
    settings = read_inference()
    tests = []
    for file in args.images:
        raw = read_photo(file, int(settings["max_image_mb"]) * 1024 * 1024)
        digest = hashlib.sha256(raw).hexdigest()
        durations = []
        for _ in range(args.repeat):
            started = time.perf_counter()
            result = index.recognize(
                raw, engine, settings["threshold"], settings["margin"], settings["max_faces"],
                expected.get(file.name) if expected else None,
            )
            durations.append((time.perf_counter() - started) * 1000)
        exact = any(entry["sha256"] == digest for entry in index.entries)
        tests.append({
            "file": str(file),
            "same_file_in_index": exact,
            "elapsed_ms": [round(ms, 2) for ms in durations],
            "median_ms": round(statistics.median(durations), 2),
            **({"expected": expected[file.name]} if expected and file.name in expected else {}),
            **result,
        })
    return {"provider": engine.provider, "signature": engine.signature, "tests": tests}


COMPARISON_FIXTURES = {
    "aimi-holdout.jpg": ["爱美"],
    "ayasa-holdout.jpg": ["伊藤彩沙"],
    "kudo-holdout.jpg": ["工藤晴香"],
    "roselia-portrait-0021.jpg": ["工藤晴香", "樱川惠"],
    "roselia-photo-0034.jpg": ["工藤晴香", "樱川惠"],
    "roselia-illustration.jpg": [],
}


def model_comparison(args, settings: dict) -> dict:
    paths = {model: DATA / f"comparison-{model}.npz" for model in ("buffalo_s", "buffalo_l")}
    people = load_roster()
    indices = {}
    builds = {}
    for model, path in paths.items():
        engine = FaceEngine({**settings, "model": model, "provider": "directml"})
        if engine.provider != "DmlExecutionProvider":
            raise RuntimeError(f"{model} 未能使用 DirectML，无法完成 GPU 对比")
        builds[model] = build(engine, people, force=False, index_path=path)
        indices[model] = FaceIndex.load(path)
        del engine

    fingerprints = [
        {(entry["file"], entry["sha256"]) for entry in index.entries} for index in indices.values()
    ]
    common_photos = set.intersection(*fingerprints)
    if not common_photos:
        raise ValueError("两套权重没有共同可用的参考图")

    results = {}
    for model, index in indices.items():
        matching = [i for i, row in enumerate(index.entries) if (row["file"], row["sha256"]) in common_photos]
        shared = FaceIndex(index.vectors[matching], [index.entries[i] for i in matching], index.meta)
        engine = FaceEngine({**settings, "model": model, "provider": "directml"})
        if engine.provider != "DmlExecutionProvider":
            raise RuntimeError(f"{model} 测试时 DirectML 不可用")
        results[model] = benchmark(engine, args, index=shared, expected=COMPARISON_FIXTURES)
        del engine

    small, large = (results[model] for model in ("buffalo_s", "buffalo_l"))
    sample_deltas = []
    for first, second in zip(small["tests"], large["tests"]):
        if first["same_file_in_index"] or second["same_file_in_index"]:
            raise ValueError(f"测试图已在参考索引中: {first['file']}")
        for i, name in enumerate(first.get("expected", [])):
            left = first["faces"][i] if len(first["faces"]) == len(first["expected"]) else {}
            right = second["faces"][i] if len(second["faces"]) == len(first["expected"]) else {}
            score_s, score_l = left.get("expected_similarity"), right.get("expected_similarity")
            sample_deltas.append({
                "file": Path(first["file"]).name, "left_to_right": i + 1, "name": name,
                "buffalo_s": score_s, "buffalo_l": score_l,
                "delta": None if score_s is None or score_l is None else round(score_l - score_s, 6),
                "accepted_s": left.get("accepted", False) and left.get("name") == name,
                "accepted_l": right.get("accepted", False) and right.get("name") == name,
                "incorrect_s": left.get("accepted", False) and left.get("name") != name,
                "incorrect_l": right.get("accepted", False) and right.get("name") != name,
                "median_s_ms": first["median_ms"], "median_l_ms": second["median_ms"],
            })

    deltas = [row["delta"] for row in sample_deltas if row["delta"] is not None]
    mean = round(statistics.mean(deltas), 6) if deltas else None
    maxima = {model: max(max(row["elapsed_ms"]) for row in outcome["tests"])
              for model, outcome in results.items()}
    lost_matches = sum(row["accepted_s"] and not row["accepted_l"] for row in sample_deltas)
    def unexpected(outcome):
        return sum(sum(face["accepted"] for face in sample["faces"]) for sample in outcome["tests"]
                   if "expected" in sample and len(sample["faces"]) != len(sample["expected"]))

    new_errors = sum(row["incorrect_l"] and not row["incorrect_s"] for row in sample_deltas)
    new_errors += max(0, unexpected(large) - unexpected(small))
    gained_matches = sum(row["accepted_l"] and not row["accepted_s"] for row in sample_deltas)
    improves = mean is not None and mean > 0 and (gained_matches > 0 or mean >= 0.03)
    use_large = bool(len(deltas) >= 4 and improves and maxima["buffalo_l"] <= 120
                     and not lost_matches and not new_errors)
    return {
        "shared_references": len(common_photos), "builds": builds,
        "samples": sample_deltas, "max_ms": maxima, "mean_known_face_delta": mean,
        "gained_matches": gained_matches, "lost_matches": lost_matches, "new_incorrect_matches": new_errors,
        "recommendation": "buffalo_l" if use_large else "buffalo_s", "benchmarks": results,
    }


def coverage(meta: dict, people: dict, before: dict | None = None) -> dict:
    from references import PRIORITY_GROUPS, collect_group_names

    groups = {**{name: [] for name in PRIORITY_GROUPS}, "全名单": list(people)}
    for name, person in people.items():
        for group in collect_group_names(person):
            groups[group].append(name)

    def stats(names: list[str], counts: dict) -> dict:
        values = [counts.get(name, 0) for name in names]
        return {"people": len(values), "covered": sum(number > 0 for number in values),
                "singletons": sum(number == 1 for number in values),
                "at_least_two": sum(number >= 2 for number in values),
                "at_least_three": sum(number >= 3 for number in values),
                "at_least_five": sum(number >= 5 for number in values), "photos": sum(values)}

    return {
        "groups": {group: {"after": stats(names, meta["counts"]), **(
            {"before": stats(names, before["counts"])} if before else {}
        )} for group, names in groups.items()},
        "people": meta["counts"],
        "model": meta["signature"]["model"],
        "built_at": meta["built_at"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="声优参考图和本地特征库")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    builder = commands.add_parser("build")
    builder.add_argument("--force", action="store_true")
    collector = commands.add_parser("collect")
    collector.add_argument("--name", action="append")
    collector.add_argument("--count", type=int, choices=range(5, 9), default=5)
    collector.add_argument("--jobs", type=int, choices=range(1, 13), default=8)
    collector.add_argument("--candidates", type=int, choices=range(12, 21), default=20)
    collector.add_argument("--backfill", action="store_true", help="优先补六个重点企划不足三张的人，其余只补空缺")
    collector.add_argument("--refresh", action="store_true", help="重新评估已有达标图库")
    collector.add_argument("--limit", type=int, help="仅处理优先队列中的指定人数")
    collector.add_argument("--dry-run", action="store_true", help="采集和聚类并生成报告，不写入参考图库")
    collector.add_argument("--sources", type=Path, default=DATA / "reference_sources.json")
    collector.add_argument("--report", type=Path, default=DATA / "collect_report.json")
    tester = commands.add_parser("test")
    tester.add_argument("images", nargs="+", type=Path)
    tester.add_argument("--repeat", type=int, choices=range(1, 21), default=3)
    tester.add_argument("--provider", choices=("auto", "cpu", "cuda", "directml"))
    tester.add_argument("--report", type=Path)
    comparison = commands.add_parser("compare", help="使用同一批合格参考图对比两套 DirectML 权重")
    comparison.add_argument("images", nargs="+", type=Path)
    comparison.add_argument("--repeat", type=int, choices=range(3, 21), default=5)
    comparison.add_argument("--report", type=Path, default=DATA / "model-comparison-stage2.json")
    reporter = commands.add_parser("coverage", help="按优先企划统计已发布索引")
    reporter.add_argument("--before", type=Path)
    reporter.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "serve":
        serve()
        return

    if args.command == "compare":
        result = model_comparison(args, read_inference())
        save_json(args.report, result)
        print(json.dumps({key: value for key, value in result.items() if key != "benchmarks"},
                         ensure_ascii=False, indent=2))
        return
    if args.command == "coverage":
        before = json.loads(args.before.read_text(encoding="utf-8-sig")) if args.before else None
        result = coverage(FaceIndex.load().meta, load_roster(), before)
        if args.report:
            save_json(args.report, result)
        print(json.dumps(result["groups"], ensure_ascii=False, indent=2))
        return

    settings = read_inference()
    if args.command == "test" and args.provider:
        settings["provider"] = args.provider
    engine = FaceEngine(settings)
    if args.command == "test":
        result = benchmark(engine, args)
        if args.report:
            save_json(args.report, result)
    elif args.command == "collect":
        from references import collect

        people = load_roster()
        if args.name:
            people = {name: people[name] for name in args.name}
        if args.limit is not None and args.limit < 1:
            parser.error("--limit 必须为正数")
        report = collect(people, engine, args.sources, args.count, args.jobs, candidates=args.candidates,
                         refresh=args.refresh, report_path=args.report, limit=args.limit, apply=not args.dry_run,
                         backfill=args.backfill)
        save_json(args.report, report)
        result = {
            "requested": len(report),
            "downloaded_candidates": sum(row["candidates"] for row in report.values()),
            "added": sum(row["added"] for row in report.values()),
            "archived": sum(row["archived"] for row in report.values()),
            "trusted_singletons": sum(row["selection"] == "trusted_singleton" and row["added"] > 0 for row in report.values()),
            "with_references": sum(row["final"] > 0 for row in report.values()),
            "target_reached": sum(row["final"] >= args.count for row in report.values()),
        }
    else:
        result = build(engine, load_roster(), force=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
