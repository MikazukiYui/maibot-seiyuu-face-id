from __future__ import annotations

import hashlib
import json
import os
import tomllib
import time
import shutil
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from path_utils import BASE as PLUGIN, data_dir, config_path, initialize
DATA = data_dir()
ROSTER = DATA / 'seiyuu_roster.json'
INDEX = DATA / "face_index.npz"
FACE_DIR = DATA / "faces_db"
DIMENSION = 512
MIN_FACE_SIDE = 42
MAX_PIXELS = 24_000_000
MODEL_FILES = {
    "buffalo_s": ("det_500m.onnx", "w600k_mbf.onnx"),
    "buffalo_l": ("det_10g.onnx", "w600k_r50.onnx"),
}
REFERENCE_POLICY = 3


def read_inference() -> dict:
    with config_path().open("rb") as source:
        return tomllib.load(source)["inference"]


def load_roster(path: Path | None = None) -> dict[str, dict]:
    if path is None:
        initialize(DATA)
        path = ROSTER
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    people = {}
    for row in rows:
        name = row["name_zh"].strip()
        if (
            not name or name.endswith(".") or name in {".", ".."}
            or any(char in name for char in '<>:"/\\|?*')
            or any(ord(char) < 32 for char in name)
            or name.casefold() in {previous.casefold() for previous in people}
        ):
            raise ValueError(f"重复或无效的目录名: {name!r}")
        people[name] = row
    return people


def decode_photo(raw: bytes, *, allow_transparency: bool = False) -> np.ndarray | None:
    """Fast header checks precede decode, including marked/animated sticker formats."""
    if not raw or raw.startswith((b"GIF87a", b"GIF89a")):
        return None
    try:
        with Image.open(BytesIO(raw)) as image:
            width, height = image.size
            if (
                width * height > MAX_PIXELS or min(width, height) < 80
                or getattr(image, "is_animated", False)
                or (not allow_transparency and ("A" in image.getbands() or "transparency" in image.info))
            ):
                return None
            if getattr(image, "format", "") == "JPEG":
                image.draft("RGB", (1120, 1120))
            image = ImageOps.exif_transpose(image)
            image.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
            if allow_transparency and ("A" in image.getbands() or "transparency" in image.info):
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, "white")
                background.paste(rgba, mask=rgba.getchannel("A"))
                image = background
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (ValueError, OSError, Image.DecompressionBombError):
        return None


@dataclass
class FaceDetection:
    box: np.ndarray
    landmarks: np.ndarray
    confidence: float


@dataclass
class ReferenceFace:
    vector: np.ndarray
    pose: float
    quality: float
    singleton_quality: bool


class FaceEngine:
    def __init__(self, settings: dict) -> None:
        import onnxruntime as ort
        from insightface import model_zoo
        from insightface.utils.face_align import norm_crop

        cv2.setNumThreads(1)
        self.settings = settings.copy()
        self.retry_cost_ms = 45.0
        model = settings["model"]
        self.size = int(settings["det_size"])
        self._norm_crop = norm_crop
        detector, recognizer = (DATA / "models" / model / name for name in MODEL_FILES[model])
        if not all(file.is_file() for file in (detector, recognizer)):
            raise FileNotFoundError(f"缺少 {model} 权重，请先运行 setup_runtime.py")
        self.signature = {
            "model": model,
            "det_size": self.size,
            "reference_policy": REFERENCE_POLICY,
            "weights_sha256": [],
        }
        for file in (detector, recognizer):
            with file.open("rb") as stream:
                self.signature["weights_sha256"].append(hashlib.file_digest(stream, "sha256").hexdigest())

        available = ort.get_available_providers()
        names = {
            "cpu": "CPUExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "directml": "DmlExecutionProvider",
        }
        requested = settings.get("provider", "auto")
        ordered = (
            [name for name in ("CUDAExecutionProvider", "DmlExecutionProvider") if name in available]
            if requested == "auto" else [names[requested]]
        )
        error = None
        for provider in dict.fromkeys([*ordered, "CPUExecutionProvider"]):
            if provider not in available:
                continue
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(settings.get("cpu_threads", 4))
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_mem_pattern = provider != "DmlExecutionProvider"
            providers = list(dict.fromkeys([provider, "CPUExecutionProvider"]))
            try:
                self.detector = model_zoo.get_model(str(detector), providers=providers, sess_options=options)
                self.recognizer = model_zoo.get_model(str(recognizer), providers=providers, sess_options=options)
                self.detector.prepare(ctx_id=0, input_size=(self.size, self.size), det_thresh=0.62)
                self.recognizer.prepare(ctx_id=0)
                self.detector.detect(np.zeros((self.size, self.size, 3), dtype=np.uint8))
                if settings.get('adaptive_detection', True) and self.size < 640:
                    started = time.perf_counter()
                    self.detector.detect(np.zeros((640, 640, 3), dtype=np.uint8), input_size=(640, 640))
                    self.retry_cost_ms = max(25.0, (time.perf_counter() - started) * 1000)
                self.recognizer.get_feat(np.zeros((112, 112, 3), dtype=np.uint8))
                self.provider = self.detector.session.get_providers()[0]
                if provider != "CPUExecutionProvider" and (
                    self.provider != provider or self.recognizer.session.get_providers()[0] != provider
                ):
                    continue
                return
            except Exception as exc:
                error = exc
        raise RuntimeError("无法初始化 InsightFace 模型") from error

    def detect(self, photo: np.ndarray, size: int | None = None) -> list[FaceDetection]:
        boxes, landmarks = self.detector.detect(photo, input_size=(size, size) if size else None, max_num=0)
        return [
            FaceDetection(box[:4], points, float(box[4]))
            for box, points in zip(boxes, landmarks if landmarks is not None else [])
        ]

    @staticmethod
    def plausible(face: FaceDetection) -> bool:
        x1, y1, x2, y2 = face.box
        eyes = np.linalg.norm(face.landmarks[0] - face.landmarks[1])
        return bool(
            min(x2 - x1, y2 - y1) >= MIN_FACE_SIDE
            and 0.20 * (x2 - x1) <= eyes <= 0.80 * (x2 - x1)
        )

    def embedding(self, photo: np.ndarray, face: FaceDetection) -> np.ndarray:
        return self._embedding_from_crop(self._norm_crop(photo, landmark=face.landmarks, image_size=112))

    def _embedding_from_crop(self, aligned: np.ndarray) -> np.ndarray:
        vector = np.asarray(self.recognizer.get_feat(aligned), dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if vector.shape != (DIMENSION,) or not np.isfinite(norm) or norm <= 0:
            raise ValueError("InsightFace 返回了无效的 512 维向量")
        return vector / norm

    def reference(self, photo: np.ndarray, faces: list[FaceDetection]) -> np.ndarray | None:
        candidate = self.reference_face(photo, faces)
        return candidate.vector if candidate else None

    def reference_face(self, photo: np.ndarray, faces: list[FaceDetection]) -> ReferenceFace | None:
        if len(faces) != 1:
            return None
        face = faces[0]
        if not self.plausible(face) or face.confidence < 0.72:
            return None
        left, right, nose, mouth_left, mouth_right = face.landmarks
        eye_vector = right - left
        eye_distance = np.linalg.norm(eye_vector)
        lateral = float(np.dot(nose - (left + right) * 0.5, eye_vector) / (eye_distance ** 2))
        if (
            abs(lateral) > 0.36 or abs(eye_vector[1]) > 0.50 * eye_distance
            or (mouth_left[1] + mouth_right[1]) / 2 <= nose[1]
        ):
            return None
        aligned = self._norm_crop(photo, landmark=face.landmarks, image_size=112)
        sharpness = cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
        if sharpness < 22.0:
            return None
        quality = face.confidence + 0.10 * min(float(sharpness) / 100, 1.0)
        # A singleton needs a clearer, more frontal crop than each member of a corroborated cluster.
        side = min(face.box[2] - face.box[0], face.box[3] - face.box[1])
        singleton_quality = bool(
            face.confidence >= 0.75 and abs(lateral) <= 0.18
            and side >= 72 and sharpness >= 30
        )
        return ReferenceFace(self._embedding_from_crop(aligned), lateral, quality, singleton_quality)


class FaceIndex:
    def __init__(self, vectors: np.ndarray, entries: list[dict], meta: dict) -> None:
        self.vectors = vectors
        self.entries = entries
        self.meta = meta
        self.names = list(dict.fromkeys(entry["name"] for entry in entries))
        lookup = {name: i for i, name in enumerate(self.names)}
        self.groups = np.array([lookup[entry["name"]] for entry in entries], dtype=np.intp)

    @classmethod
    def load(cls, path: Path = INDEX) -> FaceIndex:
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"].astype(np.float32, copy=False)
            entries = json.loads(data["entries"].item())
            meta = json.loads(data["meta"].item())
        if (
            vectors.shape != (len(entries), DIMENSION) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=0.005)
        ):
            raise ValueError("特征库向量损坏")
        return cls(vectors, entries, meta)

    def match(self, vector: np.ndarray, threshold: float, margin: float, expected_name: str | None = None,
              *, gray_threshold: float = 0.43, gray_margin: float = 0.05, gray_enabled: bool = True) -> dict:
        scores = np.full(len(self.names), -np.inf, dtype=np.float32)
        np.maximum.at(scores, self.groups, self.vectors @ vector)
        if not len(scores):
            return {"name": None, "similarity": None, "accepted": False}
        best = int(np.argmax(scores))
        score = float(scores[best])
        runner_up = float(np.max(np.delete(scores, best))) if len(scores) > 1 else None
        match = {
            "name": self.names[best],
            "similarity": round(score, 6),
            "runner_up": None if runner_up is None else round(runner_up, 6),
            "accepted": score >= threshold and (runner_up is None or score - runner_up >= margin),
        }
        match['suspected'] = bool(gray_enabled and gray_threshold <= score < threshold
                                  and (runner_up is None or score - runner_up >= gray_margin))
        match['margin'] = round(score - runner_up, 6) if runner_up is not None else None
        match['top3'] = [{'name': self.names[int(i)], 'similarity': round(float(scores[i]), 6)}
                         for i in np.argsort(scores)[::-1][:3]]
        if expected_name is not None:
            match["expected_name"] = expected_name
            match["expected_similarity"] = (
                round(float(scores[self.names.index(expected_name)]), 6) if expected_name in self.names else None
            )
        return match

    def recognize(
        self, raw: bytes, engine: FaceEngine, threshold: float, margin: float, max_faces: int,
        expected: list[str] | None = None,
        *, options: dict | None = None,
    ) -> dict:
        started = time.perf_counter()
        cfg = {**getattr(engine, 'settings', {}), **(options or {})}
        photo = decode_photo(raw)
        if photo is None:
            return {"status": "skipped", "faces": []}
        initial = engine.detect(photo)
        needs_retry = not initial or any(min(f.box[2]-f.box[0], f.box[3]-f.box[1]) < 96
                                         and f.confidence < 0.80 for f in initial)
        retried = False
        elapsed = (time.perf_counter() - started) * 1000
        budget = float(cfg.get('max_wait_ms', 170))
        if (cfg.get('adaptive_detection', True) and max(photo.shape[:2]) >= 1000 and needs_retry
                and engine.size < 640 and budget - elapsed > getattr(engine, 'retry_cost_ms', 45) + 25):
            retry_started = time.perf_counter()
            initial = engine.detect(photo, size=640) or initial
            engine.retry_cost_ms = max(25.0, (time.perf_counter() - retry_started) * 1000)
            retried = True
        faces = [face for face in initial if engine.plausible(face)]
        faces.sort(key=lambda face: float((face.box[0] + face.box[2]) * 0.5))
        results = []
        for i, face in enumerate(faces[:max_faces]):
            expected_name = expected[i] if expected and len(faces) == len(expected) else None
            if i and (time.perf_counter() - started) * 1000 >= budget:
                break
            result = self.match(engine.embedding(photo, face), threshold, margin, expected_name,
                                gray_threshold=cfg.get('gray_threshold', .43), gray_margin=cfg.get('gray_margin', .05),
                                gray_enabled=cfg.get('gray_enabled', True))
            result['position'] = i + 1
            result["bbox"] = [round(float(v)) for v in face.box]
            result["detection_score"] = round(face.confidence, 4)
            if result["accepted"] or result['suspected']:
                result["person"] = self.meta["people"][result["name"]]
            results.append(result)
        return {"status": "ok", "faces": results, 'detected_faces': len(faces), 'retried_640': retried,
                'width': photo.shape[1], 'height': photo.shape[0],
                'elapsed_ms': round((time.perf_counter() - started) * 1000, 2)}


def put_index(vectors: np.ndarray, entries: list[dict], meta: dict, path: Path = INDEX) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                vectors=vectors,
                entries=json.dumps(entries, ensure_ascii=False),
                meta=json.dumps(meta, ensure_ascii=False),
            )
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + '.bak'))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
