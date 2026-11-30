from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from collections import deque
from datetime import datetime, timezone

from .console_base import LocalConsole
from pathlib import Path
from typing import Any, ClassVar

from maibot_sdk import HookHandler, MaiBotPlugin
from maibot_sdk.types import HookOrder

from .config import Settings
from .path_utils import bind, DATA_ENV, CONFIG_ENV, config_path

TOOLS = Path(__file__).resolve().with_name("face_tools.py")
PREFIX = "[本地声优认脸: "
FALLBACK_API = "com.fsqhn.image-searcher.local_seiyuu_silent_search"


def _selection(message: dict, groups: list[str], limit: int, max_size: int) -> tuple[str, list[tuple[int, str]]]:
    if message.get("platform") != "qq" or message.get("is_notify") or message.get("is_command"):
        return "", []
    info = message.get("message_info") or {}
    group = info.get("group_info") or {}
    group_id = str(group.get("group_id") or "")
    if not group_id or group_id not in groups:
        return "", []
    if str((info.get("user_info") or {}).get("user_id") or "") == message.get("account_id"):
        return "", []
    segments = message.get("raw_message")
    if not isinstance(segments, list):
        return "", []
    if any(
        isinstance(segment, dict) and segment.get("type") == "text"
        and str(segment.get("data") or "").startswith(PREFIX)
        for segment in segments
    ):
        return "", []
    results = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or segment.get("type") != "image":
            continue
        data = segment.get("binary_data_base64")
        if (
            isinstance(data, str) and 0 < len(data) <= ((max_size + 2) // 3) * 4
            and not data.startswith("R0lGOD")
        ):
            results.append((index, data))
            if len(results) == limit:
                break
    return group_id, results


def _compact(value: str, limit: int = 40) -> str:
    return " ".join(str(value).replace("[", "［").replace("]", "］").split())[:limit]


def _hint(results: dict) -> str:
    labels = []
    for face in results.get("faces", []):
        if not (face.get("accepted") or face.get("suspected")):
            continue
        row = face["person"]
        name = _compact(face["name"])
        slang = row.get("cn_slang") or []
        if not isinstance(slang, list):
            slang = []
        useful = list(dict.fromkeys(
            _compact(item, 20) for item in slang
            if isinstance(item, str) and item.strip()
            and item not in {row.get("name_zh"), row.get("name_jp")}
        ))
        # Chinese or mixed Chinese aliases take precedence over romanized short names.
        chinese = [item for item in useful if any("\u4e00" <= char <= "\u9fff" for char in item)]
        alias = "、".join((chinese or useful)[:3])
        units = row.get("unit") or []
        if isinstance(units, str):
            units = [units]
        unit = _compact(" / ".join(units[:2]))
        meme = _compact(row.get("cn_meme") or "", 16)
        details = [value for value in (f"圈内常叫: {alias}" if alias else "", f"所属{unit}" if unit else "", f"梗注: {meme}" if meme else "", f"相似度{face['similarity']:.2f}") if value]
        name = ("疑似" if face.get("suspected") else "") + name
        labels.append(f"第{face.get('position', len(labels)+1)}位 {name} ({', '.join(details)})")
    if not labels:
        return ""
    total = results.get('detected_faces', len(results.get('faces', [])))
    known = {f.get('position', i+1) for i, f in enumerate(results.get('faces', [])) if f.get('accepted') or f.get('suspected')}
    if total > 1:
        for i in range(1, min(total, 8)+1):
            if i not in known:
                labels.append(f'第{i}位 未识别')
        labels.sort(key=lambda text: int(text.split('位')[0][1:]))
    order = '左→右: ' if total > 1 else ''
    caution = '；疑似候选需结合发型/服装核实' if any(f.get('suspected') for f in results.get('faces', [])) else ''
    return f"{PREFIX}{order}{'; '.join(labels)}{caution}]"


def _annotate(message: dict, hints: dict[int, str]) -> dict:
    # Retain the original image's content so the normal visual description can still be refreshed.
    separated = []
    for index, segment in enumerate(message["raw_message"]):
        separated.append(segment)
        if index in hints:
            separated.append({"type": "text", "data": hints[index]})
    return {**message, "raw_message": separated}


class LocalSeiyuuFaceId(MaiBotPlugin):
    config_model: ClassVar[type[Settings]] = Settings

    def __init__(self) -> None:
        super().__init__()
        self._proc: asyncio.subprocess.Process | None = None
        self._startup: asyncio.Task | None = None
        self._work: asyncio.Task | None = None
        self._fallback: asyncio.Task | None = None
        self._worker_log = None
        self._retry_at = 0.0
        self._closed = False
        self._last_fallback = float("-inf")
        self._worker_settings = None
        self._console = None
        self._provider = "尚未就绪"
        self._recent = deque(maxlen=50)
        self._lifecycle = asyncio.Lock()

    def _engine_key(self):
        config = self.config.inference
        return (config.model, config.provider, config.det_size, config.cpu_threads)

    async def on_load(self) -> None:
        bind(self.ctx.paths.data_dir)
        self._engine_key()
        if self.config.plugin.enabled:
            self._ensure_worker()
        await self._refresh_console()
        self.ctx.logger.info("本地声优认脸已注册 chat.receive.after_process")

    async def on_unload(self) -> None:
        self._closed = True
        if self._console:
            await self._console.stop()
            self._console = None
        await self._stop()

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        del config_data, version
        if scope in {"self", "plugin"}:
            if not self.config.fallback.enabled and self._fallback and not self._fallback.done():
                self._fallback.cancel()
            if not self.config.plugin.enabled or (
                self._worker_settings is not None and self._engine_key() != self._worker_settings
            ):
                await self._stop()
            if self.config.plugin.enabled:
                self._retry_at = 0.0
                self._ensure_worker()
            await self._refresh_console()

    def _ensure_worker(self) -> None:
        if (
            self._closed or (self._proc and self._proc.returncode is None)
            or (self._startup and not self._startup.done()) or time.monotonic() < self._retry_at
        ):
            return
        self._startup = asyncio.create_task(self._start_worker())

    async def _start_worker(self) -> None:
        proc = None
        try:
            data = self.ctx.paths.data_dir
            interpreter = data / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if not interpreter.is_file():
                raise FileNotFoundError("请先按 README 运行 setup_runtime.py 安装隔离运行环境与权重")
            if self._worker_log is not None:
                self._worker_log.close()
            log_path = self.ctx.paths.runtime_dir / "face_worker.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._worker_log = log_path.open("w", encoding="utf-8")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = await asyncio.create_subprocess_exec(
                str(interpreter.resolve()), "-X", "utf8", "-u", str(TOOLS), "serve",
                limit=24 * 1024 * 1024,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=self._worker_log,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", DATA_ENV: str(data), CONFIG_ENV: str(config_path())},
                creationflags=flags,
            )
            status = json.loads(await asyncio.wait_for(proc.stdout.readline(), 30))
            if status.get("status") != "ready":
                raise RuntimeError("本地进程未就绪")
            self._proc = proc
            self._worker_settings = self._engine_key()
            self._provider = status["provider"]
            self.ctx.logger.info("本地声优模型已就绪: %s", status["provider"])
        except asyncio.CancelledError:
            await self._close_process(proc)
            raise
        except (OSError, RuntimeError, ValueError, TimeoutError) as error:
            self._retry_at = time.monotonic() + 60
            await self._close_process(proc)
            self.ctx.logger.warning("本地声优模型暂不可用: %s", error)

    @staticmethod
    async def _close_process(proc: asyncio.subprocess.Process | None) -> None:
        if proc and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()

    async def _stop(self) -> None:
        tasks = [task for task in (self._startup, self._work, self._fallback) if task and not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await self._close_process(self._proc)
        self._proc = self._startup = self._work = self._fallback = None
        self._worker_settings = None
        if self._worker_log is not None:
            self._worker_log.close()
            self._worker_log = None

    async def _infer(self, proc: asyncio.subprocess.Process, payload: dict) -> dict:
        try:
            proc.stdin.write(json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n")
            await asyncio.wait_for(proc.stdin.drain(), 60)
            response = json.loads(await asyncio.wait_for(proc.stdout.readline(), 120))
            if payload.get('action', 'infer') == 'infer':
                for image in response.get('images', []):
                    self._recent.appendleft({'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                                             'elapsed_ms': image.get('elapsed_ms'),
                                             'hits': [{'name': f['name'], 'score': f.get('similarity'), 'suspected': f.get('suspected', False)}
                                                      for f in image.get('faces', []) if f.get('accepted') or f.get('suspected')]})
            return response
        except (OSError, ValueError, TimeoutError) as exc:
            await self._close_process(proc)
            self._retry_at = time.monotonic() + 30
            self.ctx.logger.warning("本地推理进程中断: %s", exc)
            return {}

    @HookHandler(
        "chat.receive.after_process",
        name="local_seiyuu_annotate",
        description="为白名单群的照片附加本地声优相似度提示",
        order=HookOrder.LATE,
        timeout_ms=1600,
    )
    async def annotate(self, message: Any = None, **kwargs: Any):
        cfg = self.config
        if not cfg.plugin.enabled or not isinstance(message, dict):
            return {}
        group_id, selected = _selection(message, cfg.plugin.groups, cfg.inference.max_images, cfg.inference.max_image_mb * 1024 * 1024)
        if not selected:
            return {}
        if not self._proc or self._proc.returncode is not None:
            self._ensure_worker()
            return {}
        if self._work and not self._work.done():
            return {}
        self._work = asyncio.create_task(self._infer(self._proc, {
            "images": [data for _, data in selected],
            "threshold": cfg.inference.threshold,
            "margin": cfg.inference.margin,
            "max_faces": cfg.inference.max_faces,
            "options": cfg.inference.model_dump(),
        }))
        try:
            outcome = await asyncio.wait_for(asyncio.shield(self._work), cfg.inference.max_wait_ms / 1000)
        except TimeoutError:
            return {}
        if outcome.get("status") != "ok":
            return {}
        hints = {}
        missed = []
        for (index, data), match in zip(selected, outcome["images"]):
            text = _hint(match)
            if text:
                hints[index] = text
            elif match.get("faces"):
                missed.append(data)
        if missed:
            self._schedule_fallback(group_id, missed[0])
        if not hints:
            return {}
        return {"modified_kwargs": {**kwargs, "message": _annotate(message, hints)}}

    async def _refresh_console(self):
        async with self._lifecycle:
            if self._console:
                await self._console.stop()
                self._console = None
            if not self.config.console.enabled or not self.config.plugin.enabled or self._closed:
                return
            console = LocalConsole(self.config.console.port, Path(__file__).with_name('console.html'), self._console_dispatch)
            try:
                await console.start()
                self._console = console
            except OSError as exc:
                self.ctx.logger.warning("识图管理台启动失败（识图继续工作）: %s", exc)

    async def _request(self, payload):
        if self._closed or not self.config.plugin.enabled:
            raise RuntimeError('识图插件已关闭')
        if self._startup and not self._startup.done():
            await asyncio.wait_for(asyncio.shield(self._startup), 35)
        if not self._proc or self._proc.returncode is not None:
            self._ensure_worker()
            raise RuntimeError('本地推理进程尚未就绪，请稍后重试')
        if self._work and not self._work.done():
            raise RuntimeError('推理进程忙，请稍后重试')
        self._work = asyncio.create_task(self._infer(self._proc, payload))
        try:
            return await asyncio.wait_for(asyncio.shield(self._work), 125)
        except asyncio.CancelledError:
            # Do not abandon a mutable operation during plugin unload.
            self._work.cancel()
            await self._close_process(self._proc)
            raise

    async def _console_dispatch(self, operation, body):
        allowed = {'status', 'test', 'references', 'reference_image', 'upload_reference', 'delete_reference', 'edit_person', 'rebuild'}
        if operation not in allowed:
            raise ValueError('未知接口')
        if operation == 'status' and (not self._proc or self._proc.returncode is not None):
            return {'provider': self._provider, 'state': '启动中或已关闭', 'recent': list(self._recent)}
        if operation == 'rebuild':
            return self._console.background(self._request({'action': 'rebuild'}))
        if operation == 'test':
            cfg = self.config.inference
            result = await self._request({'action': 'infer', 'images': [body.get('image', '')],
                                          'threshold': cfg.threshold, 'margin': cfg.margin, 'max_faces': cfg.max_faces,
                                          'options': {**cfg.model_dump(), 'max_wait_ms': max(cfg.max_wait_ms, 800)}})
            for image in result.get('images', []):
                image['hint'] = _hint(image)
            return result
        # Never let the browser override the worker operation.
        result = await self._request({**body, 'action': operation})
        if operation == 'status':
            result['recent'] = list(self._recent)
        return result

    def _schedule_fallback(self, group_id: str, data: str) -> None:
        config = self.config.fallback
        now = time.monotonic()
        if (
            not config.enabled or (self._fallback and not self._fallback.done())
            or now - self._last_fallback < config.cooldown_seconds
        ):
            return
        self._last_fallback = now
        self._fallback = asyncio.create_task(self._call_fallback(group_id, data))

    async def _call_fallback(self, group_id: str, data: str) -> None:
        try:
            result = await asyncio.wait_for(self.ctx.api.call(
                FALLBACK_API, version="1", group_id=group_id, image_base64=data,
            ), 100)
            self.ctx.logger.debug("本地识图兜底完成: %s", result.get("status", "unknown") if isinstance(result, dict) else "unknown")
        except (OSError, RuntimeError, TimeoutError) as error:
            self.ctx.logger.debug("静默搜图跳过: %s", error)


def create_plugin() -> LocalSeiyuuFaceId:
    return LocalSeiyuuFaceId()
