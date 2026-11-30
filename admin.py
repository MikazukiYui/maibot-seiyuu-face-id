"""Worker-only reference administration. No shell, network, or arbitrary paths."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from face_engine import DATA, FACE_DIR, INDEX, ROSTER, decode_photo, load_roster


def backup(path: Path):
    if path.exists():
        target = path.with_name(path.name + '.' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.bak')
        shutil.copy2(path, target)
        return target


def directory(name: str):
    if name not in load_roster():
        raise ValueError('声优不在本地名单中')
    folder = FACE_DIR / name
    if folder.resolve().parent != FACE_DIR.resolve() or folder.is_symlink() or folder.is_junction():
        raise ValueError('拒绝目录跳转')
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def reference_path(name, filename):
    folder = directory(name)
    if not filename or Path(filename).name != filename or '/' in filename or '\\' in filename:
        raise ValueError('无效参考图文件名')
    path = folder / filename
    if path.is_symlink() or path.is_junction() or path.resolve().parent != folder.resolve():
        raise ValueError('拒绝路径跳转')
    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
        raise ValueError('不支持的图片格式')
    return path


def status(index, engine):
    people = load_roster()
    counts = index.meta.get('counts', {}) if index else {}
    return {'provider': engine.provider, 'model': engine.signature['model'], 'roster_size': len(people),
            'identities': sum(counts.get(n, 0) > 0 for n in people), 'vectors': len(index.entries) if index else 0,
            'missing': [n for n in people if not counts.get(n, 0)], 'counts': counts,
            'people': list(people.values()), 'roster_sha256': hashlib.sha256(ROSTER.read_bytes()).hexdigest()}


def dispatch(request, engine, reader, rebuild):
    action = request.get('action')
    index = reader.current()
    if action == 'status':
        return status(index, engine)
    if action == 'rebuild':
        backup(INDEX)
        backup(DATA / 'meta.json')
        result = rebuild(engine, load_roster(), force=False)
        reader.current()
        return {'status': 'ok', **result}
    name = str(request.get('name', ''))
    folder = directory(name)
    if action == 'references':
        return {'files': [p.name for p in sorted(folder.iterdir()) if p.is_file() and not p.is_symlink()
                          and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}]}
    if action == 'reference_image':
        raw = reference_path(name, request['file']).read_bytes()
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError('参考图超过 8 MB')
        return {'image': base64.b64encode(raw).decode('ascii')}
    if action == 'delete_reference':
        path = reference_path(name, request['file'])
        if not path.is_file():
            raise ValueError('参考图不存在')
        backup(path)
        path.unlink()
        return {'status': 'ok', 'needs_rebuild': True}
    if action == 'upload_reference':
        raw = base64.b64decode(request['image'], validate=True)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError('图片超过 8 MB')
        photo = decode_photo(raw, allow_transparency=True)
        ref = engine.reference_face(photo, engine.detect(photo)) if photo is not None else None
        if ref is None:
            raise ValueError('需要清晰、姿态合格的单人脸参考图')
        own = [v for e, v in zip(index.entries, index.vectors) if e['name'] == name] if index else []
        indexed_files = {e['file'] for e in index.entries} if index else set()
        for pending in sorted(folder.glob('manual_*.jpg')):
            if pending.relative_to(FACE_DIR).as_posix() in indexed_files:
                continue
            pending_raw = pending.read_bytes()
            pic = decode_photo(pending_raw)
            seed = engine.reference_face(pic, engine.detect(pic)) if pic is not None else None
            if seed is not None:
                own.append(seed.vector)
        # A new reference must join a mutually consistent pair of existing references,
        # or its sole seed. A name with no seed requires strict singleton quality.
        if own:
            scores = np.asarray(own) @ ref.vector
            if float(scores.max()) > .95:
                raise ValueError('与已有参考人脸近重复（相似度 > 0.95）')
            neighbors = np.flatnonzero(scores >= .45)
            supported = bool(len(neighbors)) if len(own) == 1 else any(
                float(own[int(a)] @ own[int(b)]) >= .45
                for i, a in enumerate(neighbors) for b in neighbors[i+1:])
            if not supported:
                raise ValueError('未能加入相似度 >= 0.45 的自一致人脸簇，请核对身份')
        elif not ref.singleton_quality:
            raise ValueError('首次入库需要高质量单人正脸；请换一张更清晰的照片')
        digest = hashlib.sha256(raw).hexdigest()
        # Save normalized pixels: do not retain EXIF or active/mislabelled uploaded content.
        from PIL import Image
        path = folder / ('manual_' + digest[:20] + '.jpg')
        if path.exists():
            raise ValueError('这张图片已存在')
        Image.fromarray(photo[:, :, ::-1]).save(path, 'JPEG', quality=95)
        return {'status': 'ok', 'file': path.name, 'needs_rebuild': True}
    if action == 'edit_person':
        people_raw = ROSTER.read_bytes()
        if request.get('roster_sha256') != hashlib.sha256(people_raw).hexdigest():
            raise ValueError('名单已被其他操作修改，请刷新后重试')
        slang = request.get('cn_slang')
        meme = request.get('cn_meme')
        if (not isinstance(slang, list) or len(slang) > 20 or any(not isinstance(x, str) or not 0 < len(x.strip()) <= 30 for x in slang)
                or not isinstance(meme, str) or len(meme) > 25 or any(ord(c) < 32 for c in meme + ''.join(slang))):
            raise ValueError('外号最多 20 条、每条 30 字；梗注最多 25 字，不允许控制字符')
        rows = json.loads(people_raw.decode('utf-8-sig'))
        for row in rows:
            if row['name_zh'] == name:
                row.update(cn_slang=list(dict.fromkeys(x.strip() for x in slang)), cn_meme=meme.strip())
        backup(ROSTER)
        temporary = ROSTER.with_name('.seiyuu_roster.' + str(os.getpid()) + '.tmp')
        try:
            temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            # Compare again immediately before committing an atomic replacement.
            if ROSTER.read_bytes() != people_raw:
                raise ValueError('名单并发变更，已取消写入')
            os.replace(temporary, ROSTER)
        finally:
            temporary.unlink(missing_ok=True)
        if index:
            index.meta['people'].update({name: next(r for r in rows if r['name_zh'] == name)})
        return {'status': 'ok', 'roster_sha256': hashlib.sha256(ROSTER.read_bytes()).hexdigest()}
    raise ValueError('未知管理操作')
