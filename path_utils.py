"""Instance-local paths; bundled templates are read-only distribution assets."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
PLUGIN_ID = json.loads((BASE / '_manifest.json').read_text(encoding='utf-8'))['id']
DATA_ENV = 'SEIYUU_FACE_DATA_DIR'
CONFIG_ENV = 'SEIYUU_FACE_CONFIG'
TEMPLATE = 'seiyuu_roster.json'


def data_dir() -> Path:
    override = os.environ.get(DATA_ENV)
    if override:
        return Path(override).expanduser().resolve()
    instance = os.environ.get('MAIBOT_INSTANCE_DIR')
    if instance:
        return Path(instance).expanduser().resolve() / 'data' / 'plugins' / PLUGIN_ID
    if BASE.parent.name == 'plugins':
        return BASE.parent.parent / 'data' / 'plugins' / PLUGIN_ID
    return BASE / 'data'


def config_path() -> Path:
    path = Path(os.environ.get(CONFIG_ENV, str(BASE / 'config.toml'))).expanduser()
    if path.is_file():
        return path
    return BASE / 'config.example.toml'


def initialize(directory: Path | None = None) -> Path:
    target = Path(directory).resolve() if directory is not None else data_dir()
    target.mkdir(parents=True, exist_ok=True)
    destination = target / TEMPLATE
    if not destination.exists():
        # Exclusive creation avoids overwriting a user's concurrent manual import.
        try:
            with destination.open('xb') as output, (BASE / TEMPLATE).open('rb') as source:
                shutil.copyfileobj(source, output)
        except FileExistsError:
            pass
    return target


def bind(directory: Path) -> Path:
    os.environ[DATA_ENV] = str(Path(directory).resolve())
    return initialize(directory)
