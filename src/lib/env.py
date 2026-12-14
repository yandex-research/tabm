# NOTE: this file must not import anything from lib.

from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1]
_PROJECT_DIR = _SRC_DIR.parent

assert (_SRC_DIR / 'pixi.toml').exists(), (
    'The source tree must contain src/pixi.toml'
)


def get_project_dir() -> Path:
    return _PROJECT_DIR


def get_cache_dir() -> Path:
    path = _PROJECT_DIR / 'data' / 'cache'
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir() -> Path:
    return _PROJECT_DIR / 'data'


def get_exp_dir() -> Path:
    return _PROJECT_DIR / 'results' / 'raw' / 'runs'
