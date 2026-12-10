"""colab-neon: one resumable, hardware-adaptive LLM workspace for any Colab accelerator.

State lives under ``$NEON_HOME`` (default ``/content/colab-neon/state`` on Colab,
``~/.local/share/colab-neon`` on a laptop).  Nothing here imports torch/JAX, so
``import neon`` is always cheap and never fails on a machine without accelerators.
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_HOME",
    "default_home",
    "home",
    "ensure_home",
    "models_root",
    "jobs_root",
    "logs_root",
]

DEFAULT_HOME = Path("/content/colab-neon/state")
_FALLBACK_HOME = (
    Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    / "colab-neon"
)


def default_home() -> Path:
    """Return the configured state directory without creating it."""
    env = os.environ.get("NEON_HOME")
    if env:
        return Path(env).expanduser()
    if Path("/content").is_dir():
        return DEFAULT_HOME
    return _FALLBACK_HOME


def home() -> Path:
    """The state directory (``NEON_HOME``), possibly not existing yet."""
    return default_home()


def ensure_home() -> Path:
    h = home()
    h.mkdir(parents=True, exist_ok=True)
    return h


def models_root() -> Path:
    p = ensure_home() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def jobs_root(name: str = "default") -> Path:
    p = ensure_home() / "jobs" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def logs_root() -> Path:
    p = ensure_home() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p
