"""Filesystem locations (overridable via environment variables)."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
RESOURCES_DIR = PACKAGE_DIR / "resources"
DEFAULT_PLAYBOOK = Path(os.getenv("CONTRACTGUARD_PLAYBOOK", RESOURCES_DIR / "default_playbook.yaml"))
DATA_DIR = Path(os.getenv("CONTRACTGUARD_DATA_DIR", PACKAGE_DIR.parents[1] / "data"))
