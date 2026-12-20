"""Guard the developer tooling against version drift."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ruff_pin_matches_pre_commit_rev():
    """`uv run ruff` and the pre-commit hook (local and CI) must be the same ruff.

    Different ruff versions format and lint differently, so a drift makes
    `make lint` and CI disagree.
    """
    config = (ROOT / ".pre-commit-config.yaml").read_text()
    m = re.search(r"ruff-pre-commit\s*\n(?:\s*#.*\n)*\s*rev:\s*v?([\w.]+)", config)
    assert m, "ruff-pre-commit rev not found in .pre-commit-config.yaml"
    hook = m.group(1)

    dev = tomllib.loads((ROOT / "pyproject.toml").read_text())["dependency-groups"]["dev"]
    pins = [d for d in dev if re.match(r"ruff\s*==", d)]
    assert pins, "pyproject dev group must pin ruff with == to the pre-commit rev"
    assert pins[0].split("==")[1].strip() == hook

    lock = (ROOT / "uv.lock").read_text()
    locked = re.search(r'\[\[package\]\]\nname = "ruff"\nversion = "([^"]+)"', lock)
    assert locked, "ruff missing from uv.lock; run `uv lock`"
    assert locked.group(1) == hook
