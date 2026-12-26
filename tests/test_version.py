"""Version metadata stays synchronized across packaging and docs."""
from __future__ import annotations

import re
from pathlib import Path

import kolibribt as kbt

ROOT = Path(__file__).resolve().parents[1]


def _version(path: str, pattern: str) -> str:
    match = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None, f"version not found in {path}"
    return match.group(1)


def test_versions_are_synchronized():
    pyproject = _version("pyproject.toml", r'^version\s*=\s*"([^"]+)"')
    cargo = _version("rust/Cargo.toml", r'^version\s*=\s*"([^"]+)"')
    cargo_lock = _version("rust/Cargo.lock", r'name\s*=\s*"kolibribt_core"\nversion\s*=\s*"([^"]+)"')
    changelog = _version("CHANGELOG.md", r'^##\s+(\d+\.\d+\.\d+)')
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert pyproject == cargo == cargo_lock == changelog == kbt.__version__
    assert f"**Current version:** {pyproject}" in readme
