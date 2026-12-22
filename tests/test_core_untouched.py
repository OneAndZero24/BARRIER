"""Ground rule 1: the BARRIER core must stay byte-identical to origin/main (f91ea29).

Run before every launch (exp/launch.py calls pytest on this file).
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PINNED = {
    "InTAct/intact.py": "a7ec22d71a3037acce1d387850e3725dc4dc120664108046d8a180aa674d0cad",
    "InTAct/__init__.py": "d08ac28589e7adb0aa9b0a1a6fd43d6bef37f9a319cb2839c6240c498bf79560",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_core_files_untouched():
    for rel, expected in PINNED.items():
        got = _sha256(ROOT / rel)
        assert got == expected, f"{rel} changed: {got} != {expected}"
