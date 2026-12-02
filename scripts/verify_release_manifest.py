#!/usr/bin/env python3
"""Verify SHA-256 and file-size records for this code-only release."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "RELEASE_MANIFEST.json"
FORBIDDEN_SUFFIXES = {".nc", ".pkl", ".npz", ".csv", ".parquet", ".xlsx", ".docx", ".pdf", ".ipynb"}

def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if not files:
        raise SystemExit("FAIL: manifest has no file entries")
    for item in files:
        rel = Path(item["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise SystemExit(f"FAIL: unsafe manifest path: {rel}")
        if rel.suffix.lower() in FORBIDDEN_SUFFIXES:
            raise SystemExit(f"FAIL: excluded data/private file type listed: {rel}")
        path = ROOT / rel
        if not path.is_file():
            raise SystemExit(f"FAIL: missing file: {rel}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != item["size_bytes"] or digest != item["sha256"]:
            raise SystemExit(f"FAIL: size/hash mismatch: {rel}")
    print(f"PASS_RELEASE_MANIFEST: {len(files)} files verified")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
