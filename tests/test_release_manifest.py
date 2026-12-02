from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def test_release_manifest_verifies():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_release_manifest.py")],
        cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS_RELEASE_MANIFEST" in result.stdout
