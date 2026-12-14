import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_secret_scan_with_no_arguments_scans_the_repository_and_passes():
    out = subprocess.run([sys.executable, "scripts/secret_scan.py"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    count = int(out.stdout.split()[2])
    assert count > 50  # the whole tree, not zero files


def test_secret_scan_flags_a_planted_key(tmp_path):
    f = tmp_path / "leak.py"
    f.write_text('token = "' + "ghp_" + "a" * 36 + '"\n')
    out = subprocess.run([sys.executable, "scripts/secret_scan.py", str(f)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 1 and "github token" in out.stderr
