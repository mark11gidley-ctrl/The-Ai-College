"""Build the Windows installer, TheAiCollege-Setup-<version>.exe.

Run on Windows from the repository folder with the same Python minor version as the one to bundle
(GitHub's build-exe workflow does this):

    python scripts/build_installer.py            (version from pyproject.toml, or --version 1.0.0)

What it does, all inside build/installer/:
  1. downloads Python's official "embeddable" package for exactly this Python version from python.org,
     and records its SHA-256 in BUILDINFO.txt;
  2. turns it into a small private Python for the app: site-packages on, pip added;
  3. installs The Ai College with its desktop window (pywebview) and its required packages into it;
  4. adds launchers (bin\\aistudio.cmd, bin\\ai-hub.cmd), the docs, the licence and an icon;
  5. runs a quick check with that private Python, then compiles installer/the-ai-college.iss with
     Inno Setup (ISCC.exe) into dist/.

PyTorch and Ollama are not bundled: the installer offers them as optional downloads (see
docs/windows-installer.md for why). Nothing here signs the installer.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "installer"
ISS = ROOT / "installer" / "the-ai-college.iss"
EMBED_URL = "https://www.python.org/ftp/python/{v}/python-{v}-embed-amd64.zip"
COPY_FILES = ["README.md", "LICENSE", "CHANGELOG.md"]

LAUNCHERS = {
    # Each runs the private Python two folders up, so the install folder can live anywhere.
    "aistudio.cmd": ("@echo off\r\n"
                     "rem The Ai College command line, for example: aistudio --help\r\n"
                     "\"%~dp0..\\python\\python.exe\" -m aistudio %*\r\n"
                     "exit /b %ERRORLEVEL%\r\n"),
    "ai-hub.cmd": ("@echo off\r\n"
                   "rem The Ai College hub: setup check and Studio links. ai-hub --check runs only the check.\r\n"
                   "\"%~dp0..\\python\\python.exe\" -m aistudio hub %*\r\n"
                   "exit /b %ERRORLEVEL%\r\n"),
    "add-pytorch.cmd": ("@echo off\r\n"
                        "rem Opened by the Start menu entry \"Add PyTorch\". It asks before downloading anything.\r\n"
                        "\"%~dp0..\\python\\python.exe\" -m aistudio setup torch\r\n"
                        "pause\r\n"),
    "aistudio-prompt.cmd": ("@echo off\r\n"
                            "rem Opened by the Start menu entry \"The Ai College command prompt\".\r\n"
                            "set \"PATH=%~dp0;%PATH%\"\r\n"
                            "echo The Ai College command prompt. Try: aistudio --help   or   aistudio setup status\r\n"
                            "echo Your projects folder is: %CD%\r\n"),
}


def patch_pth(text: str) -> str:
    """Turn on site-packages in the embeddable package's pythonXY._pth file.

    The stock file lists the standard library zip and "." and has `#import site` commented out, so pip
    and installed packages would be invisible. Adding Lib\\site-packages and `import site` fixes that
    while keeping the isolation the ._pth file gives (no PYTHONPATH, no user site-packages)."""
    lines = [ln.rstrip("\r") for ln in text.splitlines()]
    out = []
    for ln in lines:
        if ln.strip() in {"#import site", "# import site"}:
            continue
        out.append(ln)
    if "Lib\\site-packages" not in out:
        out.append("Lib\\site-packages")
    if "import site" not in out:
        out.append("import site")
    return "\r\n".join(out) + "\r\n"


def make_icon(path: Path) -> None:
    """The app icon (same design as the Studio's icon.svg), drawn with Pillow at the sizes Windows uses."""
    from PIL import Image, ImageDraw
    big = 256
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, big - 1, big - 1], radius=48, fill=(12, 15, 23, 255))
    c, r, w = big // 2, 75, 18
    d.ellipse([c - r, c - r, c + r, c + r], outline=(124, 156, 255, 255), width=w)
    r2 = 29
    d.ellipse([c - r2, c - r2, c + r2, c + r2], fill=(167, 139, 250, 255))
    img.save(path, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def write_launchers(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, body in LAUNCHERS.items():
        (bin_dir / name).write_bytes(body.encode("ascii"))


def copy_docs(stage: Path) -> None:
    shutil.copytree(ROOT / "docs", stage / "docs", dirs_exist_ok=True)
    for name in COPY_FILES:
        shutil.copy2(ROOT / name, stage / name)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_version() -> str:
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def find_iscc() -> Path | None:
    candidates = [os.environ.get("ISCC"), shutil.which("iscc"), shutil.which("ISCC")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            candidates.append(str(Path(base) / "Inno Setup 6" / "ISCC.exe"))
            candidates.append(str(Path(base) / "Programs" / "Inno Setup 6" / "ISCC.exe"))
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return None


def run(cmd: list[str], **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def build_python(stage: Path, cache: Path, py_version: str) -> str:
    """Download and prepare the private Python. Returns the SHA-256 of the downloaded zip."""
    url = EMBED_URL.format(v=py_version)
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / Path(url).name
    if not zip_path.exists():
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as resp, open(zip_path, "wb") as out:  # noqa: S310 - fixed https URL
            shutil.copyfileobj(resp, out)
    digest = sha256(zip_path)
    print(f"python embeddable package sha256 {digest}", flush=True)
    pydir = stage / "python"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pydir)
    pth = next(pydir.glob("python3*._pth"))
    pth.write_bytes(patch_pth(pth.read_text(encoding="ascii")).encode("ascii"))
    (pydir / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    return digest


def install_app(stage: Path, cache: Path) -> None:
    py = stage / "python" / "python.exe"
    wheels = cache / "wheels"
    shutil.rmtree(wheels, ignore_errors=True)
    run([sys.executable, "-m", "pip", "wheel", ROOT, "--no-deps", "-w", wheels])
    app_whl = next(wheels.glob("aistudio-*.whl"))
    # pip itself goes in with the build machine's Python (same version), then the private Python's own
    # pip installs everything else, so packages land exactly where that Python looks for them.
    run([sys.executable, "-m", "pip", "install", "--no-warn-script-location", "--target",
         stage / "python" / "Lib" / "site-packages", "pip"])
    # Every package becomes a wheel here first, with the build machine's Python: a few (proxy_tools, for
    # pywebview) come only as source, and the private Python cannot build them because its ._pth file
    # hides pip's temporary build folder. The private Python then installs from these wheels only.
    run([sys.executable, "-m", "pip", "wheel", f"{app_whl}[desktop]", "-w", wheels])
    env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.pop("PYTHONPATH", None)
    run([py, "-m", "pip", "install", "--no-warn-script-location", "--no-index", "--find-links", wheels,
         "--only-binary=:all:", f"{app_whl}[desktop]"], env=env)
    # pip's .exe launchers in Scripts hold this build machine's absolute path, so they would not work
    # after installing; the installer's own bin\*.cmd launchers replace them.
    shutil.rmtree(stage / "python" / "Scripts", ignore_errors=True)
    shutil.rmtree(stage / "python" / "Lib" / "site-packages" / "bin", ignore_errors=True)


def smoke(stage: Path) -> None:
    py = stage / "python" / "python.exe"
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        run([py, "-m", "aistudio", "hub", "--check"], cwd=tmp, env=env)
        run([py, "-m", "aistudio", "desktop", "--check"], cwd=tmp, env=env)
        run([py, "-m", "aistudio", "setup", "status"], cwd=tmp, env=env)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default=project_version(), help="installer version (default: pyproject.toml's)")
    ap.add_argument("--python-version", default=platform.python_version(),
                    help="Python to bundle (default: the one running this script)")
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--skip-compile", action="store_true", help="prepare build/installer/stage only")
    a = ap.parse_args(argv)
    if sys.platform != "win32":
        print("build_installer: run this on Windows (it bundles the Windows Python)", file=sys.stderr)
        return 1
    if ".".join(a.python_version.split(".")[:2]) != ".".join(platform.python_version().split(".")[:2]):
        print("build_installer: run it with the same Python minor version as --python-version", file=sys.stderr)
        return 1
    stage, cache = BUILD / "stage", BUILD / "cache"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    digest = build_python(stage, cache, a.python_version)
    install_app(stage, cache)
    write_launchers(stage / "bin")
    copy_docs(stage)
    make_icon(stage / "the-ai-college.ico")
    (stage / "BUILDINFO.txt").write_text(
        f"The Ai College {a.version}\nPython {a.python_version} (embeddable package from python.org)\n"
        f"python-{a.python_version}-embed-amd64.zip sha256 {digest}\n", encoding="utf-8")
    smoke(stage)
    if a.skip_compile:
        return 0
    iscc = find_iscc()
    if iscc is None:
        print("build_installer: Inno Setup 6 (ISCC.exe) not found; install it or set ISCC", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run([iscc, f"/DAppVersion={a.version}", f"/DStageDir={stage}", f"/O{out}", ISS])
    setup = out / f"TheAiCollege-Setup-{a.version}.exe"
    (out / (setup.name + ".sha256")).write_text(sha256(setup) + "\n", encoding="ascii")
    print(f"built {setup} ({setup.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
