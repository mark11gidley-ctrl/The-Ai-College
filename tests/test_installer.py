"""The Windows installer's parts that run anywhere: the PyTorch add-on, the windowed launcher, the build
script's helpers, and static checks of the Inno Setup script. The real install, upgrade and uninstall
run on Windows in .github/workflows/build-exe.yml."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from aistudio import addons, winapp
from aistudio import exitcodes as E

ROOT = Path(__file__).resolve().parents[1]
ISS = ROOT / "installer" / "the-ai-college.iss"


def _build_script():
    spec = importlib.util.spec_from_file_location("build_installer", ROOT / "scripts" / "build_installer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- PyTorch add-on -------------------------------------------------------------------------------

NVIDIA_HEADER = """+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 571.96                 Driver Version: 571.96         CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
"""


def test_driver_cuda_version_reads_the_nvidia_smi_header():
    assert addons.driver_cuda_version(run=lambda cmd: NVIDIA_HEADER, which=lambda n: "nvidia-smi") == (12, 8)
    assert addons.driver_cuda_version(run=lambda cmd: "garbage", which=lambda n: "nvidia-smi") is None
    assert addons.driver_cuda_version(run=lambda cmd: NVIDIA_HEADER, which=lambda n: None) is None


def test_plan_picks_the_newest_build_the_driver_supports_then_falls_back_to_cpu():
    plan = addons.torch_plan((12, 8), system="Windows")
    labels = [label for label, _ in plan]
    assert labels[0].startswith("CUDA 12.8") and labels[-1] == "CPU"
    assert not any("13." in label for label in labels), "a CUDA 12.8 driver cannot run CUDA 13 builds"
    assert plan[0][1] == ["--index-url", addons.TORCH_INDEX + "cu128"]
    assert addons.torch_plan((13, 2), system="Windows")[0][1][-1].endswith("cu132")


def test_plan_without_a_graphics_card_or_with_cpu_only_is_the_cpu_build():
    assert addons.torch_plan(None, system="Windows") == [("CPU", ["--index-url", addons.TORCH_INDEX + "cpu"])]
    assert [label for label, _ in addons.torch_plan((12, 8), system="Linux", cpu_only=True)] == ["CPU"]
    assert addons.torch_plan((12, 8), system="Darwin") == [("macOS (PyPI)", [])]
    assert addons.torch_plan((11, 8), system="Windows") == [("CPU", ["--index-url", addons.TORCH_INDEX + "cpu"])]


def _install(**kw):
    lines, calls = [], []
    defaults = dict(say=lines.append, pip=lambda args: calls.append(args) or 0, status=lambda: None,
                    cuda=lambda: None, system="Windows")
    defaults.update(kw)
    return addons.install_torch(**defaults), lines, calls


def test_install_asks_first_and_does_nothing_on_no():
    rc, lines, calls = _install(ask=lambda q: "n")
    assert rc == E.USER_ERROR and calls == []
    assert any("download.pytorch.org/whl/cpu" in line for line in lines), "the exact command is shown first"
    assert lines[-1] == "Nothing was installed."


def test_install_with_no_answer_possible_does_nothing():
    def eof(_):
        raise EOFError
    rc, _, calls = _install(ask=eof)
    assert rc == E.USER_ERROR and calls == []


def test_install_with_yes_installs_and_reports_the_result():
    states = iter([None, {"version": "2.9.0", "cuda": True}])
    rc, lines, calls = _install(yes=True, cuda=lambda: (12, 8), status=lambda: next(states))
    assert rc == E.OK
    assert calls == [["install", "--upgrade", "torch", "--index-url", addons.TORCH_INDEX + "cu128"]]
    assert "can use the graphics card" in lines[-1]


def test_install_tries_the_next_build_when_one_fails():
    states = iter([None, {"version": "2.9.0", "cuda": False}])
    results = iter([1, 1, 0])
    rc, lines, calls = _install(yes=True, cuda=lambda: (12, 8), status=lambda: next(states),
                                pip=lambda args: next(results))
    assert rc == E.OK and "runs on the CPU" in lines[-1]


def test_install_reports_failure_when_nothing_works():
    rc, lines, _ = _install(yes=True, pip=lambda args: 1)
    assert rc == E.INTERNAL and "could not be installed" in lines[-1]


def test_install_skips_when_torch_is_already_there_unless_forced():
    rc, lines, calls = _install(yes=True, status=lambda: {"version": "2.9.0", "cuda": False})
    assert rc == E.OK and calls == [] and "already installed" in lines[0]
    states = iter([{"version": "2.9.0"}, {"version": "2.9.1", "cuda": False}])
    rc, _, calls = _install(yes=True, force=True, status=lambda: next(states))
    assert rc == E.OK and len(calls) == 1


def test_torch_status_reads_the_probe_and_survives_bad_output():
    assert addons.torch_status(run=lambda cmd: '{"version": "2.9.0", "cuda": false}\n') == {"version": "2.9.0", "cuda": False}
    assert addons.torch_status(run=lambda cmd: None) is None
    assert addons.torch_status(run=lambda cmd: "not json") is None


def test_status_lines_say_what_is_missing():
    lines = addons.status_lines(None, False, None)
    assert any("aistudio setup torch" in line for line in lines)
    assert any("ollama.com" in line for line in lines)
    lines = addons.status_lines({"version": "2.9.0", "cuda": True}, True, "C:/ollama.exe")
    assert "PyTorch: 2.9.0 (uses the graphics card)" in lines and "Desktop window: available" in lines


def test_setup_commands_through_the_cli(capsys, monkeypatch):
    from aistudio.cli import main
    monkeypatch.setattr(addons, "torch_status", lambda run=None: None)
    assert main(["setup", "status"]) == E.OK
    assert "PyTorch: not installed" in capsys.readouterr().out
    monkeypatch.setattr(addons, "install_torch", lambda **kw: E.INTERNAL)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert main(["setup", "torch", "--yes", "--pause-on-error"]) == E.INTERNAL


# --- windowed launcher ----------------------------------------------------------------------------

def test_default_args_open_the_window_or_the_hub():
    assert winapp.default_args([], lambda: object()) == ["desktop"]
    assert winapp.default_args([], lambda: None) == ["hub"]
    assert winapp.default_args(["--check"], lambda: None) == ["hub", "--check"]
    assert winapp.default_args(["presets", "list"], lambda: None) == ["presets", "list"]


def test_split_data_arg():
    assert winapp.split_data_arg(["--data", "D", "hub"]) == (Path("D"), ["hub"])
    assert winapp.split_data_arg(["--data=D"]) == (Path("D"), [])
    assert winapp.split_data_arg(["hub"]) == (None, ["hub"])


def test_launcher_makes_the_data_folder_and_logs_when_there_is_no_console(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "My Projects"
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    seen = {}

    def cli(args):
        seen["args"], seen["cwd"] = args, Path.cwd()
        print("hello from the app")
        return 0

    assert winapp.main(["--data", str(data)], cli=cli, load_webview=lambda: None) == 0
    assert seen["args"] == ["hub"] and seen["cwd"] == data.resolve()
    assert "hello from the app" in (data / ".aistudio" / "app.log").read_text(encoding="utf-8")


def test_launcher_records_a_crash_and_tells_the_person(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    alerts = []

    def cli(args):
        raise RuntimeError("boom")

    rc = winapp.main(["--data", str(tmp_path / "d")], cli=cli, load_webview=lambda: None, alert=alerts.append)
    assert rc == E.INTERNAL and "app.log" in alerts[0]
    assert "RuntimeError: boom" in (tmp_path / "d" / ".aistudio" / "app.log").read_text(encoding="utf-8")


def test_launcher_uses_documents_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("AISTUDIO_HOME", raising=False)
    assert winapp.default_data_dir().parts[-2:] == ("Documents", "The Ai College")
    monkeypatch.setenv("AISTUDIO_HOME", str(tmp_path))
    assert winapp.default_data_dir() == tmp_path


def test_hub_check_passes_for_an_installed_copy(tmp_path, monkeypatch):
    from aistudio import hub
    monkeypatch.setattr(hub, "_installed_package", lambda: True)
    checks = {c["name"]: c for c in hub.preflight(tmp_path)}
    assert checks["repository files present"]["ok"] and checks["docs present"]["ok"]


# --- build script and Inno Setup script -----------------------------------------------------------

def test_pth_patch_turns_on_site_packages_once():
    b = _build_script()
    stock = "python313.zip\r\n.\r\n\r\n# Uncomment to run site.main() automatically\r\n#import site\r\n"
    patched = b.patch_pth(stock)
    lines = patched.split("\r\n")
    assert "import site" in lines and "#import site" not in lines and "Lib\\site-packages" in lines
    assert b.patch_pth(patched) == patched


def test_launchers_are_crlf_and_use_the_private_python(tmp_path):
    b = _build_script()
    b.write_launchers(tmp_path)
    for name in ("aistudio.cmd", "ai-hub.cmd", "add-pytorch.cmd", "aistudio-prompt.cmd"):
        raw = (tmp_path / name).read_bytes()
        assert raw.count(b"\n") == raw.count(b"\r\n"), name
    assert b'"%~dp0..\\python\\python.exe" -m aistudio %*' in (tmp_path / "aistudio.cmd").read_bytes()
    assert b"setup torch" in (tmp_path / "add-pytorch.cmd").read_bytes()


def test_icon_has_the_sizes_windows_uses(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    b = _build_script()
    b.make_icon(tmp_path / "a.ico")
    with Image.open(tmp_path / "a.ico") as img:
        assert (256, 256) in img.info["sizes"] and (16, 16) in img.info["sizes"]


def test_build_script_refuses_to_run_off_windows(monkeypatch, capsys):
    b = _build_script()
    monkeypatch.setattr(sys, "platform", "linux")
    assert b.main(["--version", "1.0.0"]) == 1
    assert "Windows" in capsys.readouterr().err
    assert re.fullmatch(r"\d+\.\d+\.\d+", b.project_version())


def test_inno_script_installs_per_user_and_keeps_projects():
    text = ISS.read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in text, "no administrator prompt"
    assert re.search(r'Name: "\{#DataDir\}"; Flags: uninsneveruninstall', text), "projects survive uninstall"
    assert '{userdocs}\\The Ai College' in text
    assert "-m aistudio.winapp" in text and "pythonw.exe" in text
    for launcher in ("aistudio-prompt.cmd", "add-pytorch.cmd"):
        assert launcher in text and launcher in _build_script().LAUNCHERS


def test_inno_script_downloads_only_from_official_sites_and_only_when_chosen():
    text = ISS.read_text(encoding="utf-8")
    urls = set(re.findall(r"https://[^\s'\"]+", text))
    assert urls <= {"https://ollama.com/download/OllamaSetup.exe",
                    "https://github.com/mark11gidley-ctrl/The-Ai-College",
                    "https://github.com/mark11gidley-ctrl/The-Ai-College/issues"}
    assert re.search(r'Name: "pytorch";.*Flags: unchecked', text), "PyTorch is ticked only with an NVIDIA card"
    assert "Tasks: pytorch" in text and "Tasks: ollama" in text


def test_inno_script_is_crlf_in_checkouts():
    assert "*.iss text eol=crlf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")
