"""Hardware check: what this machine can train, and the safe settings for it.

`aistudio hardware` reports the CPU, RAM, free disk and any graphics card, then says which roadmap
tiers fit: the numpy models (always), sentence-embedding heads, small transformer fine-tuning, and
LoRA or QLoRA fine-tuning of small chat models. It only reads; it installs and changes nothing.

GPU detection order: NVIDIA through `nvidia-smi` (no Python packages needed), then torch if it is
installed (CUDA or Apple MPS). Every number it cannot read is reported as unknown, never guessed.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

NVIDIA_QUERY = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits"]

# Smallest graphics memory, in GB, at which each tier is practical. Rough guides from common
# practice, not measurements on this project; each tier still falls back to smaller batches.
TIERS = [
    ("numpy", 0.0, "Classic text sorters (logreg, embedbag). Runs on any CPU."),
    ("embedding-head", 0.0, "Sentence-embedding model plus a small head. CPU works; a GPU is faster."),
    ("transformer-finetune", 4.0, "Fine-tune a DistilBERT-size text classifier."),
    ("qlora-1b-3b", 6.0, "QLoRA fine-tuning of a 1B to 3B chat model."),
    ("lora-3b", 12.0, "LoRA fine-tuning of a 3B chat model, or QLoRA of a 7B model."),
    ("lora-7b", 24.0, "LoRA fine-tuning of a 7B to 8B chat model."),
]


@dataclass
class Gpu:
    name: str
    memory_gb: float | None
    vendor: str
    driver: str = ""


@dataclass
class HardwareReport:
    os: str
    machine: str
    python: str
    cpu_count: int
    ram_gb: float | None
    free_disk_gb: float
    gpus: list[Gpu] = field(default_factory=list)
    torch: str = "not installed"
    notes: list[str] = field(default_factory=list)

    @property
    def best_gpu_memory_gb(self) -> float:
        mems = [g.memory_gb for g in self.gpus if g.memory_gb]
        return max(mems) if mems else 0.0

    def tiers(self) -> list[dict[str, Any]]:
        vram = self.best_gpu_memory_gb
        out = []
        for name, need, what in TIERS:
            ok = vram >= need if need else True
            out.append({"tier": name, "fits": ok, "needs_gpu_gb": need, "what": what})
        return out

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["best_gpu_memory_gb"] = self.best_gpu_memory_gb
        d["tiers"] = self.tiers()
        d["recommended_batch_size"] = {
            "transformer-finetune": recommend_batch_size(self.best_gpu_memory_gb, "transformer-finetune"),
            "embedding-head": recommend_batch_size(self.best_gpu_memory_gb, "embedding-head"),
        }
        return d


def parse_nvidia_smi(text: str) -> list[Gpu]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0]:
            continue
        try:
            mem = round(float(parts[1]) / 1024, 1)  # MiB to GiB
        except ValueError:
            mem = None
        gpus.append(Gpu(name=parts[0], memory_gb=mem, vendor="nvidia", driver=parts[2] if len(parts) > 2 else ""))
    return gpus


def _run(cmd: list[str]) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout if res.returncode == 0 else None


def _ram_gb() -> float | None:
    try:
        line = next(x for x in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
                    if x.startswith("MemTotal"))
        return round(int(line.split()[1]) / 1024 / 1024, 1)
    except (OSError, StopIteration, ValueError):
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):  # type: ignore[attr-defined]
                return round(m.ullTotalPhys / 1024 ** 3, 1)
        except (OSError, AttributeError):
            return None
    if platform.system() == "Darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            return round(int(out.strip()) / 1024 ** 3, 1)
    return None


def _torch_info() -> tuple[str, list[Gpu], list[str]]:
    try:
        import torch  # type: ignore
    except ImportError:
        return "not installed", [], []
    gpus, notes = [], []
    try:
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append(Gpu(name=p.name, memory_gb=round(p.total_memory / 1024 ** 3, 1), vendor="cuda"))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpus.append(Gpu(name="Apple GPU (MPS)", memory_gb=None, vendor="mps"))
            notes.append("Apple GPUs share system RAM; batch sizes follow the CPU guide.")
    except Exception as exc:  # noqa: BLE001 - a broken CUDA install should not stop the report
        notes.append(f"torch is installed but its GPU check failed: {type(exc).__name__}")
    return getattr(torch, "__version__", "installed"), gpus, notes


def detect(*, run: Callable[[list[str]], str | None] = _run, root: str | Path = ".",
           torch_probe: Callable[[], tuple[str, list[Gpu], list[str]]] = _torch_info) -> HardwareReport:
    notes: list[str] = []
    gpus: list[Gpu] = []
    if shutil.which("nvidia-smi") or run is not _run:
        out = run(NVIDIA_QUERY)
        if out:
            gpus = parse_nvidia_smi(out)
        else:
            notes.append("nvidia-smi is present but returned nothing; update the NVIDIA driver")
    torch_version, torch_gpus, torch_notes = torch_probe()
    notes += torch_notes
    if not gpus:
        gpus = torch_gpus
    if not gpus:
        notes.append("no graphics card found: the numpy models and embedding heads still run on the CPU")
    return HardwareReport(
        os=f"{platform.system()} {platform.release()}", machine=platform.machine(),
        python=platform.python_version(), cpu_count=os.cpu_count() or 1, ram_gb=_ram_gb(),
        free_disk_gb=round(shutil.disk_usage(Path(root)).free / 1e9, 1), gpus=gpus,
        torch=torch_version, notes=notes)


def recommend_batch_size(gpu_memory_gb: float, tier: str) -> int:
    """A safe starting batch size. Training halves it on an out-of-memory error, so start high-ish."""
    if tier == "embedding-head":
        return 64 if gpu_memory_gb >= 4 else 16
    if tier == "transformer-finetune":
        if gpu_memory_gb >= 24:
            return 64
        if gpu_memory_gb >= 12:
            return 32
        if gpu_memory_gb >= 8:
            return 16
        if gpu_memory_gb >= 4:
            return 8
        return 4  # CPU: small batches keep memory low
    raise ValueError(f"unknown tier {tier!r}")


def render(rep: HardwareReport) -> str:
    lines = [f"OS: {rep.os} ({rep.machine}), Python {rep.python}",
             f"CPU cores: {rep.cpu_count}",
             f"RAM: {rep.ram_gb if rep.ram_gb is not None else 'unknown'} GB",
             f"Free disk here: {rep.free_disk_gb} GB",
             f"torch: {rep.torch}"]
    if rep.gpus:
        for g in rep.gpus:
            mem = f"{g.memory_gb} GB" if g.memory_gb is not None else "memory unknown"
            lines.append(f"GPU: {g.name} ({mem}{', driver ' + g.driver if g.driver else ''})")
    else:
        lines.append("GPU: none found")
    lines.append("")
    lines.append("What this machine can train:")
    for t in rep.tiers():
        mark = "yes" if t["fits"] else "no "
        need = f" (needs {t['needs_gpu_gb']:g} GB GPU)" if t["needs_gpu_gb"] else ""
        lines.append(f"  [{mark}] {t['tier']}: {t['what']}{need}")
    for n in rep.notes:
        lines.append(f"note: {n}")
    return "\n".join(lines)


def add_hardware_command(sub) -> None:
    h = sub.add_parser("hardware", help="report CPU, RAM, GPU and which model sizes this machine can train")
    h.add_argument("--save", metavar="FILE", help="also write the report as JSON to FILE")
    h.add_argument("--json", action="store_true")
    h.set_defaults(fn=_cmd_hardware)


def _cmd_hardware(a) -> int:
    rep = detect()
    data = rep.as_dict()
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2) if a.json else render(rep))
    return 0
