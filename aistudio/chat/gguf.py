"""GGUF files for LoRA adapters, so Ollama and llama.cpp can load what `chat lora-train` makes.

GGUF (version 3) is the file format of llama.cpp, which Ollama uses underneath. This module writes and
reads it with numpy alone, so it needs no extra package. It only covers what an adapter needs: string,
number and boolean metadata, string and number arrays, and float32 or float16 tensors.

An adapter file follows llama.cpp's own converter (convert_lora_to_gguf.py):
- metadata general.type = "adapter", adapter.type = "lora", adapter.lora.alpha, and the base model's
  general.architecture (for example "llama" or "qwen2");
- for each adapted layer, two tensors named after llama.cpp's layer names, `blk.N.attn_q.weight.lora_a`
  with shape [rank, in] and `blk.N.attn_q.weight.lora_b` with shape [out, rank], in the same row-major
  layout as the Hugging Face (PEFT) adapter.

Ollama loads it with a Modelfile line `ADAPTER ./adapter.gguf` on top of the same base model.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"GGUF"
VERSION = 3
ALIGNMENT = 32

# value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?",
           U64: "<Q", I64: "<q", F64: "<d"}
# tensor types
GGML_F32, GGML_F16 = 0, 1
_TENSOR_DTYPES = {GGML_F32: np.dtype("<f4"), GGML_F16: np.dtype("<f2")}

# Hugging Face module names -> llama.cpp tensor names, for llama-style models (Llama, Qwen2, SmolLM2,
# Mistral and others that share the layout).
LAYER_NAMES = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
_HF_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
ARCHITECTURES = {"LlamaForCausalLM": "llama", "Qwen2ForCausalLM": "qwen2", "MistralForCausalLM": "llama"}


class GGUFError(ValueError):
    pass


# ---- writing ----------------------------------------------------------------------------------
def _str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value_type(v: Any) -> int:
    if isinstance(v, bool):
        return BOOL
    if isinstance(v, int):
        return I64 if v < 0 else U64 if v >= 2 ** 32 else U32
    if isinstance(v, float):
        return F32
    if isinstance(v, str):
        return STRING
    if isinstance(v, (list, tuple)):
        return ARRAY
    raise GGUFError(f"unsupported metadata value {v!r}")


def _value(v: Any, t: int) -> bytes:
    if t == STRING:
        return _str(v)
    if t == ARRAY:
        if not v:
            return struct.pack("<IQ", STRING, 0)
        types = {_value_type(x) for x in v}
        if len(types) != 1 or ARRAY in types:
            raise GGUFError("a metadata array needs values of one plain type")
        et = types.pop()
        return struct.pack("<IQ", et, len(v)) + b"".join(_value(x, et) for x in v)
    return struct.pack(_SCALAR[t], v)


def _pad(n: int) -> int:
    return -n % ALIGNMENT


def write(path: str | Path, metadata: dict[str, Any], tensors: dict[str, np.ndarray]) -> Path:
    """Write a GGUF v3 file. Tensors must be float32 or float16; they are stored in the order given."""
    infos, blobs, offset = [], [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float32:
            ttype, arr = GGML_F32, arr.astype("<f4")
        elif arr.dtype == np.float16:
            ttype, arr = GGML_F16, arr.astype("<f2")
        else:
            raise GGUFError(f"{name}: only float32 and float16 tensors are supported, not {arr.dtype}")
        if arr.ndim == 0 or arr.ndim > 4:
            raise GGUFError(f"{name}: tensors need 1 to 4 dimensions")
        dims = list(reversed(arr.shape))  # ggml lists the fastest-changing dimension first
        infos.append(_str(name) + struct.pack("<I", arr.ndim) + struct.pack(f"<{arr.ndim}Q", *dims)
                     + struct.pack("<IQ", ttype, offset))
        raw = arr.tobytes()
        blobs.append(raw + b"\0" * _pad(len(raw)))
        offset += len(raw) + _pad(len(raw))
    meta = dict(metadata)
    meta.setdefault("general.alignment", ALIGNMENT)
    if meta["general.alignment"] != ALIGNMENT:
        raise GGUFError(f"only alignment {ALIGNMENT} is supported")
    kv = b"".join(_str(k) + struct.pack("<I", _value_type(v)) + _value(v, _value_type(v)) for k, v in meta.items())
    head = MAGIC + struct.pack("<IQQ", VERSION, len(tensors), len(meta)) + kv + b"".join(infos)
    path = Path(path)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(head)
        fh.write(b"\0" * _pad(len(head)))
        for b in blobs:
            fh.write(b)
    tmp.replace(path)
    return path


# ---- reading ----------------------------------------------------------------------------------
class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise GGUFError("the file ends too early")
        out = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return out if len(out) > 1 else out[0]

    def string(self) -> str:
        n = self.take("<Q")
        if self.pos + n > len(self.data):
            raise GGUFError("the file ends too early")
        s = self.data[self.pos:self.pos + n].decode("utf-8")
        self.pos += n
        return s

    def value(self, t: int):
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et, n = self.take("<IQ")
            return [self.value(et) for _ in range(n)]
        if t not in _SCALAR:
            raise GGUFError(f"unknown metadata type {t}")
        return self.take(_SCALAR[t])


def read(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a GGUF file written by this module (or any GGUF v2/v3 file with float32/float16 tensors)."""
    data = Path(path).read_bytes()
    if data[:4] != MAGIC:
        raise GGUFError(f"{Path(path).name} is not a GGUF file")
    r = _Reader(data)
    r.pos = 4
    version, n_tensors, n_kv = r.take("<IQQ")
    if version not in (2, 3):
        raise GGUFError(f"GGUF version {version} is not supported")
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        meta[key] = r.value(r.take("<I"))
    align = int(meta.get("general.alignment", ALIGNMENT))
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.take("<I")
        dims = r.take(f"<{nd}Q") if nd > 1 else (r.take("<Q"),)
        ttype, off = r.take("<IQ")
        infos.append((name, tuple(reversed(dims)), ttype, off))
    start = r.pos + (-r.pos % align)
    tensors = {}
    for name, shape, ttype, off in infos:
        if ttype not in _TENSOR_DTYPES:
            raise GGUFError(f"{name}: tensor type {ttype} is not supported here")
        dt = _TENSOR_DTYPES[ttype]
        count = int(np.prod(shape))
        begin = start + off
        if begin + count * dt.itemsize > len(data):
            raise GGUFError(f"{name}: tensor data runs past the end of the file")
        tensors[name] = np.frombuffer(data, dtype=dt, count=count, offset=begin).reshape(shape).copy()
    return meta, tensors


# ---- adapters ---------------------------------------------------------------------------------
def gguf_name(peft_name: str) -> str:
    """`base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight` -> `blk.3.attn_q.weight.lora_a`."""
    m = re.match(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.weight)?$", peft_name)
    if not m:
        raise GGUFError(f"{peft_name} is not a LoRA tensor name")
    module, which = m.group(1), m.group(2).lower()
    lm = _HF_LAYER.search(module)
    if not lm or lm.group(2) not in LAYER_NAMES:
        raise GGUFError(f"{module}: llama.cpp has no name for this layer; adapt only "
                        + ", ".join(k.split(".")[-1] for k in LAYER_NAMES))
    return f"blk.{lm.group(1)}.{LAYER_NAMES[lm.group(2)]}.weight.lora_{which}"


def adapter_to_gguf(adapter_dir: str | Path, out: str | Path, *, architecture: str | None = None,
                    f16: bool = False, force: bool = False) -> dict[str, Any]:
    """Convert a PEFT-format adapter folder (adapter_config.json + adapter_model.safetensors) to GGUF."""
    import json
    from aistudio.registry import read_safetensors
    adapter_dir, out = Path(adapter_dir), Path(out)
    cfg_path, st_path = adapter_dir / "adapter_config.json", adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise GGUFError(f"{adapter_dir} needs adapter_config.json and adapter_model.safetensors")
    if out.exists() and not force:
        raise GGUFError(f"{out} already exists; use --force to replace it")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type", "LORA") != "LORA":
        raise GGUFError(f"only LoRA adapters convert, not {cfg.get('peft_type')}")
    arch = architecture or cfg.get("aistudio_architecture") or ARCHITECTURES.get(cfg.get("base_model_class", ""))
    if not arch:
        raise GGUFError("the base model's architecture is unknown; pass --arch, for example llama or qwen2")
    tensors, _ = read_safetensors(st_path)
    gg: dict[str, np.ndarray] = {}
    for name in sorted(tensors):
        arr = tensors[name].astype(np.float16 if f16 else np.float32)
        gg[gguf_name(name)] = arr
    pairs = {n.rsplit(".lora_", 1)[0] for n in gg}
    for p in pairs:
        a, b = gg.get(p + ".lora_a"), gg.get(p + ".lora_b")
        if a is None or b is None or a.shape[0] != b.shape[1]:
            raise GGUFError(f"{p}: lora_a and lora_b are missing or do not fit together")
    meta = {"general.architecture": arch, "general.type": "adapter", "general.name": out.stem,
            "adapter.type": "lora", "adapter.lora.alpha": float(cfg.get("lora_alpha", cfg.get("r", 8)))}
    if cfg.get("base_model_name_or_path"):
        meta["general.base_model.0.name"] = str(cfg["base_model_name_or_path"])
    write(out, meta, gg)
    return {"out": str(out), "architecture": arch, "tensors": len(gg), "layers": len(pairs),
            "rank": int(cfg.get("r", 0)), "alpha": meta["adapter.lora.alpha"], "dtype": "f16" if f16 else "f32"}
