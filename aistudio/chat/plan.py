"""Fine-tuning plan: which small chat model and which method fit this computer.

This only reads the hardware report and the dataset size; it downloads and installs nothing. The
memory figures are rough guides from common practice for 4-bit QLoRA and 16-bit LoRA with short
sequences, not measurements on this project. Training itself halves the batch on an out-of-memory
error, so a plan that is slightly optimistic still runs.

The base models listed are small open instruction models that Ollama also offers, so a fine-tuned
adapter can sit on the same base in Ollama. Each one has its own licence; check it before you share
anything built on it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BaseModel:
    key: str
    hf_id: str
    ollama: str
    params_b: float
    licence_note: str


BASE_MODELS = [
    BaseModel("smollm2-1.7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2:1.7b", 1.7, "Apache 2.0"),
    BaseModel("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5:1.5b", 1.5, "Apache 2.0"),
    BaseModel("llama3.2-1b", "meta-llama/Llama-3.2-1B-Instruct", "llama3.2:1b", 1.2,
              "Llama 3.2 Community Licence; the download needs an accepted licence on Hugging Face"),
    BaseModel("llama3.2-3b", "meta-llama/Llama-3.2-3B-Instruct", "llama3.2:3b", 3.2,
              "Llama 3.2 Community Licence; the download needs an accepted licence on Hugging Face"),
    BaseModel("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", "qwen2.5:3b", 3.1, "Qwen Research Licence (not for commercial use)"),
]


def base_model(key: str) -> BaseModel:
    for m in BASE_MODELS:
        if m.key == key:
            return m
    raise ValueError(f"unknown base model {key!r}; choose one of {', '.join(m.key for m in BASE_MODELS)}")


def memory_needed_gb(params_b: float, method: str, seq_len: int = 1024, batch: int = 1) -> float:
    """Rough training memory: weights + LoRA optimizer state + activations, plus a safety margin."""
    weights = params_b * (0.55 if method == "qlora" else 2.0)  # 4-bit vs 16-bit weights, in GB
    activations = 0.35 * params_b * (seq_len / 1024) * batch    # with gradient checkpointing
    return round(weights + activations + 0.4 + 1.0, 1)           # + LoRA state + CUDA overhead


@dataclass
class Plan:
    base: str
    hf_id: str
    ollama_base: str
    method: str
    batch_size: int
    grad_accum: int
    seq_len: int
    epochs: int
    lora_rank: int
    learning_rate: float
    est_memory_gb: float
    gpu_memory_gb: float
    fits: bool
    licence_note: str
    notes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_plan(gpu_memory_gb: float, examples: int, *, base: str | None = None, seq_len: int = 1024) -> Plan:
    """Pick a base model (largest that fits unless one is named), the method and the batch settings."""
    notes: list[str] = []
    gpu = float(gpu_memory_gb or 0.0)
    if base is not None:
        candidates = [base_model(base)]
    else:
        candidates = sorted(BASE_MODELS, key=lambda m: -m.params_b)
        # Prefer the openly licensed models when choosing automatically.
        candidates = [m for m in candidates if m.licence_note == "Apache 2.0"] + \
                     [m for m in candidates if m.licence_note != "Apache 2.0"]
    chosen, method = None, "qlora"
    for m in candidates:
        for meth in ("lora", "qlora"):
            if gpu and memory_needed_gb(m.params_b, meth, seq_len) <= gpu:
                chosen, method = m, meth
                break
        if chosen:
            break
    fits = chosen is not None
    if not fits:
        chosen = candidates[0] if base is not None else min(
            (m for m in candidates if m.licence_note == "Apache 2.0"), key=lambda m: m.params_b)
        method = "qlora"
        if gpu == 0:
            notes.append("No graphics card was found. LoRA training on a CPU is far too slow to be practical; "
                         "a rented GPU or a computer with an NVIDIA card is needed for this step.")
        else:
            notes.append(f"{gpu:g} GB of graphics memory is less than even the smallest plan needs "
                         f"({memory_needed_gb(chosen.params_b, 'qlora', seq_len)} GB). Try a shorter --seq-len.")
    batch = 1
    while fits and batch < 16 and memory_needed_gb(chosen.params_b, method, seq_len, batch * 2) <= gpu:
        batch *= 2
    grad_accum = max(1, 16 // batch)
    epochs = 3 if examples < 2000 else 2 if examples < 10000 else 1
    if examples and examples < 100:
        notes.append(f"Only {examples} training examples. LoRA can learn a style from that, but a few hundred "
                     "gives a result you can measure.")
    if method == "qlora":
        notes.append("QLoRA loads the base model in 4-bit, which needs the bitsandbytes package and an NVIDIA card.")
    return Plan(base=chosen.key, hf_id=chosen.hf_id, ollama_base=chosen.ollama, method=method, batch_size=batch,
                grad_accum=grad_accum, seq_len=seq_len, epochs=epochs, lora_rank=16,
                learning_rate=2e-4 if method == "qlora" else 1e-4,
                est_memory_gb=memory_needed_gb(chosen.params_b, method, seq_len, batch), gpu_memory_gb=gpu,
                fits=fits, licence_note=chosen.licence_note, notes=notes)


def render(plan: Plan) -> str:
    lines = [f"Base model: {plan.base} ({plan.hf_id}); in Ollama: {plan.ollama_base}",
             f"Licence: {plan.licence_note}",
             f"Method: {plan.method.upper()}, rank {plan.lora_rank}, learning rate {plan.learning_rate:g}",
             f"Batch {plan.batch_size} x {plan.grad_accum} accumulation steps, sequence length {plan.seq_len}, "
             f"{plan.epochs} epoch(s)",
             f"Estimated graphics memory: {plan.est_memory_gb} GB of {plan.gpu_memory_gb:g} GB "
             f"({'fits' if plan.fits else 'does not fit'})"]
    lines += [f"Note: {n}" for n in plan.notes]
    return "\n".join(lines)
