"""LoRA fine-tuning of a small chat model on your own chat data (roadmap Phase 4, part 2).

LoRA keeps the base model's weights frozen and learns two small matrices per adapted layer,
A (rank x in) and B (out x rank), so the layer computes W x + (alpha / rank) * B A x. B starts at zero,
so training starts from the base model's own answers. Only A and B are trained and saved: a few MB
instead of the gigabytes of the base model.

What this module does, with PyTorch alone:
- `apply_lora` swaps chosen linear layers (by default the attention and MLP projections of llama-style
  models) for LoRA layers and freezes everything else;
- `encode_chat` turns one chat example into token ids with labels on the assistant's words only, so the
  model learns to answer, not to repeat the questions;
- `train` runs the loop: AdamW, warm-up then linear decay, gradient accumulation and clipping, a
  validation loss each epoch, and the batch halved on an out-of-memory error;
- `save_adapter` writes the adapter in the Hugging Face PEFT layout (adapter_config.json and
  adapter_model.safetensors), which PEFT, Ollama and llama.cpp's converter all read. It never uses
  pickle. `chat lora-gguf` (aistudio.chat.gguf) turns it into a GGUF file for Ollama's ADAPTER line.

Loading a real base model and its tokenizer needs the `lora` extra (Hugging Face transformers):
pip install "aistudio[torch,lora]". The model is read from a folder on this computer; it is only
downloaded from the Hugging Face hub when the command says --download and the workspace setting
privacy.network_allowed is on. 4-bit QLoRA (bitsandbytes) is not built yet: this trains in 16 or 32 bit.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from aistudio.torchfam import TorchMissing, _is_oom, _torch

LLAMA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
IGNORE = -100
TRANSFORMERS_HINT = 'Loading a base model needs transformers. Install it with: pip install "aistudio[torch,lora]"'


# ---- LoRA layers ------------------------------------------------------------------------------
def _lora_linear_class():
    torch = _torch()
    nn = torch.nn

    class LoRALinear(nn.Module):
        """A frozen nn.Linear plus a trainable low-rank update."""

        def __init__(self, base: "nn.Linear", r: int, alpha: float, dropout: float):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.r, self.alpha, self.scale = r, alpha, alpha / r
            dev, dt = base.weight.device, base.weight.dtype
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.merged = False
            self._dtype = dt

        @property
        def weight(self):  # some model code reads .weight (for example to pick a dtype)
            return self.base.weight

        def forward(self, x):
            out = self.base(x)
            if self.merged:
                return out
            upd = (self.drop(x).to(torch.float32) @ self.lora_A.t()) @ self.lora_B.t()
            return out + (upd * self.scale).to(out.dtype)

        def merge(self):
            if not self.merged:
                with torch.no_grad():
                    delta = (self.lora_B @ self.lora_A) * self.scale
                    self.base.weight += delta.to(self.base.weight.dtype)
                self.merged = True

    return LoRALinear


def apply_lora(model, targets: Iterable[str] = LLAMA_TARGETS, r: int = 16, alpha: float | None = None,
               dropout: float = 0.05) -> list[str]:
    """Replace every nn.Linear whose name ends with one of `targets`. Returns the adapted module names."""
    torch = _torch()
    if r < 1:
        raise ValueError("the LoRA rank must be 1 or more")
    alpha = float(alpha if alpha is not None else 2 * r)
    LoRALinear = _lora_linear_class()
    targets = tuple(targets)
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in targets:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, LoRALinear(mod, r, alpha, dropout))
            names.append(name)
    if not names:
        raise ValueError(f"no linear layer is named {', '.join(targets)}; pick --targets from this model's layers")
    return names


def lora_modules(model) -> dict[str, Any]:
    return {n: m for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "lora_B")}


def trainable_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return train, total


def merge_lora(model) -> int:
    """Fold every LoRA update into its base weight (for a merged export). Returns how many merged."""
    mods = lora_modules(model)
    for m in mods.values():
        m.merge()
    return len(mods)


# ---- adapter files (PEFT layout) --------------------------------------------------------------
def peft_name(module: str, which: str) -> str:
    return f"base_model.model.{module}.lora_{which}.weight"


def save_adapter(model, out_dir: str | Path, *, base: str, targets: Iterable[str], r: int, alpha: float,
                 dropout: float, architecture: str = "", base_model_class: str = "",
                 extra: dict | None = None) -> Path:
    from aistudio.registry import write_safetensors
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for name, m in lora_modules(model).items():
        tensors[peft_name(name, "A")] = m.lora_A.detach().float().cpu().numpy()
        tensors[peft_name(name, "B")] = m.lora_B.detach().float().cpu().numpy()
    if not tensors:
        raise ValueError("this model has no LoRA layers to save")
    write_safetensors(out_dir / "adapter_model.safetensors", tensors, {"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": int(r),
           "lora_alpha": float(alpha), "lora_dropout": float(dropout), "target_modules": sorted(set(targets)),
           "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
           "aistudio_architecture": architecture, "base_model_class": base_model_class}
    cfg.update(extra or {})
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_adapter(model, adapter_dir: str | Path) -> dict:
    """Apply a saved adapter to a fresh base model (the same one it was trained on)."""
    from aistudio.registry import read_safetensors
    torch = _torch()
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    apply_lora(model, cfg["target_modules"], r=int(cfg["r"]), alpha=float(cfg["lora_alpha"]), dropout=0.0)
    tensors, _ = read_safetensors(adapter_dir / "adapter_model.safetensors")
    mods = lora_modules(model)
    seen = set()
    for key, arr in tensors.items():
        if not key.startswith("base_model.model.") or ".lora_" not in key:
            raise ValueError(f"unexpected tensor {key} in the adapter")
        module, which = key[len("base_model.model."):].rsplit(".lora_", 1)
        which = which.split(".")[0]
        if module not in mods:
            raise ValueError(f"the adapter has {module}, which this base model lacks; was it trained on another base?")
        param = getattr(mods[module], f"lora_{which}")
        if tuple(param.shape) != arr.shape:
            raise ValueError(f"{key}: shape {arr.shape} does not fit this base model's {tuple(param.shape)}")
        with torch.no_grad():
            param.copy_(torch.from_numpy(arr))
        seen.add(module)
    missing = set(mods) - seen
    if missing:
        raise ValueError(f"the adapter has no weights for {sorted(missing)[0]} and {len(missing) - 1} more")
    return cfg


# ---- chat data -> tokens ----------------------------------------------------------------------
def _template_ids(tokenizer, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(ids, dict) or hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def encode_chat(tokenizer, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """Token ids and labels for one chat. Labels are IGNORE except on assistant replies (and their end
    token), found by rendering the chat one turn at a time with the tokenizer's own chat template.
    Returns None when no assistant token fits in max_len."""
    ids = _template_ids(tokenizer, messages, False)
    labels = [IGNORE] * len(ids)
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        prefix = _template_ids(tokenizer, messages[:i], True)
        start, end = len(prefix), len(_template_ids(tokenizer, messages[:i + 1], False))
        if ids[:start] != prefix:
            raise ValueError("this tokenizer's chat template is not built turn by turn; it cannot mark the answers")
        for j in range(start, min(end, len(ids))):
            labels[j] = ids[j]
    ids, labels = ids[:max_len], labels[:max_len]
    if all(x == IGNORE for x in labels[1:]):
        return None
    return ids, labels


def encode_rows(tokenizer, rows: list[dict], max_len: int) -> tuple[list[tuple[list[int], list[int]]], int]:
    out, dropped = [], 0
    for r in rows:
        enc = encode_chat(tokenizer, r["messages"], max_len)
        if enc is None:
            dropped += 1
        else:
            out.append(enc)
    return out, dropped


def _batches(items, bs: int, pad_id: int, rng: random.Random | None, torch, device):
    order = list(range(len(items)))
    if rng is not None:
        rng.shuffle(order)
    for k in range(0, len(order), bs):
        chunk = [items[i] for i in order[k:k + bs]]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for r, (a, b) in enumerate(chunk):
            ids[r, :len(a)] = torch.tensor(a)
            lab[r, :len(b)] = torch.tensor(b)
            mask[r, :len(a)] = 1
        yield ids.to(device), lab.to(device), mask.to(device)


def _loss(model, ids, labels, mask, torch):
    out = model(input_ids=ids, attention_mask=mask)
    logits = out.logits if hasattr(out, "logits") else out
    logits = logits[:, :-1, :].float()
    target = labels[:, 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                                             ignore_index=IGNORE, reduction="sum"), int((target != IGNORE).sum())


def evaluate(model, items, *, batch_size: int, pad_id: int, device: str) -> float | None:
    """Mean loss per answer token over `items` (None for an empty set)."""
    torch = _torch()
    if not items:
        return None
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ids, lab, mask in _batches(items, batch_size, pad_id, None, torch, device):
            loss, n = _loss(model, ids, lab, mask, torch)
            total, count = total + float(loss), count + n
    return total / max(count, 1)


# ---- training ---------------------------------------------------------------------------------
def train(model, tokenizer, train_rows: list[dict], *, val_rows: list[dict] | None = None,
          targets: Iterable[str] = LLAMA_TARGETS, r: int = 16, alpha: float | None = None,
          dropout: float = 0.05, lr: float = 2e-4, epochs: int = 2, batch_size: int = 4,
          grad_accum: int = 4, max_len: int = 1024, warmup: float = 0.03, device: str = "cpu",
          seed: int = 0, progress: Callable[[dict], None] | None = None) -> dict[str, Any]:
    """Add LoRA layers to `model` and train them on chat rows ({"messages": [...]}) in place."""
    torch = _torch()
    if not train_rows:
        raise ValueError("there are no training examples")
    if epochs < 1 or batch_size < 1 or grad_accum < 1 or lr <= 0:
        raise ValueError("epochs, batch size and gradient accumulation must be 1 or more, and lr above 0")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pad_id = tokenizer.pad_token_id if getattr(tokenizer, "pad_token_id", None) is not None else \
        (getattr(tokenizer, "eos_token_id", None) or 0)
    items, dropped = encode_rows(tokenizer, train_rows, max_len)
    if not items:
        raise ValueError(f"no example has an answer inside the first {max_len} tokens; raise --max-len")
    val_items, _ = encode_rows(tokenizer, val_rows or [], max_len)
    alpha = float(alpha if alpha is not None else 2 * r)
    names = apply_lora(model, targets, r=r, alpha=alpha, dropout=dropout)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(items) / (batch_size * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warm = max(1, int(total_steps * warmup)) if warmup > 0 else 0

    def lr_at(step: int) -> float:
        if warm and step < warm:
            return lr * (step + 1) / warm
        return lr * max(0.0, (total_steps - step) / max(1, total_steps - warm))

    t0, step, bs, oom_retries, history = time.time(), 0, batch_size, 0, []
    base_val = evaluate(model, val_items, batch_size=bs, pad_id=pad_id, device=device)
    for epoch in range(1, epochs + 1):
        while True:
            state = {k: v.detach().clone() for k, v in ((n, p) for n, p in model.named_parameters() if p.requires_grad)}
            opt_state = copy.deepcopy(opt.state_dict())
            try:
                model.train()
                tot, cnt, micro, start_step = 0.0, 0, 0, step
                opt.zero_grad(set_to_none=True)
                for ids, lab, mask in _batches(items, bs, pad_id, rng, torch, device):
                    loss_sum, n = _loss(model, ids, lab, mask, torch)
                    (loss_sum / max(n, 1) / grad_accum).backward()
                    tot, cnt, micro = tot + float(loss_sum.detach()), cnt + n, micro + 1
                    if micro % grad_accum == 0:
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        for g in opt.param_groups:
                            g["lr"] = lr_at(step)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        step += 1
                if micro % grad_accum:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    for g in opt.param_groups:
                        g["lr"] = lr_at(step)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                break
            except RuntimeError as exc:
                if not _is_oom(exc) or bs == 1:
                    raise
                oom_retries += 1
                bs = max(1, bs // 2)
                step = start_step
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in state:
                            p.copy_(state[n])
                opt.load_state_dict(opt_state)
                if device == "cuda":
                    torch.cuda.empty_cache()
        val = evaluate(model, val_items, batch_size=bs, pad_id=pad_id, device=device)
        row = {"epoch": epoch, "train_loss": round(tot / max(cnt, 1), 4),
               "val_loss": None if val is None else round(val, 4), "batch_size": bs}
        history.append(row)
        if progress:
            progress(row)
    trainable, total = trainable_parameters(model)
    return {"adapted_layers": len(names), "trainable_params": trainable, "total_params": total,
            "rank": r, "alpha": alpha, "dropout": dropout, "lr": lr, "epochs": epochs,
            "batch_size": bs, "start_batch_size": batch_size, "grad_accum": grad_accum, "max_len": max_len,
            "optimizer_steps": step, "oom_retries": oom_retries, "examples": len(items),
            "dropped_too_long": dropped, "val_examples": len(val_items),
            "val_loss_before": None if base_val is None else round(base_val, 4), "history": history,
            "seconds": round(time.time() - t0, 2), "device": device, "seed": seed}


# ---- base models (transformers) ---------------------------------------------------------------
def have_transformers() -> bool:
    import importlib.util
    return importlib.util.find_spec("transformers") is not None


def load_base(source: str, *, device: str = "cpu", download: bool = False, network_allowed: bool = False,
              dtype: str = "auto"):
    """(model, tokenizer, info) from a local folder, or from the Hugging Face hub when allowed."""
    _torch()
    if not have_transformers():
        raise TorchMissing(TRANSFORMERS_HINT)
    import transformers
    torch = _torch()
    local = Path(source).is_dir()
    if not local:
        if not download:
            raise ValueError(f"{source} is not a folder on this computer. Download the model first, or add "
                             "--download (needs privacy.network_allowed)")
        if not network_allowed:
            raise PermissionError("network calls are off (privacy.network_allowed is false); nothing was downloaded")
    want = {"auto": torch.float32 if device == "cpu" else torch.bfloat16, "fp32": torch.float32,
            "bf16": torch.bfloat16, "fp16": torch.float16}
    if dtype not in want:
        raise ValueError("dtype must be auto, fp32, bf16 or fp16")
    kw = {"local_files_only": local or not download}
    tok = transformers.AutoTokenizer.from_pretrained(source, **kw)
    model = transformers.AutoModelForCausalLM.from_pretrained(source, torch_dtype=want[dtype],
                                                              use_safetensors=True, **kw)
    if getattr(model.config, "use_cache", None):
        model.config.use_cache = False
    arch_class = (getattr(model.config, "architectures", None) or [type(model).__name__])[0]
    from aistudio.chat.gguf import ARCHITECTURES
    info = {"base": source, "base_model_class": arch_class,
            "architecture": ARCHITECTURES.get(arch_class, getattr(model.config, "model_type", ""))}
    return model, tok, info


def run_training(base: str, train_file: str | Path, out_dir: str | Path, *, test_file: str | Path | None = None,
                 device: str = "auto", download: bool = False, network_allowed: bool = False,
                 dtype: str = "auto", plan: dict | None = None, model_tokenizer=None,
                 progress: Callable[[dict], None] | None = None, **overrides) -> dict[str, Any]:
    """The `chat lora-train` command: read data, load the base, train, save the adapter and a report."""
    from aistudio.chat.dataset import read_jsonl, validate_example
    from aistudio.torchfam import pick_device
    out_dir = Path(out_dir)
    if (out_dir / "adapter_model.safetensors").exists() and not overrides.pop("force", False):
        raise ValueError(f"{out_dir} already holds an adapter; use --force to replace it")
    overrides.pop("force", None)
    rows = read_jsonl(train_file)
    problems = [p for i, r in enumerate(rows) for p in validate_example(r, i + 1)]
    if problems:
        raise ValueError(f"{Path(train_file).name}: {problems[0]}" + (f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""))
    val = read_jsonl(test_file) if test_file else []
    dev = pick_device(device)
    if model_tokenizer is not None:
        model, tok, info = model_tokenizer
    else:
        model, tok, info = load_base(base, device=dev, download=download, network_allowed=network_allowed, dtype=dtype)
    settings = {"r": 16, "lr": 2e-4, "epochs": 2, "batch_size": 4, "grad_accum": 4, "max_len": 1024}
    if plan:
        settings.update({"r": plan.get("lora_rank", 16), "lr": plan.get("learning_rate", 2e-4),
                         "epochs": plan.get("epochs", 2), "batch_size": plan.get("batch_size", 4),
                         "grad_accum": plan.get("grad_accum", 4), "max_len": plan.get("seq_len", 1024)})
    settings.update({k: v for k, v in overrides.items() if v is not None})
    summary = train(model, tok, rows, val_rows=val, device=dev, progress=progress, **settings)
    targets = sorted({n.split(".")[-1] for n in lora_modules(model)})
    save_adapter(model, out_dir, base=info.get("base", base), targets=targets, r=summary["rank"],
                 alpha=summary["alpha"], dropout=summary["dropout"], architecture=info.get("architecture", ""),
                 base_model_class=info.get("base_model_class", ""))
    report = {"base": info.get("base", base), "train_file": Path(train_file).name,
              "test_file": Path(test_file).name if test_file else None, **summary}
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def generate(model, tokenizer, messages: list[dict], *, max_new_tokens: int = 64, device: str = "cpu") -> str:
    """Greedy reply to a chat, for a quick look at what the adapter learned."""
    torch = _torch()
    ids = torch.tensor([_template_ids(tokenizer, messages, True)], device=device)
    model.eval()
    eos = getattr(tokenizer, "eos_token_id", None)
    out = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            o = model(input_ids=ids, attention_mask=torch.ones_like(ids))
            logits = o.logits if hasattr(o, "logits") else o
            nxt = int(logits[0, -1].argmax())
            if nxt == eos:
                break
            out.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=device)], dim=1)
    return tokenizer.decode(out)


def adapter_summary(adapter_dir: str | Path) -> dict:
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    from aistudio.registry import read_safetensors
    tensors, _ = read_safetensors(Path(adapter_dir) / "adapter_model.safetensors")
    return {"base": cfg.get("base_model_name_or_path"), "rank": cfg.get("r"), "alpha": cfg.get("lora_alpha"),
            "targets": cfg.get("target_modules"), "tensors": len(tensors),
            "params": int(sum(np.prod(a.shape) for a in tensors.values()))}
