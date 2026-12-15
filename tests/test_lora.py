"""Phase 4 part 2: LoRA fine-tuning and GGUF adapter export.

The GGUF tests need only numpy and run everywhere. The training tests need torch and use a tiny
llama-shaped model built in tests/lora_toy.py, so nothing is downloaded. The CI torch job also has
transformers and the gguf package: there the adapter is trained on a real (randomly initialised)
transformers Llama and read back with llama.cpp's own gguf reader.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from aistudio.chat import gguf
from aistudio.cli import main
from aistudio.registry import write_safetensors

HAVE_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="needs torch")
sys.path.insert(0, str(Path(__file__).parent))


def fake_adapter(folder: Path, r=4, layers=2, dim=8, arch="llama") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t = {}
    for n in range(layers):
        for mod in ("self_attn.q_proj", "mlp.down_proj"):
            out_dim = dim
            t[f"base_model.model.model.layers.{n}.{mod}.lora_A.weight"] = rng.standard_normal((r, dim)).astype(np.float32)
            t[f"base_model.model.model.layers.{n}.{mod}.lora_B.weight"] = rng.standard_normal((out_dim, r)).astype(np.float32)
    write_safetensors(folder / "adapter_model.safetensors", t)
    cfg = {"peft_type": "LORA", "r": r, "lora_alpha": 2.0 * r, "target_modules": ["q_proj", "down_proj"],
           "base_model_name_or_path": "toy", "aistudio_architecture": arch}
    (folder / "adapter_config.json").write_text(json.dumps(cfg))
    return folder


# ---- GGUF (numpy only) ------------------------------------------------------------------------
def test_gguf_round_trip_keeps_metadata_shapes_and_values(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    b = np.linspace(-1, 1, 5).astype(np.float16)
    meta = {"general.architecture": "llama", "adapter.lora.alpha": 16.0, "flag": True, "count": 7,
            "big": 2 ** 40, "neg": -3, "names": ["a", "b"], "nums": [1, 2, 3]}
    gguf.write(tmp_path / "x.gguf", meta, {"t.a": a, "t.b": b})
    raw = (tmp_path / "x.gguf").read_bytes()
    assert raw[:4] == b"GGUF" and int.from_bytes(raw[4:8], "little") == 3
    m, t = gguf.read(tmp_path / "x.gguf")
    for k, v in meta.items():
        assert m[k] == pytest.approx(v) if isinstance(v, float) else m[k] == v
    assert m["general.alignment"] == 32
    np.testing.assert_array_equal(t["t.a"], a)
    np.testing.assert_array_equal(t["t.b"], b)
    assert t["t.b"].dtype == np.float16


def test_gguf_refuses_bad_input(tmp_path):
    with pytest.raises(gguf.GGUFError, match="float32 and float16"):
        gguf.write(tmp_path / "x.gguf", {}, {"t": np.zeros(3, dtype=np.int64)})
    (tmp_path / "no.gguf").write_bytes(b"NOPE" + b"\0" * 20)
    with pytest.raises(gguf.GGUFError, match="not a GGUF"):
        gguf.read(tmp_path / "no.gguf")
    gguf.write(tmp_path / "ok.gguf", {"k": 1}, {"t": np.ones((4, 4), np.float32)})
    (tmp_path / "cut.gguf").write_bytes((tmp_path / "ok.gguf").read_bytes()[:60])
    with pytest.raises(gguf.GGUFError):
        gguf.read(tmp_path / "cut.gguf")


def test_layer_names_follow_llama_cpp():
    assert gguf.gguf_name("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight") == "blk.3.attn_q.weight.lora_a"
    assert gguf.gguf_name("base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight") == "blk.0.attn_output.weight.lora_b"
    assert gguf.gguf_name("base_model.model.model.layers.11.mlp.down_proj.lora_A.weight") == "blk.11.ffn_down.weight.lora_a"
    with pytest.raises(gguf.GGUFError, match="no name"):
        gguf.gguf_name("base_model.model.lm_head.lora_A.weight")


def test_adapter_to_gguf_writes_llama_cpp_adapter_layout(tmp_path):
    ad = fake_adapter(tmp_path / "ad", r=4, layers=2, dim=8)
    info = gguf.adapter_to_gguf(ad, tmp_path / "a.gguf")
    assert info == {"out": str(tmp_path / "a.gguf"), "architecture": "llama", "tensors": 8, "layers": 4,
                    "rank": 4, "alpha": 8.0, "dtype": "f32"}
    meta, t = gguf.read(tmp_path / "a.gguf")
    assert meta["general.type"] == "adapter" and meta["adapter.type"] == "lora"
    assert meta["adapter.lora.alpha"] == 8.0 and meta["general.architecture"] == "llama"
    assert t["blk.1.attn_q.weight.lora_a"].shape == (4, 8)   # [rank, in], as llama.cpp expects
    assert t["blk.1.ffn_down.weight.lora_b"].shape == (8, 4)  # [out, rank]
    with pytest.raises(gguf.GGUFError, match="already exists"):
        gguf.adapter_to_gguf(ad, tmp_path / "a.gguf")
    half = gguf.adapter_to_gguf(ad, tmp_path / "a.gguf", f16=True, force=True)
    assert half["dtype"] == "f16" and gguf.read(tmp_path / "a.gguf")[1]["blk.0.attn_q.weight.lora_a"].dtype == np.float16


def test_lora_gguf_command_and_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ad = fake_adapter(tmp_path / "ad", arch="")
    assert main(["chat", "lora-gguf", str(ad)]) == 2  # architecture unknown
    assert "--arch" in capsys.readouterr().err
    assert main(["chat", "lora-gguf", str(ad), "--arch", "qwen2"]) == 0
    assert gguf.read(ad / "adapter.gguf")[0]["general.architecture"] == "qwen2"
    assert main(["chat", "lora-gguf", str(tmp_path / "missing")]) == 2
    assert "chat.lora_gguf" in (tmp_path / ".aistudio" / "audit.log").read_text()


def test_lora_train_needs_torch_or_transformers(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from aistudio.chat import lora
    from aistudio.chat.dataset import write_jsonl
    from lora_rows import rows
    write_jsonl(tmp_path / "train.jsonl", rows())
    monkeypatch.setattr(lora, "have_transformers", lambda: False)
    if HAVE_TORCH:
        code = main(["chat", "lora-train", "--base", str(tmp_path), "--data", "train.jsonl", "-o", "ad"])
        assert code == 1 and "transformers" in capsys.readouterr().err
    else:
        code = main(["chat", "lora-train", "--base", str(tmp_path), "--data", "train.jsonl", "-o", "ad"])
        assert code == 1 and "PyTorch is not installed" in capsys.readouterr().err
    assert not (tmp_path / "ad").exists()


# ---- training (torch) -------------------------------------------------------------------------
@needs_torch
def test_encode_chat_labels_only_the_answers():
    from aistudio.chat.lora import IGNORE, encode_chat
    from lora_toy import ToyTokenizer
    tok = ToyTokenizer()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"}, {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok"}]
    ids, labels = encode_chat(tok, msgs, 100)
    learned = tok.decode([i for i, lab in zip(ids, labels) if lab != IGNORE])
    assert learned == "yook"  # both answers (plus their end tokens), none of the questions or roles
    assert sum(lab != IGNORE for lab in labels) == 6
    assert encode_chat(tok, msgs, 8) is None  # no answer fits in 8 tokens


@needs_torch
def test_lora_learns_answers_with_a_frozen_base(tmp_path):
    import torch
    from aistudio.chat import lora
    from lora_toy import ToyLlama, ToyTokenizer, toy_rows
    model, tok, rows = ToyLlama(), ToyTokenizer(), toy_rows()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    s = lora.train(model, tok, rows, val_rows=rows, r=8, lr=1e-2, epochs=80, batch_size=6, grad_accum=1,
                   max_len=64, dropout=0.0)
    assert s["adapted_layers"] == 14 and s["trainable_params"] < s["total_params"] / 4
    assert s["history"][-1]["val_loss"] < s["val_loss_before"] / 2
    answers = [lora.generate(model, tok, r["messages"][:2], max_new_tokens=10) for r in rows]
    assert answers == [r["messages"][-1]["content"] for r in rows]
    for n, p in model.named_parameters():  # base weights never move; only lora_A and lora_B train
        if "lora_" not in n:
            assert torch.equal(p, before[n.replace(".base.", ".")])


@needs_torch
def test_adapter_saves_without_pickle_reloads_and_merges(tmp_path):
    import torch
    from aistudio.chat import lora
    from lora_toy import ToyLlama, ToyTokenizer, toy_rows
    model, tok, rows = ToyLlama(), ToyTokenizer(), toy_rows()
    lora.train(model, tok, rows, r=4, lr=1e-2, epochs=20, batch_size=6, grad_accum=1, max_len=64, dropout=0.0)
    lora.save_adapter(model, tmp_path / "ad", base="toy", targets=lora.LLAMA_TARGETS, r=4, alpha=8.0,
                      dropout=0.0, architecture="llama")
    cfg = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    assert cfg["peft_type"] == "LORA" and cfg["r"] == 4 and cfg["lora_alpha"] == 8.0
    assert b"pickle" not in (tmp_path / "ad" / "adapter_model.safetensors").read_bytes()[:200]
    assert lora.adapter_summary(tmp_path / "ad")["tensors"] == 28

    ids = torch.tensor([tok.apply_chat_template(rows[0]["messages"][:2], add_generation_prompt=True)])
    want = model(ids).logits
    fresh = ToyLlama()
    lora.load_adapter(fresh, tmp_path / "ad")
    assert torch.allclose(fresh(ids).logits, want, atol=1e-5)
    assert lora.merge_lora(fresh) == 14
    assert torch.allclose(fresh(ids).logits, want, atol=1e-4)

    other = ToyLlama(dim=32)
    with pytest.raises(ValueError, match="shape"):
        lora.load_adapter(other, tmp_path / "ad")
    info = gguf.adapter_to_gguf(tmp_path / "ad", tmp_path / "ad.gguf")
    assert info["layers"] == 14 and info["rank"] == 4


@needs_torch
def test_out_of_memory_halves_the_batch(monkeypatch):
    from aistudio.chat import lora
    from lora_toy import ToyLlama, ToyTokenizer, toy_rows
    real, calls = lora._loss, {"n": 0}

    def flaky(model, ids, labels, mask, torch):
        if ids.shape[0] > 2:
            calls["n"] += 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(model, ids, labels, mask, torch)

    monkeypatch.setattr(lora, "_loss", flaky)
    s = lora.train(ToyLlama(), ToyTokenizer(), toy_rows(), r=2, epochs=2, batch_size=8, grad_accum=1, max_len=64)
    assert s["batch_size"] == 2 and s["oom_retries"] == 2 and calls["n"] == 2


@needs_torch
def test_bad_settings_and_data_are_refused(tmp_path):
    from aistudio.chat import lora
    from lora_toy import ToyLlama, ToyTokenizer, toy_rows
    with pytest.raises(ValueError, match="no training examples"):
        lora.train(ToyLlama(), ToyTokenizer(), [])
    with pytest.raises(ValueError, match="1 or more"):
        lora.train(ToyLlama(), ToyTokenizer(), toy_rows(), epochs=0)
    with pytest.raises(ValueError, match="no linear layer"):
        lora.train(ToyLlama(), ToyTokenizer(), toy_rows(), targets=("nope",))
    with pytest.raises(ValueError, match="raise --max-len"):
        lora.train(ToyLlama(), ToyTokenizer(), toy_rows(), max_len=4)


@needs_torch
def test_run_training_writes_adapter_and_report(tmp_path, monkeypatch):
    from aistudio.chat import lora
    from aistudio.chat.dataset import write_jsonl
    from lora_toy import ToyLlama, ToyTokenizer, toy_rows
    write_jsonl(tmp_path / "train.jsonl", toy_rows())
    write_jsonl(tmp_path / "bad.jsonl", [{"messages": []}])
    toy = (ToyLlama(), ToyTokenizer(), {"base": "toy", "architecture": "llama", "base_model_class": "LlamaForCausalLM"})
    rep = lora.run_training("toy", tmp_path / "train.jsonl", tmp_path / "ad", test_file=tmp_path / "train.jsonl",
                            device="cpu", model_tokenizer=toy, r=4, epochs=3, batch_size=6, grad_accum=1,
                            lr=5e-3, max_len=64, dropout=0.0)
    assert rep["examples"] == 6 and len(rep["history"]) == 3 and rep["val_examples"] == 6
    saved = json.loads((tmp_path / "ad" / "training_report.json").read_text())
    assert saved["base"] == "toy" and saved["rank"] == 4
    cfg = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    assert cfg["aistudio_architecture"] == "llama" and set(cfg["target_modules"]) == set(lora.LLAMA_TARGETS)
    with pytest.raises(ValueError, match="already holds an adapter"):
        lora.run_training("toy", tmp_path / "train.jsonl", tmp_path / "ad", model_tokenizer=toy, device="cpu")
    with pytest.raises(ValueError, match="bad.jsonl"):
        lora.run_training("toy", tmp_path / "bad.jsonl", tmp_path / "ad2", model_tokenizer=toy, device="cpu")


@needs_torch
def test_base_model_is_never_downloaded_without_permission(tmp_path):
    from aistudio.chat import lora
    if not lora.have_transformers():
        pytest.skip("needs transformers")
    with pytest.raises(ValueError, match="not a folder"):
        lora.load_base("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    with pytest.raises(PermissionError, match="network calls are off"):
        lora.load_base("HuggingFaceTB/SmolLM2-1.7B-Instruct", download=True, network_allowed=False)


@needs_torch
def test_real_transformers_llama_trains_and_gguf_reads_back_with_llama_cpp_reader(tmp_path, monkeypatch, capsys):
    """CI only: a randomly initialised transformers Llama saved to a folder, trained through the CLI,
    converted to GGUF and read back with the gguf package from llama.cpp."""
    transformers = pytest.importorskip("transformers")
    gguf_pkg = pytest.importorskip("gguf")
    from aistudio.chat.dataset import write_jsonl
    from lora_toy import toy_rows
    monkeypatch.chdir(tmp_path)
    cfg = transformers.LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    transformers.LlamaForCausalLM(cfg).save_pretrained(tmp_path / "base", safe_serialization=True)
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, **{chr(c): i + 3 for i, c in enumerate(range(32, 125))}}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", bos_token="<s>", eos_token="</s>")
    fast.chat_template = ("{% for m in messages %}<s>{{ m['role'] }}:{{ m['content'] }}</s>{% endfor %}"
                          "{% if add_generation_prompt %}<s>assistant:{% endif %}")
    fast.save_pretrained(tmp_path / "base")
    write_jsonl(tmp_path / "train.jsonl", toy_rows())
    code = main(["chat", "lora-train", "--base", str(tmp_path / "base"), "--data", "train.jsonl", "-o", "ad",
                 "--rank", "4", "--epochs", "2", "--batch", "3", "--grad-accum", "1", "--max-len", "64",
                 "--device", "cpu"])
    assert code == 0, capsys.readouterr().err
    assert main(["chat", "lora-gguf", "ad"]) == 0
    reader = gguf_pkg.GGUFReader(str(tmp_path / "ad" / "adapter.gguf"))
    names = {t.name: t for t in reader.tensors}
    assert len(names) == 2 * 2 * 7 and "blk.1.attn_k.weight.lora_b" in names
    assert list(names["blk.0.attn_q.weight.lora_a"].shape) == [32, 4]  # ggml order: [in, rank]
    arch = reader.fields["general.architecture"]
    assert bytes(arch.parts[arch.data[0]]).decode() == "llama"
