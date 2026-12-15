"""A tiny llama-shaped model and a character tokenizer with a chat template, for the LoRA tests.

The module names match Hugging Face's Llama (model.layers.N.self_attn.q_proj ... mlp.down_proj), so the
same LoRA targets, adapter names and GGUF names apply as for a real base model, with nothing downloaded.
"""
from __future__ import annotations

import torch
from lora_rows import rows as toy_rows
from torch import nn

__all__ = ["ToyLlama", "ToyTokenizer", "toy_rows"]

SPECIALS = ["<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


class ToyTokenizer:
    def __init__(self):
        chars = [chr(c) for c in range(32, 127)]
        self.vocab = SPECIALS + chars
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.pad_token_id, self.eos_token_id = 0, self.index["<|end|>"]

    def _enc(self, text):
        return [self.index[c] for c in text if c in self.index]

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        ids = []
        for m in messages:
            ids += [self.index[f"<|{m['role']}|>"]] + self._enc(m["content"]) + [self.index["<|end|>"]]
        if add_generation_prompt:
            ids.append(self.index["<|assistant|>"])
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIALS))

    @property
    def eos(self):
        return self.index["<|end|>"]


class Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.v_proj, self.o_proj = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask):
        b, t, d = x.shape
        q, k, v = (p(x).view(b, t, self.h, d // self.h).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        keep = causal[None, None] & mask[:, None, None, :].bool()
        y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(dim, 2 * dim, bias=False), nn.Linear(dim, 2 * dim, bias=False)
        self.down_proj = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn, self.mlp = Attn(dim, heads), MLP(dim)

    def forward(self, x, mask):
        x = x + self.self_attn(self.input_layernorm(x), mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Inner(nn.Module):
    def __init__(self, vocab, dim, layers, heads, max_len):
        super().__init__()
        self.embed_tokens, self.pos = nn.Embedding(vocab, dim), nn.Embedding(max_len, dim)
        self.layers = nn.ModuleList(Layer(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)


class Out:
    def __init__(self, logits):
        self.logits = logits


class ToyLlama(nn.Module):
    def __init__(self, vocab=101, dim=48, layers=2, heads=4, max_len=128, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = Inner(vocab, dim, layers, heads, max_len)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        t = input_ids.shape[1]
        x = self.model.embed_tokens(input_ids) + self.model.pos(torch.arange(t, device=input_ids.device))[None]
        for layer in self.model.layers:
            x = layer(x, attention_mask)
        return Out(self.lm_head(self.model.norm(x)))
