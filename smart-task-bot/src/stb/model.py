"""Causal Transformer language model (decoder-only), PyTorch only.

Architecture:
- Learned token + position embeddings
- N pre-norm blocks: causal multi-head self-attention + GELU MLP
- Weight tying between input embedding and output head
- Generation: greedy / temperature / top-k sampling
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 8
    max_seq_len: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.vocab_size <= 0 or self.d_model <= 0 or self.n_layer <= 0:
            raise ValueError("vocab_size, d_model and n_layer must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        allowed = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**allowed)

    def approx_params(self) -> int:
        """Approximate parameter count (core blocks + tied embeddings)."""
        d = self.d_model
        core = 12 * self.n_layer * d * d  # attn(4d^2) + mlp(8d^2), ignoring norms/biases
        emb = self.vocab_size * d
        pos = self.max_seq_len * d
        return core + emb + pos


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.attn_norm = nn.LayerNorm(cfg.d_model)
        self.mlp_norm = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.attn_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.mlp_fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.mlp_proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, d = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)              # each: (bsz, n_head, seq, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(bsz, seq, d)
        x = x + self.drop(self.attn_out(y))

        h = self.mlp_norm(x)
        x = x + self.drop(self.mlp_proj(F.gelu(self.mlp_fc(h))))
        return x


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: one embedding matrix serves input + output.
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        bsz, seq = idx.shape
        if seq > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {seq} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        positions = torch.arange(seq, device=idx.device).unsqueeze(0)
        x = self.drop(self.token_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 40,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if temperature <= 0:
            raise ValueError("temperature must be > 0 (use greedy via temperature=None path)")
        was_training = self.training
        self.eval()
        try:
            ids = list(prompt_ids)
            for _ in range(max_new_tokens):
                window = ids[-self.cfg.max_seq_len:]
                x = torch.tensor([window], dtype=torch.long)
                logits, _ = self(x)
                next_logits = logits[0, -1] / float(temperature)
                if top_k is not None and top_k > 0:
                    kth = torch.topk(next_logits, k=min(top_k, next_logits.size(-1))).values[-1]
                    next_logits = torch.where(
                        next_logits < kth,
                        torch.full_like(next_logits, float("-inf")),
                        next_logits,
                    )
                probs = F.softmax(next_logits, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
                ids.append(nxt)
            return ids
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int = 40) -> list[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        was_training = self.training
        self.eval()
        try:
            ids = list(prompt_ids)
            for _ in range(max_new_tokens):
                window = ids[-self.cfg.max_seq_len:]
                x = torch.tensor([window], dtype=torch.long)
                logits, _ = self(x)
                ids.append(int(torch.argmax(logits[0, -1]).item()))
            return ids
        finally:
            if was_training:
                self.train()
