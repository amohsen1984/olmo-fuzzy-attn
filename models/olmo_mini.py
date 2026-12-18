"""OLMo-Mini: a faithfully OLMo-styled tiny decoder-only language model.

Architecture mirrors AllenAI OLMo's design choices:
  - RMSNorm (not LayerNorm) for pre-norm on attention and FFN sub-layers
  - Rotary Position Embeddings (RoPE) applied to Q and K
  - SwiGLU feed-forward network (SiLU gate × linear branch, then project down)
  - No bias in attention projections or FFN weights
  - Causal (decoder-only) attention
  - Pluggable attention class — swap standard / FSA-G / FSA-T without touching the block

The attention class must accept (q, k, v, causal_mask) where q/k/v are
shape [B, H, T, d_h] and causal_mask is bool [1, 1, T, T].
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# Sub-modules
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputes RoPE sin/cos tables up to max_seq_len."""
    def __init__(self, d_head: int, max_seq_len: int = 2048, base: int = 10_000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2).float() / d_head))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)       # [T, d_head/2]
        emb = torch.cat([freqs, freqs], dim=-1)     # [T, d_head]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])  # [1,1,T,d]
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, seq_len: int):
        return (
            self.cos_cached[:, :, :seq_len, :],
            self.sin_cached[:, :, :seq_len, :],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor):
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    """SwiGLU FFN: out = W2( SiLU(W1 x) ⊙ W3 x ).  No bias (OLMo style)."""
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ffn, bias=False)   # gate pre-activation
        self.w2 = nn.Linear(d_ffn,   d_model, bias=False)  # output projection
        self.w3 = nn.Linear(d_model, d_ffn, bias=False)   # value branch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------

class OLMoMiniBlock(nn.Module):
    """Single decoder block: pre-norm attention + pre-norm SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        attn_cls,                       # one of the causal attention classes
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_head  = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model

        # No-bias projections (OLMo style)
        self.q_proj   = nn.Linear(d_model, d_model, bias=False)
        self.k_proj   = nn.Linear(d_model, d_model, bias=False)
        self.v_proj   = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm  = RMSNorm(d_model)
        self.ffn       = SwiGLU(d_model, d_ffn)
        self.attn      = attn_cls(n_heads, self.d_head, dropout)
        self.drop       = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,                # [B, T, d]
        cos: torch.Tensor,              # [1, 1, T, d_head]
        sin: torch.Tensor,
        causal_mask: torch.Tensor,      # bool [1, 1, T, T]
    ) -> torch.Tensor:
        B, T, D = x.shape

        # --- Attention sub-layer (pre-norm) ---
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        attn_out = self.attn(q, k, v, causal_mask)             # [B,H,T,d_h]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.out_proj(attn_out))

        # --- FFN sub-layer (pre-norm) ---
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class OLMoMini(nn.Module):
    """OLMo-faithful tiny decoder-only LM.

    Parameters
    ----------
    vocab_size : int
    d_model    : int    — embedding / hidden dimension
    n_heads    : int    — number of attention heads
    n_layers   : int    — number of transformer blocks
    d_ffn      : int    — SwiGLU inner dimension (OLMo uses ≈ 8/3 * d_model)
    max_seq_len: int
    attn_cls   :        — causal attention class to use in every block
    dropout    : float
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ffn: int,
        max_seq_len: int,
        attn_cls,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model     = d_model
        self.n_heads     = n_heads
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.rotary    = RotaryEmbedding(d_model // n_heads, max_seq_len)

        self.blocks = nn.ModuleList([
            OLMoMiniBlock(d_model, n_heads, d_ffn, attn_cls, dropout)
            for _ in range(n_layers)
        ])

        self.norm    = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (OLMo ties token embedding ↔ lm_head)
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.weight is not self.token_emb.weight:
                nn.init.normal_(m.weight, std=0.02)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular bool mask: True where future tokens must be hidden."""
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1
                          ).unsqueeze(0).unsqueeze(0)   # [1,1,T,T]

    def forward(
        self,
        input_ids: torch.Tensor,            # [B, T]
        targets: Optional[torch.Tensor] = None,  # [B, T]  — for loss computation
    ):
        B, T = input_ids.shape
        x = self.token_emb(input_ids)       # [B, T, d]

        cos, sin     = self.rotary(T)
        causal_mask  = self._causal_mask(T, input_ids.device)

        for block in self.blocks:
            x = block(x, cos, sin, causal_mask)

        x      = self.norm(x)
        logits = self.lm_head(x)            # [B, T, vocab_size]

        loss = None
        if targets is not None:
            # Shift: predict token t+1 from position t
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
                ignore_index=0,             # 0 = <pad>
            )

        return logits, loss

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def learned_sigmas(self) -> dict[str, list[float]]:
        """Extract learned σ / width values per block for FSA variants."""
        result = {}
        for i, block in enumerate(self.blocks):
            attn = block.attn
            if hasattr(attn, "sigma"):
                result[f"layer_{i}"] = attn.sigma.detach().cpu().tolist()
            elif hasattr(attn, "width"):
                result[f"layer_{i}"] = attn.width.detach().cpu().tolist()
        return result
