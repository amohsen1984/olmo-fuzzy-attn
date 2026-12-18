"""Standard scaled dot-product causal attention.

Receives pre-projected Q, K, V (shape [B, H, T, d_h]) from the OLMo-mini block.
RoPE is applied by the caller before this module sees Q/K.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardCausalAttention(nn.Module):
    def __init__(self, n_heads: int, d_head: int, dropout: float = 0.0):
        super().__init__()
        self.scale = d_head ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal_mask: torch.Tensor,          # bool [1,1,T,T]: True → mask out
    ) -> torch.Tensor:
        # q, k, v: [B, H, T, d_h]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # [B,H,T,T]
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return torch.matmul(weights, v)                               # [B,H,T,d_h]
