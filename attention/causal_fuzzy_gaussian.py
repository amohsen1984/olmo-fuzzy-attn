"""FSA-G causal attention: Gaussian membership, non-competitive defuzzification.

Key differences from standard causal attention:
  - Similarity: exp(-‖q-k‖²/d_h / 2σ²)  instead of q·k/√d
  - Masking: set membership to 0.0 for future tokens (not -inf), so they
    simply contribute nothing to the weighted sum without distorting softmax.
  - Normalization: divide by Σμ + ε  (non-competitive, no mutual inhibition)
  - Per-head learnable σ controls receptive-field breadth.

Receives pre-projected, RoPE-rotated Q, K, V from OLMo-mini block.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyGaussianCausal(nn.Module):
    def __init__(self, n_heads: int, d_head: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.dropout = nn.Dropout(dropout)
        # Learnable raw σ per head; actual σ = softplus(raw) + floor
        self.raw_sigma = nn.Parameter(torch.zeros(n_heads))

    @property
    def sigma(self) -> torch.Tensor:
        """σ_h > 0 for all heads; softplus + floor prevents collapse to δ-fn."""
        return F.softplus(self.raw_sigma) + 1e-4

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal_mask: torch.Tensor,          # bool [1,1,T,T]: True → mask out
    ) -> torch.Tensor:
        # ---- Scaled squared L2 distance --------------------------------
        # Expand via ‖q-k‖² = ‖q‖² + ‖k‖² - 2 q·kᵀ  (avoids materialising diff)
        q_sq = (q ** 2).sum(-1, keepdim=True)                       # [B,H,T,1]
        k_sq = (k ** 2).sum(-1, keepdim=True).transpose(-2, -1)     # [B,H,1,T]
        qk   = torch.matmul(q, k.transpose(-2, -1))                 # [B,H,T,T]
        dist_sq = (q_sq + k_sq - 2 * qk).clamp(min=0.0) / self.d_head  # [B,H,T,T]
        # clamp(min=0) prevents tiny negatives from floating-point arithmetic

        # ---- Gaussian membership ----------------------------------------
        sigma = self.sigma.view(1, self.n_heads, 1, 1)
        membership = torch.exp(-dist_sq / (2 * sigma ** 2))         # ∈ (0, 1]

        # ---- Causal masking (zero-out, not -inf) ------------------------
        membership = membership.masked_fill(causal_mask, 0.0)

        # ---- Defuzzification (weighted average) -------------------------
        weights = membership / (membership.sum(-1, keepdim=True) + 1e-8)
        weights = self.dropout(weights)
        return torch.matmul(weights, v)                              # [B,H,T,d_h]
