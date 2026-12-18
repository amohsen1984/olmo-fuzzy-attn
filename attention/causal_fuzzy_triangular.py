"""FSA-T causal attention: triangular membership, hard zero beyond learned width w.

Triangular membership: μ(q,k) = relu(1 - ‖q-k‖ / w_h)
  - Exactly zero for pairs further apart than w_h → natural sparsity.
  - Linear decay gives a different gradient landscape than the Gaussian.
  - Per-head learnable width w_h controls the hard-cutoff radius.

Receives pre-projected, RoPE-rotated Q, K, V from OLMo-mini block.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyTriangularCausal(nn.Module):
    def __init__(self, n_heads: int, d_head: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.dropout = nn.Dropout(dropout)
        # Initialise raw_width to 1 → width ≈ softplus(1) + ε ≈ 1.31
        self.raw_width = nn.Parameter(torch.ones(n_heads))

    @property
    def width(self) -> torch.Tensor:
        """w_h > 0; softplus + floor prevents division-by-zero / zero-width."""
        return F.softplus(self.raw_width) + 1e-4

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal_mask: torch.Tensor,          # bool [1,1,T,T]: True → mask out
    ) -> torch.Tensor:
        # ---- Scaled L2 distance -----------------------------------------
        q_sq = (q ** 2).sum(-1, keepdim=True)
        k_sq = (k ** 2).sum(-1, keepdim=True).transpose(-2, -1)
        qk   = torch.matmul(q, k.transpose(-2, -1))
        dist_sq = (q_sq + k_sq - 2 * qk).clamp(min=0.0) / self.d_head
        # +ε inside sqrt to prevent NaN gradients exactly at zero distance
        dist = (dist_sq + 1e-9).sqrt()                              # [B,H,T,T]

        # ---- Triangular membership ---------------------------------------
        width = self.width.view(1, self.n_heads, 1, 1)
        membership = F.relu(1.0 - dist / width)                     # ∈ [0, 1]

        # ---- Causal masking (zero-out, consistent with fuzzy approach) --
        membership = membership.masked_fill(causal_mask, 0.0)

        # ---- Defuzzification (weighted average) -------------------------
        weights = membership / (membership.sum(-1, keepdim=True) + 1e-8)
        weights = self.dropout(weights)
        return torch.matmul(weights, v)                              # [B,H,T,d_h]
