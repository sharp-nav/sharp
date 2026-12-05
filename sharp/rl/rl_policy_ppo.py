"""Actor-critic block policy for PPO training.

Shared trunk → separate policy head (logits) + value head (V(s)).
Input per block: 4 task-relevant features + 2 broadcast budget channels.
Output: per-block categorical {SPLIT=0, KEEP=1, MERGE=2} + per-block value.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Action codes — must match GlobalSparseGrid.{SPLIT,KEEP,MERGE}_ACTION.
SPLIT = 0
KEEP  = 1
MERGE = 2

MIN_BUDGET_BYTES = 1_000
MAX_BUDGET_BYTES = 100_000_000


def normalize_budget(budget_bytes: float) -> float:
    log_min = math.log(MIN_BUDGET_BYTES)
    log_max = math.log(MAX_BUDGET_BYTES)
    clamped = max(MIN_BUDGET_BYTES, min(budget_bytes, MAX_BUDGET_BYTES))
    return (math.log(clamped) - log_min) / (log_max - log_min)


def build_budget_channel(used_bytes: float, budget_bytes: float) -> torch.Tensor:
    if budget_bytes > 0:
        used_norm = float(min(2.0, max(0.0, used_bytes / budget_bytes)))
    else:
        used_norm = 0.0
    return torch.tensor(
        [used_norm, normalize_budget(budget_bytes)], dtype=torch.float32
    )


class BlockPolicyPPO(nn.Module):
    """Per-step, per-block actor-critic policy for PPO.

    Pointwise (DeepSets-style): each block processed independently with
    shared weights.  Budget channel broadcast to every block.

    Args:
        block_features: dimensionality of per-block feature vector (default 4).
        trunk_hidden:   width of first trunk layer.
        head_hidden:    width of second trunk layer (shared by both heads).
    """

    def __init__(
        self,
        num_blocks: int = 64,
        num_actions: int = 3,
        block_features: int = 6,
        trunk_hidden: int = 128,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.num_blocks    = num_blocks
        self.num_actions   = num_actions
        self.block_features = block_features

        in_dim = block_features + 2  # +2 for broadcast budget channel
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, trunk_hidden),
            nn.ReLU(),
            nn.Linear(trunk_hidden, head_hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(head_hidden, num_actions)
        self.value_head  = nn.Linear(head_hidden, 1)

        # Small init keeps initial logits near-uniform
        with torch.no_grad():
            self.policy_head.weight.mul_(0.01)
            self.policy_head.bias.zero_()
            self.value_head.weight.mul_(0.01)
            self.value_head.bias.zero_()

    # ------------------------------------------------------------------

    def forward(
        self,
        block_feats: torch.Tensor,  # (N, block_features)
        budget_chan: torch.Tensor,  # (2,) or (N, 2)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-block logits (N, 3) and values (N, 1)."""
        N = block_feats.shape[0]
        if budget_chan.dim() == 1:
            bc = budget_chan.unsqueeze(0).expand(N, -1)  # (N, 2)
        else:
            bc = budget_chan                              # already (N, 2)
        x = torch.cat([block_feats, bc], dim=-1)         # (N, in_dim)
        h = self.trunk(x)                                # (N, head_hidden)
        return self.policy_head(h), self.value_head(h)

    # ------------------------------------------------------------------

    def select_action(
        self,
        block_feats: torch.Tensor,
        budget_chan: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor, float]:
        """Sample per-block actions.

        Returns:
            actions_np  : int64 ndarray (N,) — padded blocks forced to KEEP.
            log_prob_sum: scalar tensor — sum of log_probs over valid blocks.
            value_mean  : float — mean V(s) over valid blocks.
        """
        logits, values = self.forward(block_feats, budget_chan)
        dist    = Categorical(logits=logits)
        actions = dist.sample()                       # (N,)
        lp      = dist.log_prob(actions)              # (N,)

        if valid_mask is not None:
            keep   = torch.full_like(actions, KEEP)
            actions = torch.where(valid_mask, actions, keep)
            lp      = lp * valid_mask.float()
            value_mean = (
                values.squeeze(-1)[valid_mask].mean().item()
                if valid_mask.any() else 0.0
            )
        else:
            value_mean = values.mean().item()

        return (
            actions.detach().cpu().numpy().astype(np.int64),
            lp.sum(),
            value_mean,
        )

    # ------------------------------------------------------------------

    def evaluate(
        self,
        block_feats: torch.Tensor,  # (T, N, block_features)
        budget_chan: torch.Tensor,  # (T, 2)
        actions: torch.Tensor,      # (T, N) int64
        valid_mask: torch.Tensor | None = None,  # (T, N) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate a stored rollout (used during PPO update epochs).

        Returns:
            log_probs   : (T,) — sum of per-block log_probs over valid blocks.
            entropy     : (T,) — mean entropy over valid blocks.
            values_mean : (T,) — mean V(s) over valid blocks.
        """
        T, N, _ = block_feats.shape
        # Flatten to (T*N, ...)
        bf_flat = block_feats.reshape(T * N, -1)
        bc_flat = budget_chan.unsqueeze(1).expand(T, N, -1).reshape(T * N, -1)

        logits, values = self.forward(bf_flat, bc_flat)
        logits = logits.view(T, N, -1)        # (T, N, 3)
        values = values.view(T, N)            # (T, N)

        dist = Categorical(logits=logits)
        lp   = dist.log_prob(actions)         # (T, N)
        ent  = dist.entropy()                 # (T, N)

        if valid_mask is not None:
            mf       = valid_mask.float()
            n_valid  = mf.sum(dim=1).clamp(min=1.0)
            log_probs   = (lp  * mf).sum(dim=1)
            entropy     = (ent * mf).sum(dim=1) / n_valid
            values_mean = (values * mf).sum(dim=1) / n_valid
        else:
            log_probs   = lp.sum(dim=1)
            entropy     = ent.mean(dim=1)
            values_mean = values.mean(dim=1)

        return log_probs, entropy, values_mean

    # ------------------------------------------------------------------

    def greedy_action(
        self,
        block_feats: torch.Tensor,
        budget_chan: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Argmax action; padded blocks forced to KEEP."""
        with torch.no_grad():
            logits, _ = self.forward(block_feats, budget_chan)
            actions = logits.argmax(dim=-1)
        if valid_mask is not None:
            keep    = torch.full_like(actions, KEEP)
            actions = torch.where(valid_mask, actions, keep)
        return actions.cpu().numpy().astype(np.int64)
