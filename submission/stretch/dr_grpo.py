"""Bonus S4: Dr. GRPO (Done Right GRPO) objective variant.

Removes two biases in standard GRPO (Liu et al., 2025):
1. Difficulty bias: removes division by group std (uses A_i = r_i - mean_g).
2. Response-length bias: replaces per-sequence length normalization 1/|y_i|
   with a fixed constant 1/max_len across the batch.
"""

import math


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Unnormalized group-centered advantages: A_i = r_i - mean(group)."""
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not isinstance(G, int) or isinstance(G, bool) or G < 1 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards)")
    if not rewards:
        return []
    advs: list[float] = []
    for i in range(0, len(rewards), G):
        grp = [float(r) for r in rewards[i : i + G]]
        mean_g = sum(grp) / G
        advs.extend([r - mean_g for r in grp])
    return advs


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Fixed-constant length normalization: sum(kept_losses) / (B * max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0

    total = 0.0
    for t_row, m_row in zip(per_token, mask):
        if len(t_row) != len(m_row):
            raise ValueError("Mismatched row lengths")
        for t, m in zip(t_row, m_row):
            if not _is_finite_number(t) or m not in (0, 1) or isinstance(m, bool):
                raise ValueError("Invalid token loss or mask")
            if m == 1:
                total += float(t)
    return float(total / (len(per_token) * max_len))
