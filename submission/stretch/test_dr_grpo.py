"""Hand-worked comparison tests for Bonus S4 (Dr. GRPO vs GRPO vs DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_aggregate_loss, dr_grpo_advantages


def test_dr_grpo_advantages_remove_std_scaling():
    # Group 1: [1, 0, 0, 1] -> mean = 0.5, sample std = sqrt(1/3) ~= 0.5774
    # Group 2: [1, 1, 1, 0] -> mean = 0.75, sample std = 0.5
    # Standard GRPO scales group 2's wrong sample by 1/0.5 = 2x, stronger than group 1.
    # Dr. GRPO keeps raw centered deltas: [+0.5, -0.5, -0.5, +0.5] and [+0.25, +0.25, +0.25, -0.75].
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    dr_adv = dr_grpo_advantages(rewards, G=4)
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.25, 0.25, 0.25, -0.75])

    grpo_adv, _ = group_advantages(rewards, G=4, scale="group", eps=0.0)
    # In standard GRPO, |adv| of wrong sample in [1,1,1,0] is 0.75/0.5 = 1.5
    # vs |adv| in [1,0,0,1] is 0.5/sqrt(1/3) ~= 0.866
    assert abs(grpo_adv[7]) == pytest.approx(1.5)
    assert abs(grpo_adv[1]) == pytest.approx(0.5 / (1 / 3) ** 0.5)


def test_dr_grpo_aggregate_loss_hand_worked():
    # Toy batch: completion 0 has 1 kept token (-1.0), completion 1 has 3 kept tokens (+1.0 each)
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]

    # GRPO: ((-1/1) + (3/3)) / 2 = 0.0
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    # DAPO: (-1 + 3) / 4 = 0.5
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    # Dr. GRPO with max_len=4: (-1 + 3) / (2 * 4) = 0.25
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
