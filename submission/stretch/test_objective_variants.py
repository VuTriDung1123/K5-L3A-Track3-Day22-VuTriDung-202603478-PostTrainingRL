"""Pytest suite kèm ví dụ tính tay cho Bonus S4: Dr. GRPO và Sequence-level IS."""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_level_is_loss,
)


def test_dr_grpo_advantages_hand_worked():
    # Nhóm [1, 0, 0, 1]: mean = 0.5 -> Dr. GRPO cho ±0.5 (không chia std = sqrt(1/3) ≈ 0.57735).
    adv_dr, z_dr = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv_dr == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert z_dr == 0.0

    # Minh họa loại bỏ difficulty bias trên nhóm chênh lệch nhỏ [0.1, 0, 0, 0]:
    # mean = 0.025, sample std = 0.05 -> GRPO phóng đại A_0 lên 0.075 / 0.0501 ≈ 1.497,
    # còn Dr. GRPO giữ đúng độ lớn thật A_0 = +0.075.
    small = [0.1, 0.0, 0.0, 0.0]
    adv_small_grpo, _ = group_advantages(small, G=4, scale="group", eps=1e-4)
    adv_small_dr, _ = dr_grpo_advantages(small, G=4)
    assert adv_small_grpo[0] == pytest.approx(0.075 / (0.05 + 1e-4))
    assert adv_small_dr == pytest.approx([0.075, -0.025, -0.025, -0.025])
    assert adv_small_grpo[0] > 19 * adv_small_dr[0]


def test_dr_grpo_vs_grpo_vs_dapo_aggregation_hand_worked():
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    # Tổng loss hợp lệ = -1 + 1 + 1 + 1 = 2.0
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)   # (-1/1 + 3/3) / 2
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)   # 2 / 4
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)  # 2 / (2 * 4)
    assert dr_grpo_aggregate_loss([], [], max_len=4) == 0.0


def test_sequence_level_is_loss_hand_worked():
    # Ca 1: log_ratio = [ln(2.25), ln(1.0)] -> seq_ratio = sqrt(2.25) = 1.5
    lr = [[math.log(2.25), 0.0, math.log(10.0)]]
    mask = [[1, 1, 0]]  # token thứ 3 bị mask
    # Với clip đối xứng [0.8, 1.2], adv=+1 -> clipped về 1.2 -> loss = -1.2
    assert sequence_level_is_loss(lr, mask, [1.0], eps_low=0.2) == pytest.approx(-1.2)
    # Với Clip-Higher [0.8, 0.6+1=1.6], adv=+1 -> không bị clip -> loss = -1.5
    assert sequence_level_is_loss(lr, mask, [1.0], eps_low=0.2, eps_high=0.6) == pytest.approx(-1.5)

    # Ca 2: so sánh với token-level trên [2.0, 0.5], adv=+1, eps=0.2
    ratios = [2.0, 0.5]
    token_losses = [clipped_token_loss(r, 1.0, 0.2) for r in ratios]
    assert sum(token_losses) / 2 == pytest.approx(-0.85)  # -(1.2 + 0.5) / 2
    seq_loss = sequence_level_is_loss([[math.log(r) for r in ratios]], [[1, 1]], [1.0], eps_low=0.2)
    assert seq_loss == pytest.approx(-1.0)  # sqrt(2.0 * 0.5) = 1.0

    # Ca 3: advantage âm và completion toàn mask 0
    # seq_ratio = sqrt(0.25 * 1.0) = 0.5, adv = -1 -> clip vào [0.8, 1.2] -> -min(-0.5, -0.8) = +0.8
    assert sequence_level_is_loss(
        [[math.log(0.25), 0.0], [math.log(2.0)]],
        [[1, 1], [0]],
        [-1.0, 1.0],
        eps_low=0.2,
    ) == pytest.approx(0.4)  # (0.8 + 0.0) / 2


def test_variants_reject_invalid_inputs():
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=True)
    with pytest.raises(ValueError):
        sequence_level_is_loss([[0.0]], [[1]], [1.0, 2.0])
    with pytest.raises(ValueError):
        sequence_level_is_loss([[float("nan")]], [[1]], [1.0])
