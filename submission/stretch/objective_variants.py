"""Bonus S4: Biến thể policy objective — Dr. GRPO và Sequence-level Importance Sampling.

1. Dr. GRPO (Liu et al., 2025 — "Understanding R1-Zero-Like Training"):
   - Bỏ chia `std` theo nhóm trong advantage (`A_i = r_i - mean(r_group)`) để loại bỏ
     thiên lệch độ khó (difficulty bias: nhóm quá dễ/khó có std nhỏ bị phóng đại gradient).
   - Chuẩn hóa loss bằng hằng số `B * max_len` thay vì độ dài từng completion `|o_i|` (GRPO)
     hay tổng token hợp lệ `sum |o_i|` (DAPO) để loại bỏ thiên lệch độ dài (length bias).

2. Sequence-level Importance Sampling (length-normalized geometric mean, kiểu GSPO):
   - Tính tỉ lệ tầm quan trọng cấp chuỗi `s_i = exp(mean_{t: m_t=1} (log_pi - log_pi_old))`,
     sau đó áp PPO/Clip-Higher clip trên `s_i` thay vì từng token riêng lẻ.
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage kiểu Dr. GRPO: chỉ trừ trung bình nhóm (`scale="none"`).

    Ví dụ tính tay:
    - Nhóm cân bằng `[1, 0, 0, 1]`, G=4: mean = 0.5 -> A = [+0.5, -0.5, -0.5, +0.5].
    - Nhóm lệch nhỏ `[0.1, 0, 0, 0]`, G=4: mean = 0.025 -> A = [+0.075, -0.025, -0.025, -0.025]
      (không bị phóng đại lên +1.497 như GRPO gốc khi chia cho sample std = 0.05).
    """
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Gộp loss Dr. GRPO: tổng loss các token `mask=1` chia cho `len(per_token) * max_len`.

    Ví dụ tính tay:
    - `per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]`, `mask = [[1], [1, 1, 1, 0]]`, `max_len = 4`
    - Tổng loss giữ lại = -1 + 1 + 1 + 1 = 2.0
    - Mẫu số cố định = 2 * 4 = 8 -> Dr. GRPO = 2.0 / 8 = 0.25
      (so với GRPO = 0.0 và DAPO = 2.0 / 4 = 0.5).
    """
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    total_loss = 0.0
    for row_t, row_m in zip(per_token, mask):
        if not isinstance(row_t, list) or not isinstance(row_m, list) or len(row_t) != len(row_m):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for token_val, mask_val in zip(row_t, row_m):
            if not _is_finite_number(token_val):
                raise ValueError("Token loss phải là số hữu hạn.")
            if not _is_strict_int(mask_val) or mask_val not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if mask_val == 1:
                total_loss += float(token_val)

    if not per_token:
        return 0.0
    return float(total_loss / (len(per_token) * max_len))


def sequence_level_is_loss(
    log_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Tính surrogate loss với sequence-level importance sampling chuẩn hóa độ dài.

    Mỗi completion i có `kept = [lr for lr, m in zip(log_ratios[i], mask[i]) if m == 1]`.
    Nếu `kept` rỗng, completion đóng góp loss 0.0. Ngược lại:
      seq_ratio_i = exp(sum(kept) / len(kept))
      loss_i = clipped_token_loss(seq_ratio_i, advantages[i], eps_low, eps_high)
    Trả trung bình đều `loss_i` trên toàn batch (batch rỗng trả 0.0).

    Ví dụ tính tay:
    - `log_ratios = [[ln(2.0), ln(0.5)]]`, `mask = [[1, 1]]`, `advantages = [1.0]`, `eps = 0.2`:
      mean(log_ratio) = 0.5 * ln(1.0) = 0.0 -> `seq_ratio = 1.0` -> loss = `-1.0`
      (trong khi token-level clip token 2.0 về 1.2 và giữ 0.5 -> TB loss = `-(1.2 + 0.5)/2 = -0.85`).
    """
    if not (isinstance(log_ratios, list) and isinstance(mask, list) and isinstance(advantages, list)):
        raise ValueError("log_ratios, mask và advantages phải là list.")
    if not (len(log_ratios) == len(mask) == len(advantages)):
        raise ValueError("log_ratios, mask và advantages phải có cùng độ dài.")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is not None and (not _is_finite_number(eps_high) or eps_high < 0.0):
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    losses: list[float] = []
    for row_lr, row_m, adv in zip(log_ratios, mask, advantages):
        if not isinstance(row_lr, list) or not isinstance(row_m, list) or len(row_lr) != len(row_m):
            raise ValueError("Mỗi hàng của log_ratios và mask phải là list cùng độ dài.")
        if not _is_finite_number(adv):
            raise ValueError("Mỗi advantage phải là số hữu hạn.")
        kept: list[float] = []
        for lr, m in zip(row_lr, row_m):
            if not _is_finite_number(lr):
                raise ValueError("Mỗi log_ratio phải là số hữu hạn.")
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(float(lr))
        if not kept:
            losses.append(0.0)
        else:
            seq_ratio = math.exp(sum(kept) / len(kept))
            losses.append(clipped_token_loss(seq_ratio, float(adv), eps_low, eps_high))

    if not losses:
        return 0.0
    return float(sum(losses) / len(losses))
