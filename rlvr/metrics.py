"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[float]] = {}
    for task_id in sorted(keys):
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        val_a, val_b, fam = a[task_id], b[task_id], families[task_id]
        if not (_is_finite_number(val_a) and _is_finite_number(val_b)):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ phải là str khác rỗng.")
        by_family.setdefault(fam, []).append(float(val_a) - float(val_b))

    grouped = [by_family[fam] for fam in sorted(by_family)]
    all_deltas = [delta for group in grouped for delta in group]
    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in grouped:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _compute_metrics_block(block_rows: list[dict], k_values: list[int]) -> dict:
    by_id_sampled: dict[str, list[int]] = {}
    greedy_correct: list[int] = []
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0

    for row in block_rows:
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id_sampled.setdefault(row["id"], []).append(row["correct"])
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]

    result: dict[str, float] = {}
    num_ids = len(by_id_sampled)
    for k in k_values:
        pass_sum = sum(pass_at_k(len(vals), sum(vals), k) for vals in by_id_sampled.values())
        result[f"pass_at_{k}"] = float(pass_sum / num_ids)

    total_rows = len(block_rows)
    result["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    result["format_rate"] = float(formatted_sum / total_rows)
    result["truncation_rate"] = float(truncated_sum / total_rows)
    result["mean_length"] = float(length_sum / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list phải là tuple hoặc list.")
    k_values: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_strict_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list phải chứa các int dương duy nhất.")
        seen_k.add(k)
        k_values.append(k)

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}
    pair_counts: dict[tuple[str, str], list[int]] = {}  # [sampled_count, greedy_count]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (ckpt, task_id)
        if pair in pair_family and pair_family[pair] != family:
            raise ValueError(f"Cặp {pair} thuộc nhiều họ khác nhau.")
        pair_family[pair] = family

        idxs = pair_sample_idxs.setdefault(pair, set())
        if sample_idx in idxs:
            raise ValueError(f"Trùng sample_idx {sample_idx} trong cặp {pair}.")
        idxs.add(sample_idx)

        counts = pair_counts.setdefault(pair, [0, 0])
        if greedy:
            counts[1] += 1
        else:
            counts[0] += 1

        by_ckpt.setdefault(ckpt, []).append(row)

    max_k = max(k_values) if k_values else 0
    for pair, (sampled_count, greedy_count) in pair_counts.items():
        if sampled_count < 1 or greedy_count != 1:
            raise ValueError(f"Cặp {pair} cần ít nhất 1 mẫu thường và đúng 1 mẫu greedy.")
        if max_k > sampled_count:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({sampled_count}) của cặp {pair}.")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        block = _compute_metrics_block(ckpt_rows, k_values)
        by_fam_rows: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam_rows.setdefault(row["family"], []).append(row)
        block["by_family"] = {
            fam: _compute_metrics_block(by_fam_rows[fam], k_values)
            for fam in sorted(by_fam_rows)
        }
        summary[ckpt] = block
    return summary
