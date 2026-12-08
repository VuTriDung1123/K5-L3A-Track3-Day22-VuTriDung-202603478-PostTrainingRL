"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    negatives: list[tuple[str, str, bool]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not label:
            negatives.append((text, answer, truncated))

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total = len(negatives)
    weak_fp = sum(1 for text, answer, _ in negatives if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(1 for text, answer, trunc in negatives if verify_final_line(text, answer, trunc) == 1.0)
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng raw eval phải là dict.")
        ckpt = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not isinstance(greedy, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy và truncated phải là bool.")

        if ckpt != "dapo" or greedy:
            continue

        if task_id in id_family and id_family[task_id] != family:
            raise ValueError(f"ID {task_id!r} thuộc nhiều họ khác nhau.")
        id_family[task_id] = family

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair!r}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id.setdefault(task_id, []).append(delta)

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = {}
    for task_id, deltas in deltas_by_id.items():
        id_mean = sum(deltas) / len(deltas)
        by_family.setdefault(id_family[task_id], []).append(id_mean)

    return {
        family: float(sum(by_family[family]) / len(by_family[family]))
        for family in sorted(by_family)
    }
