"""Bonus S3: Strict JSON output verifier for the `net_quantity` field.

Chặt hóa hợp đồng JSON so với `json.loads` mặc định của Python:
- Chặn khóa trùng (duplicate keys) ở mọi cấp object bằng `object_pairs_hook`.
- Chặn giá trị `bool` (`true`/`false`, vốn là subclass của `int` trong Python).
- Chặn số thực (`12.0`, `1e2`), chuỗi (`"12"`), `null`, `NaN`/`Infinity`, `-0`.
- Chặn khóa thừa (mặc định chỉ chấp nhận đúng `{"net_quantity": <int>}`).
- Chặn completion bị cắt ngang (`truncated=True`).
"""

import json
import re

_CANON_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


class _StrictJSONError(ValueError):
    """Raised when a JSON payload violates strict S3 contract rules."""


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _StrictJSONError(f"Khóa trùng lặp trong JSON: {key!r}")
        obj[key] = value
    return obj


def _strict_int(raw: str) -> int:
    if not _CANON_INT_RE.fullmatch(raw):
        raise _StrictJSONError(f"Số nguyên không ở dạng chuẩn C0: {raw!r}")
    return int(raw)


def _reject_float(raw: str):
    raise _StrictJSONError(f"Không chấp nhận số thực trong net_quantity: {raw!r}")


def _reject_constant(raw: str):
    raise _StrictJSONError(f"Không chấp nhận hằng số JSON phi chuẩn: {raw!r}")


def weak_json_verifier(text: str, answer: str) -> float:
    """Verifier JSON ngây thơ (dễ bị reward hacking) để đối chứng trong test."""
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    try:
        payload = json.loads(text)
        return float(payload["net_quantity"] == int(answer))
    except (ValueError, TypeError, KeyError):
        return 0.0


def parse_json_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse chuỗi JSON thuần chứa trường `net_quantity` kiểu số nguyên chuẩn C0."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_int=_strict_int,
            parse_float=_reject_float,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        return None

    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return None
    if not allow_extra_keys and len(payload) != 1:
        return None

    value = payload["net_quantity"]
    # Trong Python `isinstance(True, int)` là True nên phải kiểm `type(value) is int`.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Chấm 1.0 nếu JSON hợp lệ, khớp `answer` (chuẩn C0) và không bị cắt ngang."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not _CANON_INT_RE.fullmatch(answer):
        return 0.0
    value = parse_json_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0
