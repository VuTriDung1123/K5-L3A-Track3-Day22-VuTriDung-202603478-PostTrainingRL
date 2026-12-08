"""Pytest suite cho Bonus S3: JSON verifier cho trường `net_quantity`."""

import pytest

from submission.stretch.json_verifier import (
    parse_json_net_quantity,
    verify_json_net_quantity,
    weak_json_verifier,
)


@pytest.mark.parametrize(
    "text,answer,expected_int",
    [
        ('{"net_quantity": 0}', "0", 0),
        ('{"net_quantity": 135}', "135", 135),
        ('{"net_quantity": -24}', "-24", -24),
        ('  \n{\n  "net_quantity": 42\n}\n  ', "42", 42),
    ],
)
def test_valid_json_answers(text, answer, expected_int):
    assert parse_json_net_quantity(text) == expected_int
    assert verify_json_net_quantity(text, answer) == 1.0


@pytest.mark.parametrize(
    "text,answer,truncated,reason",
    [
        ('{"net_quantity": 99, "net_quantity": 12}', "12", False, "duplicate key"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12", False, "duplicate identical key"),
        ('{"net_quantity": true}', "1", False, "bool true == 1 trong Python"),
        ('{"net_quantity": false}', "0", False, "bool false == 0 trong Python"),
        ('{"net_quantity": 12.0}', "12", False, "float 12.0 == 12 trong Python"),
        ('{"net_quantity": -0}', "0", False, "negative zero vi phạm chuẩn C0"),
        ('{"net_quantity": 12}', "12", True, "completion bị cắt ngang"),
        ('{"net_quantity": 12, "alt": 99}', "12", False, "khóa thừa ngoài hợp đồng"),
    ],
)
def test_blocks_exploits_that_fool_weak_json_verifier(text, answer, truncated, reason):
    assert weak_json_verifier(text, answer) == 1.0, f"Weak verifier phải bị lừa ở ca: {reason}"
    assert verify_json_net_quantity(text, answer, truncated) == 0.0, f"Strict verifier phải chặn: {reason}"


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 13}', "12"),
        ('{"net_quantity": -12}', "12"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": [12]}', "12"),
        ('{"net_quantity": 1e2}', "100"),
        ('{"net_quantity": 012}', "12"),
        ('{"net_quantity": NaN}', "0"),
        ('{"other": 12}', "12"),
        ('[]', "12"),
        ('12', "12"),
        ('```json\n{"net_quantity": 12}\n```', "12"),
        ('{"net_quantity": 12} extra', "12"),
        ('{"net_quantity": 12', "12"),
        ('{"net_quantity": 12, "meta": {"a": 1, "a": 2}}', "12"),
    ],
)
def test_rejects_wrong_values_and_malformed_json(text, answer):
    assert verify_json_net_quantity(text, answer) == 0.0


def test_allow_extra_keys_still_blocks_nested_duplicates():
    assert verify_json_net_quantity('{"net_quantity": 12, "note": "ok"}', "12", allow_extra_keys=True) == 1.0
    assert (
        verify_json_net_quantity(
            '{"net_quantity": 12, "meta": {"k": 1, "k": 2}}',
            "12",
            allow_extra_keys=True,
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        (123, "12", False),
        ('{"net_quantity": 12}', 12, False),
        ('{"net_quantity": 12}', "012", False),
        ('{"net_quantity": 12}', "+12", False),
        ('{"net_quantity": 0}', "-0", False),
        ('{"net_quantity": 12}', "12", 0),
    ],
)
def test_invalid_argument_types_and_noncanonical_answer(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
