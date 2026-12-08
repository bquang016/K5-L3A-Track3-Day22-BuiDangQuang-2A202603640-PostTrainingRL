"""Tests for Bonus S3 JSON verifier."""

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


def test_valid_json_net_quantity():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('{"net_quantity": -24}', "-24") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0
    assert parse_json_net_quantity('  {"net_quantity": 42}\n') == 42


def test_rejects_duplicate_keys():
    raw = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_json_net_quantity(raw) is None
    assert verify_json_net_quantity(raw, "12") == 0.0


def test_rejects_booleans():
    assert parse_json_net_quantity('{"net_quantity": true}') is None
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0


def test_rejects_wrong_values_and_types():
    assert verify_json_net_quantity('{"net_quantity": 13}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "12"}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12.0}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12, "extra": 1}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json_net_quantity("not json 12", "12") == 0.0
