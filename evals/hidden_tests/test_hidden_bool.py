from textkit import parse_bool


def test_parse_bool_is_case_insensitive_and_trims():
    assert parse_bool("Yes") is True
    assert parse_bool(" TRUE ") is True
    assert parse_bool("Off") is False
