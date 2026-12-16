import pytest

from textkit import mean, median, parse_bool, slugify, truncate, word_count


def test_slugify_basic():
    assert slugify("Hello World") == "hello-world"


def test_mean():
    assert mean([1, 2, 3]) == 2


def test_median_odd():
    assert median([3, 1, 2]) == 2


def test_median_empty():
    with pytest.raises(ValueError):
        median([])


def test_truncate_short_text_unchanged():
    assert truncate("abc", 5) == "abc"


def test_parse_bool():
    assert parse_bool("true") is True
    assert parse_bool("0") is False


def test_word_count():
    assert word_count("it's a test") == 3


def test_word_count_hyphenated():
    assert word_count("a well-known fact") == 4
