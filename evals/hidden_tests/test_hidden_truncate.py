from textkit import truncate


def test_truncate_respects_width_including_suffix():
    assert truncate("abcdefghij", 6) == "abc..."
    assert len(truncate("abcdefghij", 6)) == 6
