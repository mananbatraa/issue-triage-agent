from textkit import word_count


def test_hyphenated_compounds_are_one_word():
    assert word_count("a well-known fact") == 3
    assert word_count("state-of-the-art tools") == 2


def test_lone_dashes_are_not_words():
    assert word_count("yes - no") == 2
    assert word_count("it's a test") == 3
