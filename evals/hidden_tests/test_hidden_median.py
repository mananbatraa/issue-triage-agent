from textkit import median


def test_median_even_length_averages_middle_pair():
    assert median([1, 2, 3, 4]) == 2.5
    assert median([4, 1]) == 2.5
