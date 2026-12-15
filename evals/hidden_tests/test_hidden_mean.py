import pytest
from textkit import mean


def test_mean_empty_raises_value_error():
    with pytest.raises(ValueError):
        mean([])
