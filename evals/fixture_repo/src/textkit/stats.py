def mean(values: list[float]) -> float:
    """Arithmetic mean. Raises ValueError for an empty list."""
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    """Median of the values. Raises ValueError for an empty list."""
    if not values:
        raise ValueError("median of empty list")
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
