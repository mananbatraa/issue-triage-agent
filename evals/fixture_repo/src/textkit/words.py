import re

_WORD = re.compile(r"[A-Za-z0-9']+")


def word_count(text: str) -> int:
    """Number of words in text."""
    return len(_WORD.findall(text))
