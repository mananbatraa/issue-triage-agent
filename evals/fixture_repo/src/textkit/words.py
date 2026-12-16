import re

_WORD = re.compile(r"[A-Za-z0-9']+")


def word_count(text: str) -> int:
    """Number of words in text. Hyphenated compounds such as "well-known" count as one word."""
    return len(_WORD.findall(text))
