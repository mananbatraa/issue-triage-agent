import re
import unicodedata


def slugify(text: str) -> str:
    """Lowercase ASCII slug: "Hello, World!" -> "hello-world"."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    lowered = normalized.lower()
    return re.sub(r"[^a-z0-9]", "-", lowered).strip("-")
