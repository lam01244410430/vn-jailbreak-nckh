import unicodedata

_D_STROKE = str.maketrans("đĐ", "dD")


def no_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics and preserve punctuation and emoji."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return unicodedata.normalize("NFC", stripped.translate(_D_STROKE))
