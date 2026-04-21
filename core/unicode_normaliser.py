"""
core/unicode_normaliser.py
Normalises Nepali text input:
- Preeti font legacy encoding → Unicode Devanagari
- NFC normalisation
- Strips zero-width characters
"""
import unicodedata
import re

# Common Preeti → Unicode mappings (most frequent characters)
_PREETI_MAP = {
    "s": "स", "S": "श", "d": "द", "D": "ध", "f": "फ",
    "g": "ग", "G": "घ", "h": "ह", "H": "ह", "j": "ज",
    "J": "झ", "k": "क", "K": "ख", "l": "ल", "m": "म",
    "M": "म्", "n": "न", "N": "ण", "p": "प", "P": "फ",
    "r": "र", "R": "र्", "t": "त", "T": "थ", "v": "व",
    "b": "ब", "B": "भ", "c": "च", "C": "छ", "z": "ज्ञ",
    "x": "क्ष", "y": "य", "w": "ो",
    "a": "ा", "A": "आ", "e": "े", "E": "ै", "i": "ि",
    "I": "ी", "o": "ो", "O": "ौ", "u": "ु", "U": "ू",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def is_preeti_encoded(text: str) -> bool:
    """Heuristic: Preeti text has mostly ASCII with no Devanagari."""
    deva = sum(1 for c in text if "\u0900" <= c <= "\u097F")
    ascii_alpha = sum(1 for c in text if c.isascii() and c.isalpha())
    return ascii_alpha > 5 and deva == 0


def normalise(text: str) -> str:
    """
    Normalise input text:
    1. Strip zero-width characters
    2. NFC normalisation
    3. Preeti → Unicode if detected
    """
    # Strip zero-width chars
    text = _ZERO_WIDTH_RE.sub("", text)
    # NFC normalisation
    text = unicodedata.normalize("NFC", text)
    # Preeti detection (best-effort)
    if is_preeti_encoded(text):
        text = "".join(_PREETI_MAP.get(c, c) for c in text)
    return text.strip()
