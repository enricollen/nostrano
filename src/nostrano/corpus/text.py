"""Text normalization and quality checks shared by all sources."""

from __future__ import annotations

import re
import unicodedata
from functools import cache

import ftfy
from lingua import Language, LanguageDetectorBuilder

# Normattiva writes accents the typewriter way: "capacita'", "e'", "perche'".
_LEGACY_ACCENT = re.compile(r"\b(\w*?)([aeiouAEIOU])['’](?=[\s,.;:)\]»\"]|$)")
_KEEP_APOSTROPHE = {"po", "de", "mo", "pie"}  # "un po'", "de' Medici": real apostrophes
_ACUTE_E_WORDS = {"ne", "se", "fe"}
_GRAVE = {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù", "A": "À", "E": "È", "I": "Ì", "O": "Ò", "U": "Ù"}
_ACUTE = {"e": "é", "E": "É"}

_MOJIBAKE = re.compile(r"Ã[\x80-\xbf¡-ÿ]|â€|�")


def _fix_accent(match: re.Match) -> str:
    stem, vowel = match.group(1), match.group(2)
    word = (stem + vowel).lower()
    if word in _KEEP_APOSTROPHE:
        return match.group(0)
    if vowel in "eE" and (word.endswith("che") or word in _ACUTE_E_WORDS):
        return stem + _ACUTE[vowel]
    return stem + _GRAVE[vowel]


def fix_legacy_accents(text: str) -> str:
    return _LEGACY_ACCENT.sub(_fix_accent, text)


def normalize(text: str) -> str:
    """Repair broken encodings, normalize Unicode (NFC) and whitespace."""
    text = ftfy.fix_text(text, normalization="NFC")
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t ]+", " ", text)
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def is_corrupted(text: str, max_symbol_ratio: float = 0.25) -> bool:
    """Leftover mojibake, or too many non-letter characters (tables, codes)."""
    if _MOJIBAKE.search(text):
        return True
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return True
    symbols = sum(not (c.isalpha() or c in ".,;:'’\"()«»-") for c in chars)
    return symbols / len(chars) > max_symbol_ratio


_DOT_LEADER = re.compile(r"(\.{4,}|(?:\. ){4,}|_{4,}|…{2,})")  # dense or spaced dots


def _is_table_row(line: str) -> bool:
    if _DOT_LEADER.search(line):
        return True
    chars = [c for c in line if not c.isspace()]
    digits = sum(c.isdigit() for c in chars)
    return len(line.split()) <= 4 and not line.startswith("Art") and digits >= 0.3 * len(chars)


def looks_like_table(text: str, min_rows: int = 3, max_share: float = 0.2) -> bool:
    """Tables flattened to text: dot leaders, or several short lines made mostly of numbers."""
    lines = text.split("\n")
    rows = sum(_is_table_row(line) for line in lines)
    return rows >= min_rows and rows / len(lines) > max_share


@cache
def _detector():
    languages = [Language.ITALIAN, Language.ENGLISH, Language.FRENCH, Language.GERMAN,
                 Language.SPANISH, Language.LATIN]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def is_italian(text: str) -> bool:
    return _detector().detect_language_of(text) == Language.ITALIAN


@cache
def _query_detector():
    # No Latin: on short texts it fires on Italian learned words and proper names.
    languages = [Language.ITALIAN, Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SPANISH]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def query_is_italian(text: str, min_italian: float = 0.05) -> bool:
    """Lenient check for short queries, full of foreign proper names: reject only when
    Italian is very unlikely. On the pilot the strict check rejected 93 queries, almost
    all Italian; this one rejects 4, while whole foreign sentences score < 0.02."""
    return _query_detector().compute_language_confidence(text, Language.ITALIAN) >= min_italian
