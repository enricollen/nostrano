"""Lexical overlap between a query and a passage."""

from __future__ import annotations

import re

# Short list of Italian function words: enough to keep overlap about content words.
STOPWORDS = frozenset("""
a ad al allo ai agli all alla alle che chi come con cosa cui da dal dallo dai dagli dall dalla dalle
del dello dei degli dell della delle di e ed è era erano fu furono gli ha hanno i il in la le lo
ma mi ne nel nello nei negli nell nella nelle non o per più qual quale quali quando quanti quante
quanto se si sono su sul sullo sui sugli sull sulla sulle tra fra un una uno dove perché anche
questo questa questi queste quello quella quelli quelle essere stato stata stati suo sua suoi sue
loro c l d s ci vi
""".split())

_WORD = re.compile(r"\w+", re.UNICODE)


def content_words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS and not w.isdigit()]


def query_overlap(query: str, passage: str) -> float:
    """Share of the query's content words that also appear in the passage (0..1)."""
    words = content_words(query)
    if not words:
        return 0.0
    passage_words = set(content_words(passage))
    return sum(w in passage_words for w in words) / len(words)


def answer_is_copied(answer: str, passage: str, threshold: float = 0.8) -> bool:
    """True when the answer's content words are (almost) all in the passage.

    For a reasoning question this means the answer can be read off the text,
    i.e. the question is a disguised lookup.
    """
    return query_overlap(answer, passage) >= threshold


def copied_phrase_share(query: str, passage: str, n: int = 3) -> float:
    """Share of the query's word n-grams (function words included) found verbatim in the passage.

    High values mean the query copies a sentence of the passage.
    Keyword queries share words with the passage but rarely whole n-grams.
    """
    q = _WORD.findall(query.lower())
    if len(q) < n:
        return 0.0
    p = _WORD.findall(passage.lower())
    passage_grams = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    grams = [tuple(q[i:i + n]) for i in range(len(q) - n + 1)]
    return sum(g in passage_grams for g in grams) / len(grams)
