"""Split passages into sentences and mark evidence in the review UI."""

from __future__ import annotations

import re

from nostrano.filters.lexical import content_words

_SENTENCE_END = re.compile(r"(?<=[.;:!?])\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(text) if s.strip()]


def best_sentence(sents: list[str], clue: str) -> int:
    """Index of the sentence sharing most content words with ``clue``."""
    clue_words = set(content_words(clue))
    return max(range(len(sents)), key=lambda i: len(clue_words & set(content_words(sents[i]))))


def passage_view(passage: dict, clues: list[str]) -> dict:
    sents = sentences(passage["text"])
    return {"id": passage["passage_id"], "title": passage["title"], "url": passage["url"],
            "source": passage["source"], "sentences": sents,
            "highlights": [best_sentence(sents, c) for c in clues]}
