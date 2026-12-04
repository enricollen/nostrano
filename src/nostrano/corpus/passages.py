"""Split documents into passages of 120-350 words along paragraph boundaries."""

from __future__ import annotations

MIN_WORDS = 120
MAX_WORDS = 350


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long(paragraph: str, max_words: int) -> list[str]:
    """Split a paragraph longer than ``max_words`` at sentence ends."""
    sentences = paragraph.replace("? ", "?\n").replace("! ", "!\n").replace(". ", ".\n").split("\n")
    pieces, current = [], []
    for sentence in sentences:
        if current and _word_count(" ".join(current + [sentence])) > max_words:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_passages(text: str, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS) -> list[str]:
    """Greedily pack paragraphs into passages; leftovers shorter than ``min_words`` are dropped."""
    paragraphs = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        paragraphs.extend(_split_long(block, max_words) if _word_count(block) > max_words else [block])

    passages, current = [], []
    for paragraph in paragraphs:
        if current and _word_count("\n".join(current + [paragraph])) > max_words:
            if _word_count("\n".join(current)) >= min_words:
                passages.append("\n".join(current))
            current = []
        current.append(paragraph)
    if current and _word_count("\n".join(current)) >= min_words:
        passages.append("\n".join(current))
    return passages
