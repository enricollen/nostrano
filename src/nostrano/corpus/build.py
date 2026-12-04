"""Turn source documents into filtered passages.

Each source yields documents; each document yields candidate passages, which go
through the same checks (length, corruption, language, benchmark exclusion,
duplicates). At most three passages per document are kept. Every discard is
counted by reason, for the report.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from nostrano.corpus.dedup import NearDuplicateIndex
from nostrano.corpus.normattiva import Act, Article
from nostrano.corpus.passages import MAX_WORDS, MIN_WORDS, split_passages
from nostrano.corpus.text import is_corrupted, is_italian, looks_like_table, normalize
from nostrano.corpus.wiki import WikiDoc

MAX_PER_DOC = 3


@dataclass
class SourceDoc:
    """Source-independent view of a document."""

    doc_id: str
    title: str
    url: str
    source: str
    domain: str
    license: str
    passages: list[str]
    extra: dict


def _article_label(article: Article) -> str:
    label = f"Art. {article.number}" if article.number else "Articolo"
    return f"{label} ({article.heading})" if article.heading else label


def act_passages(act: Act) -> list[str]:
    """Articles as units: long ones split at paragraphs (commi), short consecutive ones merged."""
    passages, buffer = [], []

    def words(lines: list[str]) -> int:
        return len(" ".join(lines).split())

    for article in act.articles:
        block = f"{_article_label(article)}\n{article.text}"
        n = len(block.split())
        if n > MAX_WORDS:
            if words(buffer) >= MIN_WORDS:
                passages.append("\n".join(buffer))
            buffer = []
            label = _article_label(article)
            passages += [f"{label}\n{piece}" for piece in split_passages(article.text,
                                                                         max_words=MAX_WORDS - len(label.split()))]
            continue
        if buffer and words(buffer) + n > MAX_WORDS:
            if words(buffer) >= MIN_WORDS:
                passages.append("\n".join(buffer))
            buffer = []
        buffer.append(block)
        if words(buffer) >= MIN_WORDS:
            passages.append("\n".join(buffer))
            buffer = []
    return passages


def from_act(act: Act, cfg: dict) -> SourceDoc:
    return SourceDoc(act.doc_id, act.title, act.url, "normattiva", cfg["domain"], cfg["license"],
                     act_passages(act), {"urn": act.urn, "vigenza": act.vigenza, "act_type": act.act_type,
                                         "date": act.date, "number": act.number,
                                         "attribution": cfg["attribution"]})


def from_wiki(doc: WikiDoc, cfg: dict) -> SourceDoc:
    return SourceDoc(doc.doc_id, doc.title, doc.url, "wiki", cfg["domain"], cfg["license"],
                     split_passages("\n".join(doc.paragraphs)), {})


def check_passage(text: str) -> str | None:
    """Return the discard reason, or None if the passage is fine."""
    n = len(text.split())
    if n < MIN_WORDS or n > MAX_WORDS:
        return "lunghezza"
    if is_corrupted(text):
        return "caratteri_corrotti"
    if looks_like_table(text):
        return "tabella"
    if not is_italian(text):
        return "lingua"
    return None


def select_passages(
    docs: Iterable[SourceDoc],
    dedup: NearDuplicateIndex,
    stats: Counter,
    seed: int,
    is_excluded=lambda doc: False,
) -> Iterator[dict]:
    """Yield passage records, at most ``MAX_PER_DOC`` per document, updating ``stats``."""
    for doc in docs:
        stats["documenti"] += 1
        if is_excluded(doc):
            stats["documenti_esclusi_benchmark"] += 1
            continue
        valid = []
        for i, raw in enumerate(doc.passages):
            text = normalize(raw)
            stats["passaggi_candidati"] += 1
            reason = check_passage(text)
            if reason:
                stats[f"scarto_{reason}"] += 1
                continue
            valid.append((i, text))
        rng = random.Random(f"{seed}:{doc.doc_id}")
        rng.shuffle(valid)
        kept = 0
        for i, text in valid:
            if kept == MAX_PER_DOC:
                stats["scarto_oltre_3_per_documento"] += 1
                continue
            passage_id = f"{doc.doc_id}:p{i}"
            if not dedup.add(passage_id, text):
                stats["scarto_duplicato"] += 1
                continue
            kept += 1
            stats["passaggi_tenuti"] += 1
            yield {"passage_id": passage_id, "doc_id": doc.doc_id, "title": doc.title, "text": text,
                   "source": doc.source, "domain": doc.domain, "license": doc.license, "url": doc.url,
                   **({"meta": doc.extra} if doc.extra else {})}
