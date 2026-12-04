"""Quality filters, including faithfulness and retrievability checks.

Every check is computed for every record, so the report can give the failure
rate of each filter on its own. A record is kept only if it passes all of them.
"""

from __future__ import annotations

from dataclasses import dataclass

from nostrano.corpus.text import query_is_italian
from nostrano.filters.lexical import answer_is_copied, content_words, copied_phrase_share, query_overlap


@dataclass(frozen=True)
class Thresholds:
    min_words: int = 4
    max_words: int = 40
    copy_share: float = 0.7          # "Copia": share of copied word trigrams
    top_a: int = 20                  # "Ritrovabilità" (A)
    top_b: int = 100                 # "Ritrovabilità difficile" (B)
    b_max_overlap: float = 0.5       # "...e la sovrapposizione lessicale è bassa" (B)
    teacher_margin: float = 0.95     # positive within 5% of the best reranker score
    # Off since 17/11: on the review of discarded records, 14/14 queries rejected only
    # by this filter were correct or acceptable. Negatives >= 95% of the positive are
    # dropped anyway (false_negative), so the distillation targets stay consistent.
    # With it off, no filter needs the reranker: they run before it.
    teacher_coherence: bool = False
    false_negative: float = 0.95     # single reranker (pilot): candidates >= 95% of the positive are dropped
    cascade_depth: int = 15          # cascade (v0): the teacher scores the top 15 of the first reranker
    false_negative_margin: float = -0.5  # cascade: teacher logit - positive logit >= this -> dropped
    n_negatives: int = 10
    # Queries left with fewer negatives than this after the margin: their dropped candidates are
    # judged by Qwen (relabel_false_negatives.py, RLHN-style) and they never enter a test split
    # (likely ambiguous: several passages answer).
    few_negatives: int = 5
    relabel_answer: float = 0.5      # P("contains the answer") (keywords: P(relevance 3)) -> extra positive
    faithfulness: float = 0.5        # P("sì") of the faithfulness judge; to calibrate on human review
    top_c: int = 10                  # "Riscrittura" (C): the rewrite finds its passage in the top 10
    # ...and the original dependent question does not in the top 3 (10 until 22/11: with
    # Qwen3-Embedding-8B, clearly dependent turns with rare words were found anyway)
    top_c_dependent: int = 3


def rank_of(passage_id: str, top: list[str]) -> int | None:
    """1-based rank, None if absent."""
    return top.index(passage_id) + 1 if passage_id in top else None


def check_query(q: dict, passage: str, top: list[str], p_faithful: float | None,
                t: Thresholds) -> dict[str, bool]:
    """Pass/fail per filter for an A or B query (True = passes). No reranker needed."""
    words = len(q["query"].split())
    rank = rank_of(q["positive"], top)
    checks = {
        "lingua": query_is_italian(q["query"]),
        "lunghezza": t.min_words <= words <= t.max_words,
        "copia": copied_phrase_share(q["query"], passage) < t.copy_share,
        "fedelta": p_faithful is not None and p_faithful >= t.faithfulness,
    }
    if q["dataset"] == "A":
        checks["ritrovabilita"] = rank is not None and rank <= t.top_a
    else:
        checks["ritrovabilita_difficile"] = (rank is not None and rank <= t.top_b
                                             and query_overlap(q["query"], passage) < t.b_max_overlap)
        checks["risposta_non_copiata"] = not answer_is_copied(q.get("answer") or "", passage)
    return checks


def select_negatives(rerank: dict, t: Thresholds) -> tuple[list[str], list[float]]:
    """Hardest candidates below the false-negative threshold, with their teacher scores."""
    limit = t.false_negative * rerank["positive_score"]
    kept = [(c, s) for c, s in zip(rerank["candidates"], rerank["scores"]) if s < limit]
    kept.sort(key=lambda cs: cs[1], reverse=True)
    kept = kept[: t.n_negatives]
    return [c for c, _ in kept], [s for _, s in kept]


def teacher_coherent(rerank: dict, t: Thresholds) -> bool:
    """"Coerenza del teacher" (off by default): the positive is within 5% of the best score."""
    return rerank["positive_score"] >= t.teacher_margin * max([rerank["positive_score"], *rerank["scores"]])


def cascade_candidates(rerank: dict, t: Thresholds) -> list[str]:
    """Candidates for the teacher: the top ``cascade_depth`` by the first reranker's score."""
    ranked = sorted(zip(rerank["candidates"], rerank["scores"]), key=lambda cs: cs[1], reverse=True)
    return [c for c, _ in ranked[: t.cascade_depth]]


def margin_false_negatives(teacher: dict, t: Thresholds) -> list[tuple[str, float]]:
    """Candidates dropped as probable false negatives by the logit margin, with their logits."""
    limit = teacher["positive_logit"] + t.false_negative_margin
    return [(c, s) for c, s in zip(teacher["candidates"], teacher["logits"]) if s >= limit]


def select_negatives_by_margin(teacher: dict, t: Thresholds,
                               not_false: frozenset[str] = frozenset()) -> tuple[list[str], list[float]]:
    """Cascade: drop probable false negatives (logit margin over the positive >= the threshold),
    keep the hardest ``n_negatives`` with their teacher logits. May return fewer than ``n_negatives``.
    ``not_false``: candidates above the margin that a judge found not to answer; they stay negatives."""
    limit = teacher["positive_logit"] + t.false_negative_margin
    kept = [(c, s) for c, s in zip(teacher["candidates"], teacher["logits"]) if s < limit or c in not_false]
    kept.sort(key=lambda cs: cs[1], reverse=True)
    kept = kept[: t.n_negatives]
    return [c for c, _ in kept], [s for _, s in kept]


def is_extra_positive(judgment: dict, keyword_query: bool, t: Thresholds) -> bool:
    """Relabeling of a dropped candidate: it answers the query. Keyword queries have no question,
    so "contains the answer" is meaningless: top relevance grade instead."""
    if keyword_query:
        return judgment["pertinenza"].get("3", 0.0) >= t.relabel_answer
    return judgment["contiene_risposta"] >= t.relabel_answer


def relabeled(teacher: dict, judged: dict, query_type: str | None,
              t: Thresholds) -> tuple[list[str], list[float], frozenset[str]]:
    """Split the margin-dropped candidates judged by Qwen into extra positives (with their teacher
    logits, best first) and candidates that go back among the negatives. Candidates without a
    judgment (should not happen) stay dropped."""
    keyword = query_type == "ricerca_per_parole_chiave"
    dropped = sorted(margin_false_negatives(teacher, t), key=lambda cs: cs[1], reverse=True)
    judgments = judged["judgments"]
    extra = [(c, s) for c, s in dropped if c in judgments and is_extra_positive(judgments[c], keyword, t)]
    not_false = frozenset(c for c, _ in dropped if c in judgments and not is_extra_positive(judgments[c], keyword, t))
    return [c for c, _ in extra], [s for _, s in extra], not_false


def check_conversation(turns: list[dict], top: dict[str, list[str]], t: Thresholds) -> dict[str, bool]:
    """"Riscrittura" filter: every rewrite finds its gold passage in the top ``top_c``, and the
    original question of each dependent turn (2 and 3) does not in the top ``top_c_dependent``."""
    rewrites_ok, dependent_ok = True, True
    for turn in turns:
        key = f"{turn['conv_id']}:{turn['turn']}"
        if (rank_of(turn["gold_passage"], top[f"{key}:rewrite"]) or 999) > t.top_c:
            rewrites_ok = False
        if turn["turn"] > 0 and (rank_of(turn["gold_passage"], top[f"{key}:user"]) or 999) <= t.top_c_dependent:
            dependent_ok = False
    return {
        "lingua": all(query_is_italian(turn["user"]) and query_is_italian(turn["rewrite"]) for turn in turns),
        "riscrittura_recupera": rewrites_ok,
        "domanda_dipendente": dependent_ok,
    }


def turn_signals(turn: dict, top: dict[str, list[str]]) -> dict:
    """Per-turn dependence signals saved in the C records (see ``TurnSignals``)."""
    key = f"{turn['conv_id']}:{turn['turn']}"
    in_question = set(content_words(turn["user"]))
    added = list(dict.fromkeys(w for w in content_words(turn["rewrite"]) if w not in in_question))
    return {"rango_domanda": rank_of(turn["gold_passage"], top[f"{key}:user"]),
            "rango_riscrittura": rank_of(turn["gold_passage"], top[f"{key}:rewrite"]),
            "parole_aggiunte": added}
