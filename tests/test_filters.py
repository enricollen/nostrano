from nostrano.filters.lexical import copied_phrase_share
from nostrano.filters.rules import (Thresholds, cascade_candidates, check_conversation, check_query, is_extra_positive,
                                margin_false_negatives, relabeled, select_negatives, select_negatives_by_margin)

T = Thresholds()
PASSAGE = "Il sangue arterioso è più chiaro di quello venoso perché trasporta più ossigeno legato all'emoglobina."


def test_copy_detects_sentence_but_not_keywords():
    assert copied_phrase_share("il sangue arterioso è più chiaro di quello venoso", PASSAGE) >= 0.7
    assert copied_phrase_share("colore sangue arterioso venoso differenza", PASSAGE) < 0.7


def test_negatives_drop_false_negatives_and_keep_hardest():
    rerank = {"positive_score": 0.9, "candidates": ["a", "b", "c", "d"], "scores": [0.88, 0.5, 0.7, 0.1]}
    negatives, scores = select_negatives(rerank, T)
    assert negatives == ["c", "b", "d"]  # "a" is >= 95% of the positive: probable false negative
    assert scores == [0.7, 0.5, 0.1]


def test_query_checks():
    q = {"dataset": "A", "query": "Perché il sangue delle arterie ha un colore diverso?", "positive": "p"}
    checks = check_query(q, PASSAGE, ["x", "p"], p_faithful=0.9, t=T)
    assert all(checks.values()), checks
    assert not check_query(q, PASSAGE, ["x"] * 30, 0.9, T)["ritrovabilita"]
    assert not check_query(q, PASSAGE, ["p"], 0.1, T)["fedelta"]


def test_cascade_sends_the_first_reranker_top_to_the_teacher():
    rerank = {"positive_score": 0.9, "candidates": [f"c{i}" for i in range(20)], "scores": [i / 100 for i in range(20)]}
    assert cascade_candidates(rerank, T) == [f"c{i}" for i in range(19, 4, -1)]  # best 15 by score


def test_negatives_by_logit_margin():
    # positive -1.0, threshold -0.5: "a" (-0.2), "d" (+0.6) and "e" (exactly -0.5) are probable false negatives
    teacher = {"positive_logit": -1.0, "candidates": ["a", "b", "c", "d", "e"],
               "logits": [-1.2, -1.6, -3.0, -0.4, -1.5]}
    assert select_negatives_by_margin(teacher, T) == (["b", "c"], [-1.6, -3.0])  # fewer than 10: kept as they are


def test_conversation_rewrite_filter():
    turns = [{"conv_id": "C:x", "turn": 0, "gold_passage": "p1"}, {"conv_id": "C:x", "turn": 1, "gold_passage": "p2"}]
    for t in turns:
        t.update(user="Chi progettò il ponte di Rialto?", rewrite="Chi progettò il ponte di Rialto?")
    top = {"C:x:0:rewrite": ["p1"], "C:x:0:user": ["p1"], "C:x:1:rewrite": ["p2"], "C:x:1:user": ["z"]}
    assert all(check_conversation(turns, top, T).values())
    top["C:x:1:user"] = ["z", "y", "p2"]  # the dependent question alone already finds the passage (top 3)
    assert not check_conversation(turns, top, T)["domanda_dipendente"]
    top["C:x:1:user"] = ["z", "y", "w", "p2"]  # found only at rank 4: still counts as dependent
    assert check_conversation(turns, top, T)["domanda_dipendente"]



def test_turn_signals():
    from nostrano.filters.rules import turn_signals
    from nostrano.schemas import TurnSignals
    turn = {"conv_id": "C:x", "turn": 1, "gold_passage": "p2",
            "user": "E chi lo progettò?", "rewrite": "Chi progettò il ponte di Rialto a Venezia?"}
    top = {"C:x:1:user": ["z", "y", "w", "p2"], "C:x:1:rewrite": ["p2"]}
    signals = turn_signals(turn, top)
    assert signals["rango_domanda"] == 4 and signals["rango_riscrittura"] == 1
    assert {"ponte", "rialto", "venezia"} <= set(signals["parole_aggiunte"])
    assert "progettò" not in signals["parole_aggiunte"]
    TurnSignals.model_validate(signals)
    top["C:x:1:user"] = ["z"]  # not retrieved at all
    assert turn_signals(turn, top)["rango_domanda"] is None


def test_query_language_tolerates_foreign_names():
    from nostrano.corpus.text import query_is_italian
    assert query_is_italian("carriere amministrative Temistio proconsole praefectus urbi")
    assert query_is_italian("Per quanti anni studiò nel monastero prima di prendere i voti religiosi?")
    assert not query_is_italian("What are the main causes of the French Revolution?")


def test_splits_are_per_document_and_meet_minimums():
    from collections import Counter
    from nostrano.splits.documents import assign_splits
    counts = {f"doc{i}": Counter({"A": 3, "B": 1 if i % 2 else 0}) for i in range(1000)}
    splits = assign_splits(counts, "seed")
    assert set(splits) == set(counts)
    test_docs = [d for d, s in splits.items() if s == "test"]
    assert sum(counts[d]["A"] for d in test_docs) >= 500
    assert sum(counts[d]["B"] for d in test_docs) >= 300
    assert splits == assign_splits(counts, "seed")  # deterministic


def _judgment(p_answer, p_grade3):
    return {"contiene_risposta": p_answer, "pertinenza": {"3": p_grade3, "0": 1 - p_grade3}}


def test_relabeling_of_margin_false_negatives():
    # positive -1.0: "a" (-1.2), "d" (-0.4), "e" (-1.5) are dropped by the margin
    teacher = {"positive_logit": -1.0, "candidates": ["a", "b", "c", "d", "e"],
               "logits": [-1.2, -1.6, -3.0, -0.4, -1.5]}
    assert margin_false_negatives(teacher, T) == [("a", -1.2), ("d", -0.4), ("e", -1.5)]
    # "d" and "e" answer the question, "a" does not: "a" goes back among the negatives
    judged = {"judgments": {"a": _judgment(0.1, 0.9), "d": _judgment(0.97, 0.9), "e": _judgment(0.6, 0.2)}}
    extra, extra_scores, not_false = relabeled(teacher, judged, "domanda_specifica", T)
    assert (extra, extra_scores, not_false) == (["d", "e"], [-0.4, -1.5], frozenset({"a"}))
    assert select_negatives_by_margin(teacher, T, not_false) == (["a", "b", "c"], [-1.2, -1.6, -3.0])
    # keyword queries have no question: top relevance grade instead of "contains the answer"
    extra, _, not_false = relabeled(teacher, judged, "ricerca_per_parole_chiave", T)
    assert (extra, not_false) == (["d", "a"], frozenset({"e"}))  # best teacher logit first
    # a candidate without a judgment stays dropped
    extra, _, not_false = relabeled(teacher, {"judgments": {"d": _judgment(0.9, 0.9)}}, None, T)
    assert (extra, not_false) == (["d"], frozenset())
    assert is_extra_positive(_judgment(0.5, 0.0), False, T) and not is_extra_positive(_judgment(0.49, 1.0), False, T)

