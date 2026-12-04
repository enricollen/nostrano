"""Turn validated Qwen outputs into queries with stable ids."""

from __future__ import annotations

from collections.abc import Iterator

GENERATOR = "qwen3.8-27b"


def iter_queries(question_results: dict[str, dict]) -> Iterator[dict]:
    """A and B queries from the "questions" task; discarded passages yield nothing."""
    for passage_id, row in question_results.items():
        output = row["output"]
        if not output["rispondibile"]:
            continue
        gen = {"model": GENERATOR, "prompt": row["prompt"]}
        for i, q in enumerate(output["domande"]):
            yield {"query_id": f"A:{passage_id}:{i}", "dataset": "A", "query": q["domanda"],
                   "query_type": q["tipo"], "persona": row["persona"], "positive": passage_id, "gen": gen}
        b = output.get("ragionamento")
        if b:
            yield {"query_id": f"B:{passage_id}:0", "dataset": "B", "query": b["domanda"],
                   "reasoning_type": b["tipo"], "rationale": b["spiegazione"], "answer": b["risposta"],
                   "persona": row["persona"], "positive": passage_id, "gen": gen}


def iter_turns(conversation_results: dict[str, dict], pairs: dict[str, dict]) -> Iterator[dict]:
    """One row per conversation turn, with the gold passage id resolved."""
    for pair_id, row in conversation_results.items():
        passages = pairs[pair_id]["passages"]
        for t, turn in enumerate(row["output"]["turni"]):
            yield {"conv_id": f"C:{pair_id}", "turn": t, "user": turn["domanda"], "rewrite": turn["riscrittura"],
                   "answer": turn["risposta"], "gold_passage": passages[turn["passaggio"] - 1],
                   "persona": row["persona"], "gen": {"model": GENERATOR, "prompt": row["prompt"]}}
