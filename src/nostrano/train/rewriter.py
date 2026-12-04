"""Conversational query rewriter trained on dataset C: prompt and examples.

The rewriter sees what a real system has: the previous turns (question and answer) and the last
question; it must write a self-contained search query. Only dependent turns (2 and 3) are used:
the first turn has no context to resolve. Note: the reference rewrites of C were
written knowing the passage, so they also add words that are not in the conversation.
"""

from __future__ import annotations

import json
from pathlib import Path

SYSTEM = ("Riscrivi l'ultima domanda dell'utente come una domanda completa che si capisca da sola, senza la "
          "conversazione: risolvi i riferimenti (pronomi, \"lì\", \"l'anno dopo\", parti sottintese) usando la "
          "conversazione. La domanda serve a un motore di ricerca. Rispondi solo con la domanda riscritta.")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def messages(history: list[dict], question: str) -> list[dict]:
    """Chat messages for one turn; ``history`` = previous turns with ``user`` and ``answer``."""
    lines = []
    for t in history:
        lines += [f"Utente: {t['user']}", f"Assistente: {t['answer']}"]
    user = "Conversazione:\n" + "\n".join(lines) + f"\n\nUltima domanda: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def examples(path: Path) -> list[dict]:
    """One example per dependent turn: id, messages, reference rewrite, gold passage, raw question, history."""
    out = []
    for r in read_jsonl(path):
        for k, t in enumerate(r["turns"]):
            if k == 0:
                continue
            history = r["turns"][:k]
            out.append({"id": f"{r['conv_id']}#{k + 1}", "messages": messages(history, t["user"]),
                        "rewrite": t["rewrite"], "gold": t["gold_passage"], "user": t["user"],
                        "history": [h["user"] for h in history]})
    return out


def clean(text: str) -> str:
    """Model output to a single query line (drops a leftover empty think block and quotes)."""
    text = text.split("</think>")[-1].strip()
    text = text.splitlines()[0].strip() if text else ""
    return text.strip('"«»').strip()
