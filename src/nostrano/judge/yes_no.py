"""Yes/no judgments read from Qwen's next-token probabilities.

The model is asked a closed question; instead of generating the answer we read
the probability mass on "sì" versus "no" tokens and renormalize.
"""

from __future__ import annotations

from nostrano.generate.llm import LLMClient
from nostrano.generate.prompts import render

FAITHFULNESS_PROMPT = "F-v1"


def _starts_like(token: str, word: str) -> bool:
    t = token.strip().strip("«»\"'").lower()
    return bool(t) and word.startswith(t)


def yes_probability(probs: dict[str, float]) -> tuple[float, float]:
    """``(p_yes, mass)``: P(sì) renormalized over sì+no, and the mass those tokens had."""
    yes = sum(p for t, p in probs.items() if _starts_like(t, "sì") or _starts_like(t, "si"))
    no = sum(p for t, p in probs.items() if _starts_like(t, "no"))
    mass = yes + no
    return (yes / mass if mass else 0.0), mass


def faithfulness(client: LLMClient, passage: str, question: str, answer: str | None = None) -> tuple[float, float]:
    """P(the question, and the answer if given, only states facts supported by the passage)."""
    prompt = render(
        FAITHFULNESS_PROMPT,
        text=passage,
        question=question,
        answer_line=f"RISPOSTA PROPOSTA: {answer}\n" if answer else "",
        answer_clause=" (con la sua risposta)" if answer else "",
    )
    return yes_probability(client.next_token_probs([{"role": "user", "content": prompt}]))
