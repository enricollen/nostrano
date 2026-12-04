"""Typed decisions for dataset D, read from Qwen's next-token probabilities.

For each (query, candidate): relevance on a 0-3 scale and "contains the answer" (yes/no).
The two prompts share their prefix (instructions, query, passage). From v2 that
prefix is a separate user message: Qwen3.8 is hybrid (linear-attention layers), so llama.cpp can
resume a cached prompt only from a checkpoint, and it makes one at the start of the last user
message. With v1 (one message) the second read re-evaluated ~480 of ~640 tokens; with v2 ~100.
"Nobody answers" is derived without calls.
"""

from __future__ import annotations

import math

from nostrano.generate.llm import LLMClient
from nostrano.generate.prompts import render
from nostrano.judge.yes_no import yes_probability

RELEVANCE_PROMPT = "D-pert-v2"
ANSWER_PROMPT = "D-ans-v2"
MESSAGE_BREAK = "\n[[MESSAGGIO]]\n"  # in a template: split the prompt into consecutive user messages
GRADES = ("0", "1", "2", "3")


def grade_distribution(probs: dict[str, float]) -> tuple[dict[str, float], float]:
    """``(distribution, mass)``: probabilities of the digits 0-3, renormalized."""
    mass_by_grade = {g: sum(p for t, p in probs.items() if t.strip() == g) for g in GRADES}
    mass = sum(mass_by_grade.values())
    if not mass:
        return {}, 0.0
    return {g: round(p / mass, 4) for g, p in mass_by_grade.items() if p / mass >= 1e-4}, mass


def user_messages(prompt: str) -> list[dict]:
    return [{"role": "user", "content": part} for part in prompt.split(MESSAGE_BREAK)]


def judge_candidate(client: LLMClient, query: str, passage: str,
                    prompts: tuple[str, str] = (RELEVANCE_PROMPT, ANSWER_PROMPT)) -> dict:
    """Relevance distribution and P(contains the answer) for one candidate.
    ``prompts``: (relevance, answer) versions; the default is the current one."""
    fields = {"query": query, "text": passage}
    relevance_prompt, answer_prompt = prompts
    relevance, rel_mass = grade_distribution(client.next_token_probs(user_messages(render(relevance_prompt, **fields))))
    p_answer, ans_mass = yes_probability(client.next_token_probs(user_messages(render(answer_prompt, **fields))))
    return {"pertinenza": relevance, "contiene_risposta": round(p_answer, 4),
            "massa": {"pertinenza": round(rel_mass, 4), "contiene_risposta": round(ans_mass, 4)}}


def nobody_answers(p_answer_by_candidate: dict[str, float], positive: str) -> float:
    """P(no candidate other than the positive contains the answer), assuming independence."""
    return round(math.prod(1 - p for pid, p in p_answer_by_candidate.items() if pid != positive), 4)
