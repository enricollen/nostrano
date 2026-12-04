"""A run directory (the pilot, the full v0) and where each pipeline step keeps its files.

``<run_dir>/run.json`` fixes the corpus and the prompt versions of the run, so every
step reads the same inputs and a rerun never mixes versions:

    {"corpus": "data/corpus/m1/corpus.jsonl", "question_prompt": "A-v4", "conv_prompt": "C-v1"}

Optional ``"teacher"``: name of a reranker in ``nostrano.mine.models.RERANKERS`` used as the
second stage of a cascade (v0). Without it, the single reranker's scores are the teacher (pilot).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from nostrano.judge.decisions import ANSWER_PROMPT, RELEVANCE_PROMPT
from nostrano.judge.yes_no import FAITHFULNESS_PROMPT


@dataclass(frozen=True)
class Run:
    dir: Path
    corpus: Path
    question_prompt: str
    conv_prompt: str
    teacher: str | None = None

    @classmethod
    def load(cls, run_dir: Path | str) -> Run:
        run_dir = Path(run_dir)
        config = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        return cls(dir=run_dir, corpus=Path(config["corpus"]),
                   question_prompt=config["question_prompt"], conv_prompt=config["conv_prompt"],
                   teacher=config.get("teacher"))

    @property
    def passages(self) -> Path:
        return self.dir / "passages.jsonl"

    @property
    def pairs(self) -> Path:
        return self.dir / "pairs.jsonl"

    def gen_queue(self, task: str, prompt: str | None = None) -> Path:
        """Queue of a generation task; ``prompt`` overrides the run's version (prompt trials)."""
        default = self.question_prompt if task == "questions" else self.conv_prompt
        return self.dir / "gen" / f"{task}-{prompt or default}"

    @property
    def faithfulness_queue(self) -> Path:
        return self.dir / "judge" / f"faithfulness-{FAITHFULNESS_PROMPT}"

    @property
    def mining(self) -> Path:
        return self.dir / "mining"

    @property
    def query_retrieval(self) -> Path:
        return self.mining / "retrieval.jsonl"

    def turn_retrieval(self, prompt: str | None = None) -> Path:
        return self.mining / f"retrieval_{prompt or self.conv_prompt}.jsonl"

    @property
    def rerank_queue(self) -> Path:
        return self.mining / "rerank"

    @property
    def teacher_queue(self) -> Path:
        """Second stage of the cascade: the teacher's logits on the positive + top candidates."""
        return self.mining / f"rerank-{self.teacher}"

    @property
    def relabel_queue(self) -> Path:
        """Qwen's judgments of the candidates dropped as false negatives (relabel_false_negatives.py)."""
        return self.dir / "judge" / f"relabel-{RELEVANCE_PROMPT}-{ANSWER_PROMPT}"

    @property
    def records(self) -> Path:
        return self.dir / "records"
