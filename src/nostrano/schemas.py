"""Record schemas shared by all pipeline stages.

Two families of models live here:

* dataset records (``Passage``, ``RetrievalRecord``, ...) written to JSONL;
* LLM output models (``QuestionsOutput``, ``ConversationOutput``) whose JSON
  schema is sent to the inference server to constrain decoding.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QueryType = Literal["domanda_specifica", "ricerca_per_parole_chiave", "domanda_generica"]
ReasoningType = Literal["implicazione", "applicazione_a_un_caso", "confronto", "calcolo"]
LabelSource = Literal["qwen_logprob", "reranker", "costruzione"]


class Record(BaseModel):
    """Base class: unknown fields are an error, so schema drift is caught early."""

    model_config = ConfigDict(extra="forbid")


# --- Corpus -----------------------------------------------------------------


class Passage(Record):
    passage_id: str  # "<source>:<doc>:p<n>"
    doc_id: str
    title: str
    text: str
    source: str
    domain: str
    license: str
    url: str
    meta: dict | None = None  # source-specific: attribution, URN, in-force date (Normattiva)


# --- Provenance -------------------------------------------------------------


class GenInfo(Record):
    model: str
    prompt: str  # versioned prompt id, e.g. "A-v1"


class TeacherScores(Record):
    model: str
    scores: list[float]  # [positive, *negatives], same order as the record; bge: sigmoid in [0, 1],
    # cascade teacher (v0): raw logits, as distillation losses expect (log_softmax over them)
    scores_positives_extra: list[float] | None = None  # same, for ``positives_extra`` (v0)


# --- A / B: retrieval -------------------------------------------------------


class RetrievalRecord(Record):
    """Dataset A record; dataset B extends it with reasoning fields."""

    query_id: str
    query: str
    query_type: QueryType | None = None
    persona: str
    positive: str  # passage_id
    negatives: list[str] = Field(default_factory=list)
    # v0: fewer than 5 negatives left after the false-negative margin, i.e. many
    # candidates scored like the positive (likely ambiguous query). Never in a test split.
    pochi_negativi: bool | None = None
    # Candidates dropped by the margin that Qwen judged to answer the query (RLHN-style relabeling,
    # only for ``pochi_negativi`` queries): further positives, not negatives.
    positives_extra: list[str] | None = None
    teacher: TeacherScores | None = None
    # Test only (apply_test_review.py): the LLM review of the record and, if it was
    # corrected, the original fields.
    revisione: dict | None = None
    originale: dict | None = None
    gen: GenInfo
    license: str


class ReasoningRecord(RetrievalRecord):
    reasoning_type: ReasoningType
    rationale: str  # used only for quality control
    answer: str | None = None  # short answer (from A-v4), used only for quality control


# --- C: conversations -------------------------------------------------------


class TurnSignals(Record):
    """How much a turn depends on the conversation (QReCC/CANARD-style annotations):
    the consumer picks its own subset instead of a single hard filter."""

    rango_domanda: int | None    # rank of the gold passage searching the question alone (None: not in top 100)
    rango_riscrittura: int | None  # same, searching the rewrite
    parole_aggiunte: list[str]   # content words the rewrite adds to the question


class Turn(Record):
    user: str
    rewrite: str
    answer: str
    gold_passage: str
    segnali: TurnSignals | None = None  # absent in the pilot records (17/11)


class ConversationRecord(Record):
    conv_id: str
    passages: list[str]
    persona: str
    turns: list[Turn]
    gen: GenInfo
    license: str
    revisione: dict | None = None  # test only, see RetrievalRecord
    originale: dict | None = None


# --- D: typed decisions -----------------------------------------------------


class Decisions(Record):
    pertinenza: dict[str, dict[str, float]]  # passage_id -> {"0".."3": prob}
    contiene_risposta: dict[str, float]  # passage_id -> prob
    nessuno_risponde: float


class DecisionRecord(Record):
    query_id: str
    query: str | None = None  # the text judged (test: written by apply_test_review.py)
    candidates: list[str]
    decisions: Decisions
    label_source: dict[str, LabelSource]


# --- LLM outputs (constrained decoding) ------------------------------------


class GeneratedQuestion(Record):
    tipo: QueryType
    domanda: str


class GeneratedReasoningQuestionV1(Record):
    tipo: ReasoningType
    domanda: str
    spiegazione: str


class GeneratedReasoningQuestion(Record):
    """From A-v2: the explanation comes first, so the model fixes the logical
    link before writing the question (field order drives generation order)."""

    tipo: ReasoningType
    spiegazione: str
    domanda: str


class GeneratedReasoningQuestionV4(Record):
    """From A-v4: a short answer before the question, used by the lookup filter."""

    tipo: ReasoningType
    spiegazione: str
    risposta: str
    domanda: str


class QuestionsOutputV1(Record):
    """Call 1 with prompt A-v1 (kept to reproduce M0 outputs)."""

    rispondibile: bool
    domande: list[GeneratedQuestion] = Field(default_factory=list, max_length=2)
    ragionamento: GeneratedReasoningQuestionV1 | None = None


class QuestionsOutput(Record):
    """Call 1 (one per passage): two A questions and one B question."""

    rispondibile: bool
    domande: list[GeneratedQuestion] = Field(default_factory=list, max_length=2)
    ragionamento: GeneratedReasoningQuestion | None = None


class QuestionsOutputV4(Record):
    """Call 1 with prompt A-v4 (B carries a short answer)."""

    rispondibile: bool
    domande: list[GeneratedQuestion] = Field(default_factory=list, max_length=2)
    ragionamento: GeneratedReasoningQuestionV4 | None = None


class GeneratedTurn(Record):
    """Field order drives generation: the source passage is chosen before the question."""

    passaggio: Literal[1, 2]
    domanda: str
    riscrittura: str
    risposta: str


class ConversationOutput(Record):
    """Call 2 (one per passage pair): a three-turn conversation."""

    turni: list[GeneratedTurn] = Field(min_length=3, max_length=3)


class GeneratedTurnV2(Record):
    """C-v2: the full rewrite comes first, the contextual question is derived from it by removing."""

    passaggio: Literal[1, 2]
    riscrittura: str
    domanda: str
    risposta: str


class ConversationOutputV2(Record):
    turni: list[GeneratedTurnV2] = Field(min_length=3, max_length=3)


# Each prompt version is tied to the output schema it was written for.
OUTPUT_SCHEMAS: dict[str, type[Record]] = {
    "A-v1": QuestionsOutputV1,
    "A-v2": QuestionsOutput,
    "A-v3": QuestionsOutput,
    "A-v4": QuestionsOutputV4,
    "A-v5": QuestionsOutputV4,
    "C-v1": ConversationOutput,
    "C-v2": ConversationOutputV2,
}
