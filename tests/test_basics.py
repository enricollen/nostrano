import json

import pytest
from pydantic import ValidationError

from nostrano.corpus.passages import split_passages
from nostrano.jsonl import append_jsonl, read_jsonl
from nostrano.schemas import ConversationOutput, QuestionsOutput


def words(n: int, word: str = "parola") -> str:
    return " ".join([word] * n)


def test_passages_respect_length_bounds():
    text = "\n".join(words(80) for _ in range(10))
    passages = split_passages(text)
    assert passages
    assert all(120 <= len(p.split()) <= 350 for p in passages)


def test_short_document_yields_nothing():
    assert split_passages(words(50)) == []


def test_long_paragraph_is_split_at_sentences():
    paragraph = " ".join(words(30) + "." for _ in range(30))
    assert all(len(p.split()) <= 350 for p in split_passages(paragraph))


def test_jsonl_skips_truncated_line(tmp_path):
    path = tmp_path / "x.jsonl"
    append_jsonl(path, {"a": 1})
    with open(path, "a") as f:
        f.write('{"a": ')  # simulated crash mid-write
    assert list(read_jsonl(path)) == [{"a": 1}]


def test_questions_output_roundtrip():
    payload = {
        "rispondibile": True,
        "domande": [{"tipo": "domanda_specifica", "domanda": "Quando è stato costruito il ponte?"}],
        "ragionamento": {"tipo": "implicazione", "domanda": "...", "spiegazione": "..."},
    }
    assert QuestionsOutput.model_validate_json(json.dumps(payload)).rispondibile


def test_conversation_requires_three_turns():
    turn = {"domanda": "a", "riscrittura": "b", "risposta": "c", "passaggio": 1}
    with pytest.raises(ValidationError):
        ConversationOutput.model_validate({"turni": [turn, turn]})


def test_answer_copied_from_passage_is_flagged():
    from nostrano.filters.lexical import answer_is_copied

    passage = "I Longobardi, partiti dalla Pannonia, attraversarono le Alpi nel 568."
    assert answer_is_copied("La Pannonia", passage)
    assert not answer_is_copied("Da nord-est, scendendo verso la pianura", passage)
