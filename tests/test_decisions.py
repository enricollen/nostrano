from nostrano.generate.prompts import render
from nostrano.judge.decisions import ANSWER_PROMPT, RELEVANCE_PROMPT, user_messages


def test_v2_prompts_share_a_separate_first_message():
    # v2: the shared part (query + passage) is its own user message, identical in the two prompts,
    # so llama.cpp can resume the second prompt from the checkpoint at the last user message
    rel = user_messages(render(RELEVANCE_PROMPT, query="Chi?", text="Testo."))
    ans = user_messages(render(ANSWER_PROMPT, query="Chi?", text="Testo."))
    assert len(rel) == len(ans) == 2
    assert rel[0] == ans[0] and rel[0]["content"].endswith("Testo.")
    assert rel[1]["content"].startswith("TIPO:") and rel[1] != ans[1]
    # v1 has no break: a single message, as judged in the comparison of 21/11
    assert len(user_messages(render("D-ans-v1", query="Chi?", text="Testo."))) == 1
