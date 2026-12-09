"""`python -m app.cli chat`: a conversation in the terminal, where a question can follow up on the answers so far."""
import builtins

import anthropic
import pytest

from app import answer as answer_mod
from app import cli
from app.config import settings
from app.llm import LLMTransient
from tests.test_followups import FollowLLM, make_corpus, raw

HUM = raw("They hum quietly [1].", (1, "They hum quietly"))


@pytest.fixture
def typed(monkeypatch):
    """Sets what the user types at the prompt, one line per question; the input then ends (Ctrl-Z or Ctrl-D)."""
    def set_lines(*lines):
        waiting = list(lines)

        def read(prompt=""):
            if not waiting:
                raise EOFError
            return waiting.pop(0)
        monkeypatch.setattr(builtins, "input", read)
    return set_lines


def test_a_second_question_is_asked_with_the_first_as_its_history(typed, capsys):
    make_corpus()
    llm = FollowLLM(HUM)
    typed("Why do widgets hum?", "And in the rain?")
    assert cli.main(["chat", "-k", "2"], llm=llm) == 0
    first, second = llm.calls
    assert not first.history and [p.number for p in first.passages] == [1, 2]
    (turn,) = second.history
    assert (turn.question, turn.answer) == ("Why do widgets hum?", "They hum quietly [1].")
    assert [p.number for p in turn.passages] == [1, 2]
    assert second.question == "And in the rain?"  # answered as asked
    assert llm.rewrites[0][1] == "And in the rain?" and len(llm.rewrites) == 1  # and searched for as rewritten
    assert all(p.number > 2 for p in second.passages)  # only passages the first turn did not show
    out = capsys.readouterr().out
    assert out.count("\nReferences\n") == 2 and "Searched for: How do widgets fail in the rain?" in out
    assert "/new starts over" in out and "/quit" in out  # the opening lines say how to start over and to leave


def test_the_first_question_can_be_given_on_the_command_line(typed):
    make_corpus()
    llm = FollowLLM(HUM)
    typed("And in the rain?")
    assert cli.main(["chat", "-k", "2", "Why do widgets hum?"], llm=llm) == 0
    assert [c.question for c in llm.calls] == ["Why do widgets hum?", "And in the rain?"]
    assert len(llm.calls[1].history) == 1


def test_new_starts_a_conversation_and_quit_ends_it(typed):
    make_corpus()
    llm = FollowLLM(HUM)
    typed("Why do widgets hum?", "", "/new", "Why do widgets hum?", "/quit", "never asked")
    assert cli.main(["chat", "-k", "2"], llm=llm) == 0
    assert len(llm.calls) == 2 and not llm.calls[1].history and llm.rewrites == []  # the blank line asks nothing


def test_an_answer_that_cites_nothing_is_not_carried_into_the_next_question(typed):
    make_corpus()
    llm = FollowLLM(raw("I couldn't find that in the passages."))
    typed("What is the weather?", "Why do widgets hum?")
    assert cli.main(["chat", "-k", "2"], llm=llm) == 0
    assert not llm.calls[1].history and llm.rewrites == []


def test_a_failed_question_is_reported_and_the_conversation_goes_on(typed, capsys):
    make_corpus()

    class Flaky(FollowLLM):
        def answer(self, question, passages, on_text=None, history=None):
            if question == "Broken?":
                raise LLMTransient("down")
            return super().answer(question, passages, on_text, history)

    llm = Flaky(HUM)
    typed("Why do widgets hum?", "Broken?", "And in the rain?")
    assert cli.main(["chat", "-k", "2"], llm=llm) == 0
    assert capsys.readouterr().err.strip()  # the failure is said, on stderr
    (turn,) = llm.calls[-1].history  # the failed question left no turn behind, the first one is still there
    assert turn.question == "Why do widgets hum?"


def test_a_full_conversation_is_ended_and_a_new_one_started(typed, capsys, monkeypatch):
    """Never trimmed from the front: the answers cite passages by numbers that count from the first turn."""
    make_corpus()
    monkeypatch.setattr(answer_mod, "HISTORY_TURNS", 2)
    llm = FollowLLM(HUM)
    typed("Why do widgets hum?", "And in the rain?", "And in the sun?")
    assert cli.main(["chat", "-k", "1"], llm=llm) == 0
    assert [len(c.history or []) for c in llm.calls] == [0, 1, 0]
    assert "as long as it can get" in capsys.readouterr().out


def test_chat_stores_its_prompts_for_the_follow_ups(typed, monkeypatch):
    make_corpus()
    made = []

    def fake_llm(**kwargs):
        made.append(kwargs)
        return FollowLLM(HUM)

    monkeypatch.setattr(cli, "AnthropicLLM", fake_llm)
    typed()
    assert cli.main(["chat"]) == 0 and made == [{"cache_answers": True}]
    monkeypatch.setattr(settings, "prompt_cache", False)
    assert cli.main(["chat"]) == 0 and made[1] == {"cache_answers": False}


def test_the_server_and_the_terminal_share_the_limits_on_a_conversation():
    from app import main
    assert main.HISTORY_TURNS is answer_mod.HISTORY_TURNS == 8 and answer_mod.HISTORY_PASSAGES == 120
    assert anthropic  # the client library is importable where the chat runs
