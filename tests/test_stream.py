"""Streaming: progress events from ask, the thread-to-iterator bridge, the NDJSON endpoint and the SDK stream."""
import json
import threading
from types import SimpleNamespace

import anthropic
import pytest
from anthropic.lib.streaming import TextEvent
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import answer as answer_mod
from app import corpus as corpus_mod
from app import main, stream
from app.answer import Answer
from app.config import settings
from app.llm import (AnthropicLLM, LLMError, LLMRefusal, LLMTransient, LLMUnavailable, RawAnswer, RawCitation,
                     SYSTEM_PROMPT)
from tests.test_agent import two_papers
from tests.test_answer import FakeLLM, make_corpus, passages

RAW = RawAnswer(answer="Widgets hum [1].", citations=[RawCitation(passage=1, quote="They hum quietly")])


class StreamingLLM(FakeLLM):
    """Writes the answer in pieces when asked to stream it; `fail` is raised in place of the answer."""

    def __init__(self, raw=RAW, pieces=("Widgets ", "hum [1]."), fail=None, **kwargs):
        super().__init__(raw, **kwargs)
        self.pieces, self.fail = pieces, fail

    def answer(self, question, passages, on_text=None):
        self.calls.append((question, passages))
        if self.fail:
            raise self.fail
        for piece in self.pieces if on_text else ():
            on_text(piece)
        return self.raw


@pytest.fixture(autouse=True)
def _reset_main(monkeypatch):
    monkeypatch.setattr(main, "_corpus", None)
    monkeypatch.setattr(main, "_llm", None)


def kinds(events):
    return [e["stage"] if e["type"] == "stage" else e["type"] for e in events]


# ---------- ask ----------

def test_ask_reports_each_step_and_the_answer_before_the_claim_check():
    events = []
    llm = StreamingLLM()
    a = answer_mod.ask("widgets hum", make_corpus(), llm, verify=True, emit=events.append)
    assert kinds(events) == ["answer", "text", "text", "answer", "check"]
    assert events[0] == {"type": "stage", "stage": "answer", "passages": len(a.passages)}
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Widgets hum [1]."
    shown = events[3]["answer"]
    assert shown is a and a.support  # the same object: the check fills it in after it was shown
    assert len(llm.verify_calls) == 1


def test_ask_without_the_claim_check_reports_no_check_step():
    events = []
    answer_mod.ask("widgets hum", make_corpus(), StreamingLLM(), verify=False, emit=events.append)
    assert kinds(events) == ["answer", "text", "text", "answer"]


def test_agentic_ask_reports_each_follow_up_search_as_it_runs():
    events = []
    llm = StreamingLLM()
    llm.searches = [("evolutionary search", "2222.0002"), ("hum quietly", None)]
    a = answer_mod.ask("widgets hum", two_papers(), llm, k=1, agentic=True, emit=events.append)
    assert kinds(events)[:4] == ["search", "search", "search", "answer"]
    assert [e["query"] for e in events if e["type"] == "search"] == a.searches
    assert a.searches == ["2222.0002: evolutionary search", "hum quietly"]


def test_ask_without_a_listener_calls_the_model_as_before():
    llm = FakeLLM(RAW)  # its answer() takes no on_text
    assert answer_mod.ask("widgets hum", make_corpus(), llm).text == "Widgets hum [1]."


def test_ask_with_no_papers_reports_nothing():
    events = []
    a = answer_mod.ask("widgets", corpus_mod.build(), StreamingLLM(), emit=events.append)
    assert a.text == answer_mod.NO_PAPERS and events == []


# ---------- the bridge ----------

def test_events_are_passed_on_in_order_and_end_with_the_result():
    def run(emit):
        emit({"type": "stage", "stage": "answer"})
        emit({"type": "text", "text": "hi"})
        return "the answer"

    assert list(stream.events(run)) == [{"type": "stage", "stage": "answer"}, {"type": "text", "text": "hi"},
                                        {"type": "done", "answer": "the answer"}]


@pytest.mark.parametrize("exc,kind,word", [
    (LLMUnavailable("x"), "unavailable", "ANTHROPIC_API_KEY"), (LLMTransient("x"), "transient", "try again"),
    (LLMRefusal("x"), "refused", "declined"), (LLMError("boom"), "failed", "boom")])
def test_a_model_failure_ends_the_stream_with_an_error_event(exc, kind, word):
    def run(emit):
        emit({"type": "stage", "stage": "answer"})
        raise exc

    *_, last = stream.events(run)
    assert last["type"] == "error" and last["error"] == kind and word in last["detail"]


def test_an_unexpected_failure_is_reported_without_its_details():
    def run(emit):
        raise RuntimeError("secret path C:/somewhere")

    (only,) = stream.events(run)
    assert only == {"type": "error", "error": "failed", "detail": "The server could not answer this question."}


def test_closing_the_stream_early_stops_the_work_at_its_next_step():
    reached, stopped, release = [], threading.Event(), threading.Event()

    def run(emit):
        try:
            emit({"type": "stage", "stage": "search"})
            release.wait(5)  # the reader leaves while this step is running
            emit({"type": "stage", "stage": "answer"})
            reached.append("the paid call")
        finally:
            stopped.set()

    events = stream.events(run)
    assert next(events) == {"type": "stage", "stage": "search"}
    events.close()
    release.set()
    assert stopped.wait(5) and reached == []


# ---------- the endpoint ----------

def lines(response):
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines()]


def client(llm, monkeypatch):
    monkeypatch.setattr(main, "_llm", llm)
    return TestClient(main.app)


def test_stream_endpoint_sends_one_json_event_per_line_and_ends_with_the_full_answer(monkeypatch):
    make_corpus()
    monkeypatch.setattr(settings, "agentic", False)
    c = client(StreamingLLM(), monkeypatch)
    r = c.post("/api/ask/stream", json={"question": "widgets hum"})
    events = lines(r)
    assert kinds(events) == ["answer", "text", "text", "answer", "check", "done"]
    assert r.headers["cache-control"] == "no-store" and r.headers["x-accel-buffering"] == "no"
    whole = c.post("/api/ask", json={"question": "widgets hum"}).json()
    assert events[-1]["answer"] == whole and whole["support"]
    assert events[3]["answer"] == {**whole, "support": []}  # shown before the check ran


def test_stream_endpoint_follows_the_agentic_setting_and_the_request(monkeypatch):
    two_papers()
    llm = StreamingLLM()
    llm.searches = [("evolutionary search", "2222.0002")]
    c = client(llm, monkeypatch)
    events = lines(c.post("/api/ask/stream", json={"question": "widgets hum", "verify": False}))
    assert kinds(events)[:2] == ["search", "search"] and events[-1]["answer"]["searches"]
    events = lines(c.post("/api/ask/stream", json={"question": "widgets hum", "verify": False, "agentic": False}))
    assert "search" not in kinds(events) and events[-1]["answer"]["searches"] == []


def test_stream_endpoint_reports_a_model_failure_as_its_last_event(monkeypatch):
    make_corpus()
    monkeypatch.setattr(settings, "agentic", False)
    events = lines(client(StreamingLLM(fail=LLMTransient("x")), monkeypatch)
                   .post("/api/ask/stream", json={"question": "widgets"}))
    assert kinds(events) == ["answer", "error"] and events[-1]["error"] == "transient"
    assert "try again" in events[-1]["detail"]


def test_stream_endpoint_is_guarded_like_ask(monkeypatch):
    make_corpus()
    c = client(StreamingLLM(), monkeypatch)
    assert c.post("/api/ask/stream", json={"question": ""}).status_code == 422
    post = lambda **headers: c.post("/api/ask/stream", json={"question": "x"}, headers=headers).status_code
    assert post(Origin="http://evil.example") == 403
    monkeypatch.setattr(settings, "api_token", SecretStr("s3cret-token"))
    assert post() == 401 and post(**{"X-API-Token": "s3cret-token"}) == 200


def test_stream_and_plain_questions_share_one_limit(monkeypatch):
    make_corpus()
    monkeypatch.setattr(settings, "ask_limit_per_hour", 2)
    c = client(StreamingLLM(), monkeypatch)
    assert c.post("/api/ask/stream", json={"question": "x"}).status_code == 200
    assert c.post("/api/ask", json={"question": "x"}).status_code == 200
    r = c.post("/api/ask/stream", json={"question": "x"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_the_page_asks_through_the_stream_and_reads_it_as_it_arrives(monkeypatch):
    html = client(StreamingLLM(), monkeypatch).get("/").text
    assert '"/api/ask/stream"' in html and "getReader()" in html and '"/api/ask"' not in html


# ---------- the Anthropic stream ----------

class FakeStream:
    def __init__(self, snapshots, final):
        self.snapshots, self.final, self.closed = snapshots, final, False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def __iter__(self):
        yield SimpleNamespace(type="message_start")
        for snapshot in self.snapshots:
            yield TextEvent(type="text", text="", snapshot=snapshot)
        yield SimpleNamespace(type="message_stop")

    def get_final_message(self):
        return self.final


def streaming_client(monkeypatch, fake):
    sent = {}

    def open_stream(**kwargs):
        sent.update(kwargs)
        if isinstance(fake, Exception):
            raise fake
        return fake

    monkeypatch.setattr(anthropic, "Anthropic",
                        lambda **kw: SimpleNamespace(messages=SimpleNamespace(stream=open_stream)))
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    return sent


FINAL = SimpleNamespace(stop_reason="end_turn", parsed_output=RAW,
                        usage=SimpleNamespace(input_tokens=900, output_tokens=50))
ESC = chr(92)  # a backslash, spelled out so that no tool rewrites it
SNAPSHOTS = ["", "{", '{"answer":"Wid', '{"answer":"Widgets hum' + ESC, '{"answer":"Widgets hum' + ESC + 'n[1].',
             '{"answer":"Widgets hum' + ESC + 'n[1].","citations":[{"passage":1,"quote":"They hum']


def test_streamed_answer_sends_only_the_new_answer_text_and_returns_the_parsed_output(monkeypatch):
    fake = FakeStream(SNAPSHOTS, FINAL)
    sent = streaming_client(monkeypatch, fake)
    heard = []
    llm = AnthropicLLM(record_usage=True)
    ps = passages()
    assert llm.answer("q", ps, on_text=heard.append) is RAW
    assert heard == ["Wid", "gets hum", "\n[1]."] and fake.closed
    assert sent["model"] == settings.llm_model and sent["system"] == SYSTEM_PROMPT
    assert sent["output_format"] is RawAnswer
    assert sent["output_config"] == {"effort": settings.llm_effort} and sent["max_tokens"] == 16000
    assert not {"thinking", "temperature"} & set(sent) and len(sent["messages"]) == 1
    assert llm.usage == [{"call": "answer", "model": settings.llm_model, "input_tokens": 900, "output_tokens": 50,
                          "cache_write_tokens": 0, "cache_read_tokens": 0}]


def test_streamed_answer_keeps_the_refusal_and_empty_output_errors(monkeypatch):
    streaming_client(monkeypatch, FakeStream([], SimpleNamespace(stop_reason="refusal", parsed_output=None)))
    with pytest.raises(LLMRefusal):
        AnthropicLLM().answer("q", passages(), on_text=lambda t: None)
    streaming_client(monkeypatch, FakeStream([], SimpleNamespace(stop_reason="max_tokens", parsed_output=None)))
    with pytest.raises(LLMError, match="max_tokens"):
        AnthropicLLM().answer("q", passages(), on_text=lambda t: None)


def test_streamed_answer_maps_api_failures_like_any_other_call(monkeypatch):
    import httpx
    streaming_client(monkeypatch, anthropic.APIConnectionError(request=httpx.Request("POST", "http://x")))
    with pytest.raises(LLMTransient):
        AnthropicLLM().answer("q", passages(), on_text=lambda t: None)


def test_a_listener_that_stops_the_stream_closes_the_connection(monkeypatch):
    fake = FakeStream(SNAPSHOTS, FINAL)
    streaming_client(monkeypatch, fake)

    def gone(text):
        raise stream.ClientGone()

    with pytest.raises(stream.ClientGone):
        AnthropicLLM().answer("q", passages(), on_text=gone)
    assert fake.closed
