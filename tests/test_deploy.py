"""Spend limits on /api/ask, load limits on the PDF endpoint and the guarded production entry point."""
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import arxiv, main, pdflocate, ratelimit, serve
from app.config import Settings, settings
from app.llm import LLMError, LLMIncomplete, LLMRefusal, LLMTransient, LLMUnavailable
from app.ratelimit import DAY, HOUR, RateLimiter
from tests.test_answer import make_corpus
from tests.test_pdflocate import PAGES, write_pdf
from tests.test_stream import StreamingLLM, lines
from tests.test_surfaces import good_llm


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_per_client_hourly_limit_slides():
    clock = Clock()
    rl = RateLimiter(per_client_hour=2, per_day=0, clock=clock)
    assert rl.check("a") is None and rl.check("a") is None
    assert rl.check("a") == pytest.approx(HOUR)
    assert rl.check("b") is None  # other clients are counted apart
    clock.t += HOUR - 10
    assert rl.check("a") == pytest.approx(10)
    clock.t += 10
    assert rl.check("a") is None


def test_daily_limit_covers_every_client():
    clock = Clock()
    rl = RateLimiter(per_client_hour=0, per_day=3, clock=clock)
    assert [rl.check(c) for c in "abc"] == [None, None, None]
    assert rl.check("d") == pytest.approx(DAY)
    clock.t += DAY
    assert rl.check("d") is None


def test_refused_questions_are_not_counted():
    clock = Clock()
    rl = RateLimiter(per_client_hour=1, per_day=2, clock=clock)
    assert rl.check("a") is None
    for _ in range(5):
        assert rl.check("a") is not None
    assert rl.check("b") is None  # a's refusals did not use up the daily budget


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_corpus", None)
    monkeypatch.setattr(main, "_limiter", None)
    monkeypatch.setattr(main, "_pdf_limiter", None)
    monkeypatch.setattr(main, "_llm", good_llm())
    make_corpus()
    return TestClient(main.app, base_url="http://localhost")


def test_api_answers_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    ok = client.post("/api/ask", json={"question": "widgets hum", "verify": False})
    assert ok.status_code == 200
    r = client.post("/api/ask", json={"question": "widgets hum", "verify": False})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 3000
    assert client.get("/api/papers").status_code == 200  # only questions are limited


def test_bad_token_is_refused_before_it_counts(client, monkeypatch):
    monkeypatch.setattr(settings, "api_token", SecretStr("t"))
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    for _ in range(3):
        assert client.post("/api/ask", json={"question": "widgets"}).status_code == 401
    r = client.post("/api/ask", json={"question": "widgets hum", "verify": False}, headers={"X-API-Token": "t"})
    assert r.status_code == 200


def test_no_limits_by_default(client):
    for _ in range(5):
        assert client.post("/api/ask", json={"question": "widgets hum", "verify": False}).status_code == 200


def test_pdf_requests_are_limited_per_visitor(client, monkeypatch):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(settings, "pdf_limit_per_hour", 2)
    assert [client.get("/api/papers/1111.0001/pdf").status_code for _ in range(2)] == [200, 200]
    r = client.get("/api/papers/1111.0001/pdf", params={"quote": "hum quietly in the dark"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 3000
    assert client.get("/api/papers").status_code == 200  # only PDFs are limited
    assert client.post("/api/ask", json={"question": "widgets hum", "verify": False}).status_code == 200


def test_pdf_limit_is_on_unless_set_to_zero(client, monkeypatch):
    assert Settings.model_fields["pdf_limit_per_hour"].default > 0
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(settings, "pdf_limit_per_hour", 0)
    assert {client.get("/api/papers/1111.0001/pdf").status_code for _ in range(5)} == {200}


def test_pdf_is_served_plain_while_the_renderer_is_busy(client, monkeypatch):
    pdf = write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(main, "RENDER_WAIT_S", 0.01)
    monkeypatch.setattr(pdflocate, "highlighted", lambda *a: pytest.fail("rendered past the cap"))
    for _ in range(main.RENDER_SLOTS):  # every slot taken by another request
        assert main._render.acquire(timeout=1)
    try:
        r = client.get("/api/papers/1111.0001/pdf", params={"quote": "hum quietly in the dark"})
    finally:
        for _ in range(main.RENDER_SLOTS):
            main._render.release()
    assert r.status_code == 200 and r.content == pdf.read_bytes()


def test_locate_requests_count_against_the_pdf_limit(client, monkeypatch):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(settings, "pdf_limit_per_hour", 2)
    urls = ["/api/papers/1111.0001/locate", "/api/papers/1111.0001/pdf", "/api/papers/1111.0001/locate"]
    assert [client.get(u, params={"quote": "hum quietly in the dark"}).status_code for u in urls] == [200, 200, 429]


def test_locate_asks_to_retry_while_the_renderer_is_busy(client, monkeypatch):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(main, "RENDER_WAIT_S", 0.01)
    for _ in range(main.RENDER_SLOTS):  # every slot taken by another request
        assert main._render.acquire(timeout=1)
    try:
        r = client.get("/api/papers/1111.0001/locate", params={"quote": "hum quietly in the dark"})
    finally:
        for _ in range(main.RENDER_SLOTS):
            main._render.release()
    assert r.status_code == 503 and r.headers["retry-after"] == "1"
    assert client.get("/api/papers/1111.0001/locate", params={"quote": "hum quietly in the dark"}).json()["page"] == 1


def test_pdf_responses_may_be_cached_by_the_browser_only(client):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    for params in ({}, {"quote": "hum quietly in the dark"}):
        r = client.get("/api/papers/1111.0001/pdf", params=params)
        assert r.status_code == 200 and r.headers["cache-control"] == "private, max-age=3600"
        assert r.headers["x-content-type-options"] == "nosniff" and "inline" in r.headers["content-disposition"]


def test_serve_refuses_without_a_spend_guard_or_public_host(monkeypatch, capsys):
    monkeypatch.setattr(settings, "add_papers", False)  # its own rule: tests/test_library.py
    monkeypatch.setattr(settings, "allowed_hosts", serve.DEFAULT_HOSTS)
    assert serve.main() == 1
    err = capsys.readouterr().err
    assert "API_TOKEN" in err and "ALLOWED_HOSTS" in err
    monkeypatch.setattr(settings, "allowed_hosts", ["rag.example.org"])
    monkeypatch.setattr(settings, "ask_limit_per_hour", 10)
    assert serve.problems() and "ASK_LIMIT_PER_DAY" in serve.problems()[0]  # one limit alone is not enough
    monkeypatch.setattr(settings, "ask_limit_per_day", 200)
    assert serve.problems() == []
    monkeypatch.setattr(settings, "ask_limit_per_hour", 0)
    monkeypatch.setattr(settings, "api_token", SecretStr("t"))
    assert serve.problems() == []


def test_serve_starts_uvicorn_on_all_interfaces(monkeypatch):
    import uvicorn
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.update(app=app, **kw))
    monkeypatch.setattr(settings, "allowed_hosts", ["rag.example.org"])
    monkeypatch.setattr(settings, "api_token", SecretStr("t"))
    monkeypatch.setenv("PORT", "9000")
    assert serve.main() == 0
    assert started["app"] == "app.main:app" and started["host"] == "0.0.0.0" and started["port"] == 9000
    assert started["proxy_headers"] is True


CROSS_SITE_URLS = ["/api/arxiv/search?q=attention", "/api/papers", "/api/digest", "/api/papers/1111.0001/pdf",
                   "/api/papers/1111.0001/locate?quote=abc"]


def test_cross_site_get_is_refused(client, monkeypatch):
    """A link, <img> or <script> on another site's page sends no Origin on a GET, but it does send Sec-Fetch-Site."""
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(arxiv, "search", lambda *a, **k: ([], 0))  # the allowed search must not reach arXiv
    for url in CROSS_SITE_URLS:
        for site in ("cross-site", "same-site", "Cross-Site"):
            assert client.get(url, headers={"Sec-Fetch-Site": site}).status_code == 403, (url, site)
        for site in ("same-origin", "none"):  # the page's own requests; a typed URL or a bookmark
            assert client.get(url, headers={"Sec-Fetch-Site": site}).status_code == 200, (url, site)
        assert client.get(url).status_code == 200, url  # no header: curl, the CLI, old browsers


def test_cross_site_get_is_refused_with_a_token_set_and_pdfs_still_need_none(client, monkeypatch):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(settings, "api_token", SecretStr("t"))
    assert client.get("/api/papers/1111.0001/pdf", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/papers/1111.0001/pdf", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert client.get("/api/papers", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_refused_cross_site_pdf_does_not_use_the_pdf_budget(client, monkeypatch):
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    monkeypatch.setattr(settings, "pdf_limit_per_hour", 1)
    for url in ("/api/papers/1111.0001/pdf", "/api/papers/1111.0001/locate"):
        for _ in range(3):
            assert client.get(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/papers/1111.0001/pdf").status_code == 200


def test_cross_site_post_is_refused_by_sec_fetch_site_too(client):
    r = client.post("/api/ask", json={"question": "widgets hum", "verify": False},
                    headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    r = client.post("/api/ask", json={"question": "widgets hum", "verify": False},
                    headers={"Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 200


# ---------- AR-2: idle clients are forgotten, failed questions are not counted ----------

def test_idle_clients_are_forgotten():
    clock = Clock()
    rl = RateLimiter(per_client_hour=5, per_day=0, clock=clock)
    for i in range(2000):
        assert rl.check(f"visitor-{i}") is None
    clock.t += 2 * HOUR
    assert rl.check("x") is None
    assert list(rl._clients) == ["x"]


def test_a_full_table_forgets_idle_clients_at_once(monkeypatch):
    monkeypatch.setattr(ratelimit, "MAX_CLIENTS", 10)
    clock = Clock()
    rl = RateLimiter(per_client_hour=5, per_day=0, clock=clock)
    for i in range(10):
        rl.check(f"old-{i}")
    clock.t += HOUR  # an hour since they asked, but not since the last sweep
    for i in range(3):
        rl.check(f"new-{i}")
    assert sorted(rl._clients) == ["new-0", "new-1", "new-2"]


def test_a_client_that_is_still_counted_is_kept():
    clock = Clock()
    rl = RateLimiter(per_client_hour=1, per_day=0, clock=clock)
    assert rl.check("a") is None
    clock.t += HOUR - 1
    rl.check("b")
    clock.t += 2  # the sweep is due, a's question is just over an hour old, b's is not
    rl.check("c")
    assert sorted(rl._clients) == ["b", "c"]
    assert rl.check("b") is not None  # b's limit still holds


def test_refund_gives_back_the_hourly_and_the_daily_slot():
    clock = Clock()
    rl = RateLimiter(per_client_hour=1, per_day=1, clock=clock)
    wait, stamp = rl.admit("a")
    assert wait is None and stamp == clock.t
    assert rl.check("a") is not None and rl.check("b") is not None
    rl.refund("a", stamp)
    assert rl.check("b") is None


def _ask(client, path="/api/ask"):
    r = client.post(path, json={"question": "widgets hum", "verify": False, "agentic": False})
    return r.status_code if path == "/api/ask" else lines(r)[-1]["type"]


@pytest.mark.parametrize("exc,status", [(LLMTransient("x"), 503), (LLMUnavailable("x"), 503), (LLMError("x"), 502)])
def test_failed_question_is_not_counted(client, monkeypatch, exc, status):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    monkeypatch.setattr(settings, "ask_limit_per_day", 1)
    monkeypatch.setattr(main, "_llm", StreamingLLM(fail=exc))
    assert _ask(client) == status
    assert _ask(client, "/api/ask/stream") == "error"
    monkeypatch.setattr(main, "_llm", good_llm())
    assert _ask(client) == 200  # neither failure used the visitor's hour or the server's day
    assert _ask(client) == 429


def test_refused_question_is_counted(client, monkeypatch):
    """A refusal is billed like an answer (Anthropic's refusal docs), so it uses the slot."""
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    monkeypatch.setattr(main, "_llm", StreamingLLM(fail=LLMRefusal("no")))
    assert _ask(client) == 422
    monkeypatch.setattr(main, "_llm", good_llm())
    assert _ask(client) == 429


@pytest.mark.parametrize("path", ["/api/ask", "/api/ask/stream"])
def test_a_reply_that_was_written_but_cut_off_is_counted(client, monkeypatch, path):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    monkeypatch.setattr(main, "_llm", StreamingLLM(fail=LLMIncomplete("cut off")))
    assert _ask(client, path) in (502, "error")
    monkeypatch.setattr(main, "_llm", good_llm())
    assert _ask(client) == 429


class FailsMidAnswer(StreamingLLM):
    """Writes part of the answer, then the connection drops: that output can be billed."""

    def answer(self, question, passages, on_text=None):
        on_text("Widgets ")
        raise LLMTransient("dropped")


def test_streamed_failure_after_the_answer_began_is_counted(client, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    monkeypatch.setattr(main, "_llm", FailsMidAnswer())
    assert _ask(client, "/api/ask/stream") == "error"
    monkeypatch.setattr(main, "_llm", good_llm())
    assert _ask(client) == 429


def test_question_with_a_bad_history_is_not_counted(client, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    turn = {"question": "q", "answer": "a", "passages": ["no-such-chunk#c9"]}
    for path in ("/api/ask", "/api/ask/stream"):
        r = client.post(path, json={"question": "widgets hum", "verify": False, "history": [turn]})
        assert r.status_code in (409, 422), r.status_code
    assert _ask(client) == 200
