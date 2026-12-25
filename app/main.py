"""The web app: a JSON API over the papers (asking, adding from arXiv, removing) and a single static page."""
import json
import secrets
import threading
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import arxiv, digest, library, pdflocate, stream
from app import corpus as corpus_mod
from app.answer import (HISTORY_ANSWER_CHARS, HISTORY_PASSAGES, HISTORY_TURNS, TURN_PASSAGES, Answer, HistoryGone,
                        ask, history_turns)
from app.config import settings
from app.corpus import Corpus
from app.llm import LLM, AnthropicLLM, LLMError, LLMIncomplete, LLMRefusal, LLMTransient, LLMUnavailable, error_message
from app.ratelimit import RateLimiter

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="arxiv-paper-rag")


class _SettingsHosts(TrustedHostMiddleware):
    """TrustedHostMiddleware whose allowed hosts follow settings.allowed_hosts at request time, not import time."""

    def __init__(self, app, **kwargs) -> None:
        super().__init__(app, allowed_hosts=settings.allowed_hosts, **kwargs)
        self._hosts = tuple(settings.allowed_hosts)

    async def __call__(self, scope, receive, send) -> None:
        if tuple(settings.allowed_hosts) != self._hosts:
            self.__init__(self.app, www_redirect=self.www_redirect)
        await super().__call__(scope, receive, send)


# a DNS-rebinding page reaches this server under its own hostname; refuse any Host that is not listed
app.add_middleware(_SettingsHosts)
_lock = threading.Lock()
_arxiv = threading.Lock()  # one conversation with arXiv at a time: its requests are spaced, and adds change the papers
_corpus: Corpus | None = None
_llm: LLM | None = None
_limiter: RateLimiter | None = None
_pdf_limiter: RateLimiter | None = None
# Highlighted copies being built at once: each holds a whole PDF in memory twice (the document and its new bytes).
# A request that cannot get a slot within RENDER_WAIT_S is served the plain file instead.
RENDER_SLOTS, RENDER_WAIT_S = 2, 2.0
_render = threading.BoundedSemaphore(RENDER_SLOTS)


def get_limiter() -> RateLimiter:
    """Rebuilt when the limits change (tests and settings reloads), keeping counts otherwise."""
    global _limiter
    with _lock:
        limits = (settings.ask_limit_per_hour, settings.ask_limit_per_day)
        if _limiter is None or (_limiter.per_client_hour, _limiter.per_day) != limits:
            _limiter = RateLimiter(*limits)
        return _limiter


def get_pdf_limiter() -> RateLimiter:
    """PDF requests per client per hour, counted apart from questions; rebuilt when the limit changes."""
    global _pdf_limiter
    with _lock:
        if _pdf_limiter is None or _pdf_limiter.per_client_hour != settings.pdf_limit_per_hour:
            _pdf_limiter = RateLimiter(settings.pdf_limit_per_hour, 0)
        return _pdf_limiter


def get_corpus() -> Corpus:
    """Built on first use, once, even when requests arrive together; rebuilt while it is empty (papers fetched since)."""
    global _corpus
    with _lock:
        if _corpus is None or not _corpus.chunks:
            _corpus = corpus_mod.build()
        return _corpus


def get_llm() -> LLM:
    global _llm
    with _lock:
        if _llm is None:
            _llm = AnthropicLLM(cache_answers=settings.prompt_cache)  # a visitor may ask a follow-up
        return _llm


def _forget_corpus() -> None:
    """The papers on disk changed: the next request builds the corpus again."""
    global _corpus
    with _lock:
        _corpus = None


class AddRequest(BaseModel):
    id: str = Field(min_length=1, max_length=200)  # an arXiv id or an arxiv.org link


class HistoryTurn(BaseModel):
    """An earlier turn of the conversation, as its answer came back."""
    question: str = Field(min_length=1, max_length=1000)
    answer: str = Field(min_length=1, max_length=20000)  # the answer's text
    passages: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=TURN_PASSAGES)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=HISTORY_TURNS)  # earlier turns, oldest first

    @model_validator(mode="after")
    def _history_fits(self) -> "AskRequest":
        if sum(len(turn.passages) for turn in self.history) > HISTORY_PASSAGES:
            raise ValueError(f"the history holds more than {HISTORY_PASSAGES} passages; start a new conversation")
        if sum(len(turn.answer) for turn in self.history) > HISTORY_ANSWER_CHARS:
            raise ValueError(f"the history's answers are longer than {HISTORY_ANSWER_CHARS} characters in all; "
                             "start a new conversation")
        return self
    k: int = Field(default=8, ge=1, le=20)
    verify: bool = True  # also check each citation supports its sentence (a second model call; off when VERIFY=false)
    agentic: bool | None = None  # follow-up searches before answering; None uses the AGENTIC setting


def answer_json(a: Answer) -> dict:
    return {
        "text": a.text,
        "references": [r.__dict__ for r in a.references()],
        "citations": [c.__dict__ for c in a.citations],
        "unresolved_markers": a.unresolved_markers,
        "unmarked_citations": a.unmarked_citations,
        "support": [s.__dict__ for s in a.support],
        "verify_error": a.verify_error,
        "searches": a.searches,
        "passages": a.new_passages,
        "standalone": a.standalone,
    }


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Field locations and messages only: the default body echoes the submitted input."""
    detail = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse({"error": "invalid_request", "detail": detail}, status_code=422)


def _paper_rows(c: Corpus) -> list[dict]:
    """The papers as the API lists them; listed marks the reading list's own, which cannot be removed."""
    counts: dict[str, int] = {}
    for ch in c.chunks:
        counts[ch.paper_id] = counts.get(ch.paper_id, 0) + 1
    fixed = library.listed()
    return [{"id": m.id, "title": m.title, "authors": m.authors, "year": m.year, "chunks": counts.get(m.id, 0),
             "listed": m.id in fixed} for m in c.metas.values()]


_DEFAULT_PORTS = {"http": ":80", "https": ":443"}


def _origin_key(scheme: str, netloc: str) -> str:
    netloc = netloc.lower()
    default = _DEFAULT_PORTS.get(scheme)
    if default and netloc.endswith(default):
        netloc = netloc[:-len(default)]
    return f"{scheme}://{netloc}"


def guard_ask(request: Request, x_api_token: str | None = Header(default=None)) -> None:
    """guard_site, then the limit on questions."""
    guard_site(request, x_api_token)
    if settings.ask_limit_per_hour or settings.ask_limit_per_day:
        limiter = get_limiter()
        stamp = _count(limiter, request, "Too many questions; try again later.")
        request.state.question = (limiter, _client(request), stamp)


def _refund_question(request: Request) -> None:
    """The question failed before the model wrote any of the answer: it does not use up the visitor's limits.

    Not for a refusal, an unusable reply or a failure after the answer began, which can be billed.
    """
    limiter, client, stamp = getattr(request.state, "question", (None, None, None))
    request.state.question = (None, None, None)  # once only
    if limiter is not None:
        limiter.refund(client, stamp)


# Sec-Fetch-Site values a browser sends for this server's own page (same-origin) and for a typed URL or a bookmark
# (none). A link, <img> or <script> on another site sends cross-site (or same-site, from another port or subdomain).
_OWN_FETCH_SITES = {"same-origin", "none"}


def refuse_cross_site(request: Request) -> None:
    """403 for a browser request made by another site's page. Needs no token, so plain links (PDFs) can use it.

    A browser sends Origin with every cross-site POST, but not with a cross-site GET (an <img>, a link, a navigation);
    it does send Sec-Fetch-Site on both. A request with neither header (curl, the CLI, tests, old browsers) passes.
    """
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None and fetch_site.strip().lower() not in _OWN_FETCH_SITES:
        raise HTTPException(403, "Cross-origin requests are not allowed.")
    origin = request.headers.get("origin")
    if origin is not None:
        scheme, sep, netloc = origin.partition("://")
        same = sep and _origin_key(scheme.lower(), netloc) == _origin_key(request.url.scheme, request.headers.get("host", ""))
        if not same:
            raise HTTPException(403, "Cross-origin requests are not allowed.")


def guard_site(request: Request, x_api_token: str | None = Header(default=None)) -> None:
    """Refuse cross-site browser requests, then require the shared token when one is configured."""
    refuse_cross_site(request)
    if settings.api_token is not None:
        expected = settings.api_token.get_secret_value().encode()
        if x_api_token is None or not secrets.compare_digest(x_api_token.encode(), expected):
            raise HTTPException(401, "A valid X-API-Token header is required.")


def guard_library(request: Request, x_api_token: str | None = Header(default=None)) -> None:
    """guard_site, then the switch for changing the papers from the web app. Not counted as a question."""
    guard_site(request, x_api_token)
    if not settings.add_papers:
        raise HTTPException(403, "Adding and removing papers is switched off on this server (ADD_PAPERS=false).")


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _count(limiter: RateLimiter, request: Request, refusal: str) -> float:
    """Record one request and return its stamp, or refuse it with 429 when a limit is reached."""
    wait, stamp = limiter.admit(_client(request))
    if wait is not None:
        raise HTTPException(429, refusal, headers={"Retry-After": str(max(1, int(wait) + 1))})
    return stamp


def guard_pdf(request: Request) -> None:
    """Limit PDF requests per visitor: each one sends megabytes and may rebuild the file with highlights.

    No token here: the citation links are plain links, which cannot send a header, and the papers are public. Another
    site's links are refused first, so they cannot use up a visitor's PDF budget.
    """
    refuse_cross_site(request)
    if settings.pdf_limit_per_hour:
        _count(get_pdf_limiter(), request, "Too many PDF requests; try again later.")


@app.get("/api/papers", dependencies=[Depends(refuse_cross_site)])
def papers() -> list[dict]:
    return _paper_rows(get_corpus())


def _history(req: AskRequest, corpus: Corpus) -> list:
    try:
        return history_turns(corpus, [turn.model_dump() for turn in req.history])
    except HistoryGone:
        raise HTTPException(409, "This conversation cites a passage that is no longer in the library (a paper was "
                                 "removed or indexed again). Start a new conversation.")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/ask", dependencies=[Depends(guard_ask)])
def ask_endpoint(req: AskRequest, request: Request) -> dict:
    corpus = get_corpus()
    try:
        history = _history(req, corpus)
    except HTTPException:
        _refund_question(request)
        raise
    try:
        agentic = settings.agentic if req.agentic is None else req.agentic
        return answer_json(ask(req.question, corpus, get_llm(), req.k, verify=settings.verify and req.verify,
                               agentic=agentic, history=history))
    except LLMRefusal as e:  # billed like an answer: still counted
        return JSONResponse({"error": "refused", "detail": error_message(e)}, status_code=422)
    except LLMError as e:
        if not isinstance(e, LLMIncomplete):  # billed too
            _refund_question(request)
        status = 503 if isinstance(e, (LLMUnavailable, LLMTransient)) else 502
        raise HTTPException(status, error_message(e))


def _arxiv_failure(e: Exception) -> HTTPException:
    """arXiv's side of a failed search or add, as a reply."""
    if isinstance(e, library.UnknownPaper):
        return HTTPException(404, str(e))
    if isinstance(e, ValueError):
        return HTTPException(422, str(e))
    return HTTPException(503, library.fetch_failure(e))


@app.post("/api/papers", dependencies=[Depends(guard_library)])
def add_paper(req: AddRequest, response: Response) -> dict:
    """Download a paper from arXiv by id or link and index it: 201 when it is new, 200 when it was already there."""
    try:
        paper_id = library.normalize_id(req.id)
        with _arxiv:
            have = library.downloaded()
            if paper_id not in have and len(have) >= settings.max_papers:
                raise HTTPException(409, f"This server holds {len(have)} papers, its limit (MAX_PAPERS). "
                                         "Remove one first.")
            meta, added = library.add(paper_id)
            if added:
                _forget_corpus()
    except (library.UnknownPaper, ValueError, *library.FETCH_ERRORS) as e:
        raise _arxiv_failure(e)
    row = next((r for r in _paper_rows(get_corpus()) if r["id"] == meta.id), None)
    if row is None:  # downloaded, but its details could not be read back
        raise HTTPException(502, f"{meta.id} was downloaded but could not be indexed.")
    response.status_code = 201 if added else 200
    return {**row, "added": added}


def _from_path(paper_id: str) -> str:
    """A paper id as a URL path holds it: an old-style id's slash is written as an underscore (cs_0112017).

    A slash, even encoded, would split the path, and no arXiv id has an underscore of its own.
    """
    return paper_id.replace("_", "/")


@app.delete("/api/papers/{paper_id}", dependencies=[Depends(guard_library)])
def remove_paper(paper_id: str) -> dict:
    """Delete a paper that was added; the reading list's own papers stay (409)."""
    try:
        with _arxiv:
            meta = library.remove(_from_path(paper_id))
            _forget_corpus()
    except library.OnReadingList as e:
        raise HTTPException(409, str(e))
    except library.UnknownPaper as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"removed": meta.id}


_Short = Annotated[str, Field(max_length=100)]


class DigestRequest(BaseModel):
    """What to make a digest for; left out, the server's own choice (DIGEST_CATEGORIES, DIGEST_KEYWORDS)."""
    categories: list[_Short] | None = Field(default=None, max_length=digest.MAX_CATEGORIES)
    keywords: list[_Short] | None = Field(default=None, max_length=digest.MAX_KEYWORDS)


def _digest_json(made: dict | None) -> dict | None:
    """A digest with each paper marked as held by this server or not (which changes after it was saved)."""
    if made is None:
        return None
    have = library.downloaded()
    return {**made, "papers": [{**p, "added": p["id"] in have} for p in made["papers"]]}


@app.get("/api/digest", dependencies=[Depends(refuse_cross_site)])
def saved_digest() -> dict:
    """The last digest made (null when there is none), and the choice a new one would be made for. Asks arXiv
    nothing."""
    try:
        categories, keywords = digest.chosen()
    except ValueError:
        categories, keywords = [], []
    return {"digest": _digest_json(digest.latest()), "categories": categories, "keywords": keywords}


@app.post("/api/digest", dependencies=[Depends(guard_library)])
def make_digest(req: DigestRequest) -> dict:
    """Ask arXiv for the papers newly submitted to the chosen categories and save them as today's digest."""
    try:
        with _arxiv:
            made = digest.make(req.categories, req.keywords)
    except (ValueError, *library.FETCH_ERRORS) as e:
        raise _arxiv_failure(e)
    return {"digest": _digest_json(made)}


def _found(m: arxiv.PaperMeta, have: set[str]) -> dict:
    return {"id": m.id, "title": m.title, "authors": m.authors, "year": m.year, "category": m.primary_category,
            "abstract": m.abstract, "added": m.id in have}


@app.get("/api/arxiv/search", dependencies=[Depends(guard_library)])
def arxiv_search(q: str = Query(min_length=1, max_length=300), start: int = Query(default=0, ge=0, le=1000),
                 newest: bool = False) -> dict:
    """Search arXiv by title, keywords or its own query syntax; an arXiv id or link finds that one paper.

    added marks the papers this server already holds. next is the start of the following page, or null.
    """
    try:
        with _arxiv:
            try:
                found, total = arxiv.fetch_meta([library.normalize_id(q)]), 1
            except ValueError:  # not an id, or one arXiv does not know (which then matches nothing as words either)
                found, total = arxiv.search(q, start, arxiv.SEARCH_LIMIT, newest)
    except (ValueError, *library.FETCH_ERRORS) as e:
        raise _arxiv_failure(e)
    have = library.downloaded()
    following = start + arxiv.SEARCH_LIMIT
    return {"total": total, "start": start, "next": following if following < total else None,
            "results": [_found(m, have) for m in found]}


def _wire(event: dict) -> dict:
    """An event as it is sent: an answer in it is written out as /api/ask returns it.

    Called when the event is made, not when it is sent: the claim check later fills in the same Answer object.
    """
    return {**event, "answer": answer_json(event["answer"])} if "answer" in event else event


@app.post("/api/ask/stream", dependencies=[Depends(guard_ask)])
def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
    """The same question as /api/ask, answered as a stream of JSON lines (the events of app.stream).

    The reply is 200 once the request is accepted; a model failure after that arrives as the last event, of type
    "error". The last event is otherwise "done", holding the answer as /api/ask returns it.
    """
    corpus, llm = get_corpus(), get_llm()
    try:
        history = _history(req, corpus)
    except HTTPException:
        _refund_question(request)
        raise
    agentic = settings.agentic if req.agentic is None else req.agentic
    began = threading.Event()  # the model has started writing the answer

    def on_event(emit, event: dict) -> None:
        if event["type"] == "text":
            began.set()
        emit(_wire(event))

    def run(emit) -> dict:
        try:
            return answer_json(ask(req.question, corpus, llm, req.k, verify=settings.verify and req.verify,
                                   agentic=agentic, emit=lambda event: on_event(emit, event), history=history))
        except (LLMRefusal, LLMIncomplete):  # billed: still counted
            raise
        except LLMError:
            if not began.is_set():
                _refund_question(request)
            raise

    lines = (json.dumps(event, ensure_ascii=False) + "\n" for event in stream.events(run))
    # no-store: an answer is not for caches; X-Accel-Buffering: ask a proxy in front not to hold the lines back
    return StreamingResponse(lines, media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _pdf_and_passage(paper_id: str, chunk: str) -> tuple[Path, str]:
    """A listed paper's PDF and the text of one of its chunks ("" when the chunk is not this paper's)."""
    c, paper_id = get_corpus(), _from_path(paper_id)
    if paper_id not in c.metas:  # only listed papers: the id never reaches the file system unchecked
        raise HTTPException(404, "No such paper.")
    pdf = arxiv.paper_dir(paper_id) / "paper.pdf"
    if not pdf.is_file():
        raise HTTPException(404, "This paper's PDF has not been downloaded.")
    return pdf, next((ch.text for ch in c.chunks if ch.id == chunk and ch.paper_id == paper_id), "")


@app.get("/api/papers/{paper_id}/pdf", dependencies=[Depends(guard_pdf)])
def paper_pdf(paper_id: str, quote: str = Query(default="", max_length=1000),
              chunk: str = Query(default="", max_length=100)) -> Response:
    """The paper's PDF, with the quote (or the cited chunk's text) highlighted when it can be found.

    The plain file is streamed from disk. Highlighting is skipped while RENDER_SLOTS other requests are doing it.
    """
    pdf, passage = _pdf_and_passage(paper_id, chunk)
    headers = {"Content-Disposition": f'inline; filename="{paper_id.replace("/", "_")}.pdf"',
               "X-Content-Type-Options": "nosniff",
               "Cache-Control": "private, max-age=3600"}  # the same citation reopened costs nothing
    if (quote or passage) and _render.acquire(timeout=RENDER_WAIT_S):
        try:
            loc = pdflocate.locate(pdf, quote, passage)
            if loc:
                return Response(pdflocate.highlighted(pdf, loc), media_type="application/pdf", headers=headers)
        except Exception:  # an unreadable PDF: serve it as it is and let the viewer cope
            pass
        finally:
            _render.release()
    return FileResponse(pdf, media_type="application/pdf", headers=headers)


@app.get("/api/papers/{paper_id}/locate", dependencies=[Depends(guard_pdf)])
def paper_locate(paper_id: str, quote: str = Query(default="", max_length=1000),
                 chunk: str = Query(default="", max_length=100)) -> dict:
    """Where the quote (or the cited chunk's text) is in the paper's PDF, for a viewer that draws its own highlight.

    page is 1-based. rects holds one [x0, y0, x1, y1] per line of matched text, in PDF points from the page's top-left
    corner; page_width and page_height are in the same unit. matched lists the strings that were found. page is null
    when nothing was found. Reading a PDF shares the render slots, so a busy server answers 503.
    """
    pdf, passage = _pdf_and_passage(paper_id, chunk)
    loc = None
    if quote or passage:
        if not _render.acquire(timeout=RENDER_WAIT_S):
            raise HTTPException(503, "Busy; try again shortly.", headers={"Retry-After": "1"})
        try:
            loc = pdflocate.locate(pdf, quote, passage)
        except Exception:  # an unreadable PDF has no locations
            pass
        finally:
            _render.release()
    if loc is None:
        return {"page": None, "page_width": None, "page_height": None, "rects": [], "matched": []}
    return {"page": loc.page, "page_width": round(loc.size[0], 2), "page_height": round(loc.size[1], 2),
            "rects": [[round(v, 2) for v in rect] for rect in loc.rects], "matched": loc.needles}


_AGENTIC_BOX = '<input id="agentic" type="checkbox">'
_ADD_FORM = '<form id="add">'
_DIGEST = '<div id="digest">'


@app.get("/")
def index() -> HTMLResponse:
    """The page; its "search in several steps" box starts ticked when AGENTIC is on, as the server's default is."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    if settings.agentic:
        html = html.replace(_AGENTIC_BOX, _AGENTIC_BOX[:-1] + " checked>")
    if not settings.add_papers:
        html = html.replace(_ADD_FORM, _ADD_FORM[:-1] + " hidden>").replace(_DIGEST, _DIGEST[:-1] + " hidden>")
    return HTMLResponse(html)
