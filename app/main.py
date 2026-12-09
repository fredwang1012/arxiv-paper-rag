"""The web app: a JSON API over the reading list and a single static page."""
import json
import secrets
import threading
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import arxiv, pdflocate, stream
from app import corpus as corpus_mod
from app.answer import Answer, ask
from app.config import settings
from app.corpus import Corpus
from app.llm import LLM, AnthropicLLM, LLMError, LLMRefusal, LLMTransient, LLMUnavailable, error_message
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
            _llm = AnthropicLLM()
        return _llm


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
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
    }


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Field locations and messages only: the default body echoes the submitted input."""
    detail = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse({"error": "invalid_request", "detail": detail}, status_code=422)


@app.get("/api/papers")
def papers() -> list[dict]:
    c = get_corpus()
    counts: dict[str, int] = {}
    for ch in c.chunks:
        counts[ch.paper_id] = counts.get(ch.paper_id, 0) + 1
    return [{"id": m.id, "title": m.title, "authors": m.authors, "year": m.year, "chunks": counts.get(m.id, 0)}
            for m in c.metas.values()]


_DEFAULT_PORTS = {"http": ":80", "https": ":443"}


def _origin_key(scheme: str, netloc: str) -> str:
    netloc = netloc.lower()
    default = _DEFAULT_PORTS.get(scheme)
    if default and netloc.endswith(default):
        netloc = netloc[:-len(default)]
    return f"{scheme}://{netloc}"


def guard_ask(request: Request, x_api_token: str | None = Header(default=None)) -> None:
    """Refuse cross-site browser requests, then require the shared token when one is configured."""
    origin = request.headers.get("origin")
    if origin is not None:
        scheme, sep, netloc = origin.partition("://")
        same = sep and _origin_key(scheme.lower(), netloc) == _origin_key(request.url.scheme, request.headers.get("host", ""))
        if not same:
            raise HTTPException(403, "Cross-origin requests are not allowed.")
    if settings.api_token is not None:
        expected = settings.api_token.get_secret_value().encode()
        if x_api_token is None or not secrets.compare_digest(x_api_token.encode(), expected):
            raise HTTPException(401, "A valid X-API-Token header is required.")
    if settings.ask_limit_per_hour or settings.ask_limit_per_day:
        _count(get_limiter(), request, "Too many questions; try again later.")


def _count(limiter: RateLimiter, request: Request, refusal: str) -> None:
    wait = limiter.check(request.client.host if request.client else "unknown")
    if wait is not None:
        raise HTTPException(429, refusal, headers={"Retry-After": str(max(1, int(wait) + 1))})


def guard_pdf(request: Request) -> None:
    """Limit PDF requests per visitor: each one sends megabytes and may rebuild the file with highlights.

    No token here: the citation links are plain links, which cannot send a header, and the papers are public.
    """
    if settings.pdf_limit_per_hour:
        _count(get_pdf_limiter(), request, "Too many PDF requests; try again later.")


@app.post("/api/ask", dependencies=[Depends(guard_ask)])
def ask_endpoint(req: AskRequest) -> dict:
    try:
        agentic = settings.agentic if req.agentic is None else req.agentic
        return answer_json(ask(req.question, get_corpus(), get_llm(), req.k, verify=settings.verify and req.verify,
                               agentic=agentic))
    except LLMUnavailable as e:
        raise HTTPException(503, error_message(e))
    except LLMTransient as e:
        raise HTTPException(503, error_message(e))
    except LLMRefusal as e:
        return JSONResponse({"error": "refused", "detail": error_message(e)}, status_code=422)
    except LLMError as e:
        raise HTTPException(502, error_message(e))


def _wire(event: dict) -> dict:
    """An event as it is sent: an answer in it is written out as /api/ask returns it.

    Called when the event is made, not when it is sent: the claim check later fills in the same Answer object.
    """
    return {**event, "answer": answer_json(event["answer"])} if "answer" in event else event


@app.post("/api/ask/stream", dependencies=[Depends(guard_ask)])
def ask_stream(req: AskRequest) -> StreamingResponse:
    """The same question as /api/ask, answered as a stream of JSON lines (the events of app.stream).

    The reply is 200 once the request is accepted; a model failure after that arrives as the last event, of type
    "error". The last event is otherwise "done", holding the answer as /api/ask returns it.
    """
    corpus, llm = get_corpus(), get_llm()
    agentic = settings.agentic if req.agentic is None else req.agentic

    def run(emit) -> dict:
        return answer_json(ask(req.question, corpus, llm, req.k, verify=settings.verify and req.verify,
                               agentic=agentic, emit=lambda event: emit(_wire(event))))

    lines = (json.dumps(event, ensure_ascii=False) + "\n" for event in stream.events(run))
    # no-store: an answer is not for caches; X-Accel-Buffering: ask a proxy in front not to hold the lines back
    return StreamingResponse(lines, media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _pdf_and_passage(paper_id: str, chunk: str) -> tuple[Path, str]:
    """A listed paper's PDF and the text of one of its chunks ("" when the chunk is not this paper's)."""
    c = get_corpus()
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


@app.get("/")
def index() -> HTMLResponse:
    """The page; its "search in several steps" box starts ticked when AGENTIC is on, as the server's default is."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    if settings.agentic:
        html = html.replace(_AGENTIC_BOX, _AGENTIC_BOX[:-1] + " checked>")
    return HTMLResponse(html)
