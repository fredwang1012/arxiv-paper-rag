"""PaperQA2 on the same PDFs, so the answer eval can compare it with this project on the same questions and metrics.

paper-qa is not a dependency of the app; run the comparison with it added for that run only:

    uv run --with paper-qa==2026.8.12 --with fhlmi==0.46.2 python -m app.evaluate --answers --systems paperqa2

fhlmi is paper-qa's LLM client. It is pinned too because paper-qa 2026.8.12 calls LiteLLMModel.get_router, which
fhlmi 0.47 and later no longer have.

PaperQA2's own agent does the work (paper search over a local index of the PDFs, evidence gathering, answer). Its
answer cites contexts by id; to_answer turns those into numbered passages and [n] markers, so citation precision and
recall, keyword hits and the claim check are computed exactly as for the other systems.
"""
import asyncio
import csv
import json
import logging
import os
import re
import shutil
from pathlib import Path

from app import arxiv
from app.answer import Answer, Citation, make_passage, marker_numbers
from app.chunks import Chunk
from app.config import settings
from app.corpus import Corpus
from app.llm import LLMError
from app.retrieval import Hit

PINS = ("paper-qa==2026.8.12", "fhlmi==0.46.2")
WITH = " ".join(f"--with {pin}" for pin in PINS)  # what to add to `uv run` for the comparison
EMBEDDING = "st-intfloat/multilingual-e5-small"  # the same embedder as this project's hybrid search
_GROUP = re.compile(r"\(([^()]*)\)")


def paper_id_of(doc, known: set[str]) -> str | None:
    """The arXiv id of a PaperQA2 doc, from whichever of its fields carries it."""
    for field in ("docname", "file_location", "dockey", "citation"):
        value = str(getattr(doc, field, "") or "")
        for pid in known:
            if pid in value:
                return pid
    return None


def marker_text(raw_answer: str, numbers: dict[str, int]) -> str:
    """"(pqac-1, pqac-2)" -> "[1, 2]" for the context ids we numbered; other parentheses are left alone."""
    def swap(m: re.Match) -> str:
        found = sorted({n for cid, n in numbers.items() if cid in m.group(1)})
        return f"[{', '.join(map(str, found))}]" if found else m.group(0)
    return _GROUP.sub(swap, raw_answer)


def to_answer(session, corpus: Corpus, texts: dict[str, str] | None = None) -> Answer:
    """A PaperQA2 session as an Answer: its used contexts become passages, numbered in the order first cited.

    texts maps a text's name to its source text. PaperQA2 blanks that text in the session it returns, and the claim
    check needs the paper's own words; a context with neither falls back to PaperQA2's summary of it.
    """
    raw = session.raw_answer or ""
    if not raw:
        return Answer(session.answer or "")
    # has_successful_answer is not consulted: the agent sets it to False for an answer that leaves part of the
    # question open, and that answer still cites its sources. An answer that cites nothing counts as declined.
    used = sorted((c for c in session.contexts if c.id in raw), key=lambda c: raw.find(c.id))
    passages, numbers = [], {}
    for c in used:
        pid = paper_id_of(c.text.doc, set(corpus.metas))
        if pid is None or c.id in numbers:
            continue
        numbers[c.id] = len(passages) + 1
        source = c.text.text or (texts or {}).get(c.text.name) or str(getattr(c, "context", "") or "")
        chunk = Chunk(f"pqa:{c.id}", pid, [c.text.name], source)
        passages.append(make_passage(corpus, numbers[c.id], Hit(chunk, float(c.score))))
    text = marker_text(raw, numbers)
    citations = []
    for p in passages:
        meta = corpus.paper(p.chunk.paper_id)
        # PaperQA2 does not quote: an empty quote is left out of the quote-found rate
        citations.append(Citation(meta.id, meta.title, meta.authors, meta.year, p.section, p.chunk.id, "", False,
                                  p.number))
    marked = marker_numbers(text)
    cited = {c.passage for c in citations}
    return Answer(text, citations, passages, sorted(marked - cited), sorted(cited - marked))


def export_key(environ=os.environ) -> None:
    """Put a key from .env into the environment, where LiteLLM looks for it; a key already there is kept."""
    if settings.anthropic_api_key is not None:
        environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key.get_secret_value())


def share_embedder(pqa_settings) -> None:
    """Make PaperQA2 build each embedder once and reuse it.

    Its settings call embedding_model_factory for every PDF indexed and every query, and each call loads the model
    again; the copies are not released, so memory grows by the size of the model each time.
    """
    factory = pqa_settings.embedding_model_factory
    if hasattr(factory, "built"):
        return
    built: dict[str, object] = {}

    def shared(embedding: str, **kwargs):
        key = json.dumps([embedding, kwargs], sort_keys=True, default=repr)
        if key not in built:
            built[key] = factory(embedding, **kwargs)
        return built[key]

    shared.built = built
    pqa_settings.embedding_model_factory = shared


def _llm_config(name: str) -> dict:
    # no temperature: current Claude models reject sampling parameters, and PaperQA2's default config sends one
    return {"name": name, "model_list": [{"model_name": name, "litellm_params": {"model": name}}]}


def _agent_llm_config(name: str) -> dict:
    """The config for the model that picks PaperQA2's tools.

    Its agent sends tool_choice="required" on every turn, and current Claude models reject a forced tool call.
    LiteLLM drops the parameter, so the model chooses for itself, as it does in this project's agentic mode.
    """
    config = _llm_config(name)
    config["model_list"][0]["litellm_params"]["additional_drop_params"] = ["tool_choice"]
    return config


def stage(corpus: Corpus, root: Path) -> Path:
    """Copy each paper's PDF to <root>/papers/<id>.pdf with a manifest, so PaperQA2 never looks up metadata online."""
    papers = root / "papers"
    papers.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid, meta in corpus.metas.items():
        src = arxiv.paper_dir(pid) / "paper.pdf"
        if not src.is_file():
            continue
        name = pid.replace("/", "_") + ".pdf"
        if not (papers / name).exists():
            shutil.copyfile(src, papers / name)
        # PaperQA2 writes docname and citation itself from these fields: docname is the key, and the citation
        # ends "<journal>, <year>", so the arXiv id is in both and paper_id_of can find it
        rows.append({"file_location": name, "title": meta.title, "key": name.removesuffix(".pdf"),
                     "authors": json.dumps(meta.authors), "year": meta.year, "journal": f"arXiv:{pid}"})
    with (papers / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file_location", "title", "key", "authors", "year", "journal"])
        writer.writeheader()
        writer.writerows(rows)
    return papers


class _AgentErrors(logging.Handler):
    """The exceptions PaperQA2's agent logs and carries on from, by class name."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.names: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.exc_info and record.exc_info[0] is not None:
            self.names.append(record.exc_info[0].__name__)


class PaperQA2:
    def __init__(self, corpus: Corpus, root: Path | None = None):
        try:
            from paperqa import Docs, Settings, agent_query
            from paperqa import settings as pqa_settings
        except ImportError as e:
            raise RuntimeError(f"paper-qa is not installed; run with `uv run {WITH} ...`") from e
        self.corpus, self._query, self._docs = corpus, agent_query, Docs
        export_key()
        share_embedder(pqa_settings)
        root = root or settings.data_dir / "paperqa2"
        papers = stage(corpus, root)
        llm = f"anthropic/{settings.llm_model}"
        self.settings = Settings(
            llm=llm, llm_config=_llm_config(llm), summary_llm=llm, summary_llm_config=_llm_config(llm),
            # to fit in memory: small batches, and one PDF indexed at a time (the index "concurrency" below)
            embedding=EMBEDDING, embedding_config={"batch_size": 8},
            # text only, like this project: the default also parses images and describes them with an OpenAI model
            parsing={"use_doc_details": False, "multimodal": False},
            agent={"agent_llm": llm, "agent_llm_config": _agent_llm_config(llm),
                   "index": {"paper_directory": str(papers), "index_directory": str(root / "index"),
                             "manifest_file": str(papers / "manifest.csv"), "concurrency": 1}},
        )

    def ask(self, question: str) -> Answer:
        # When its agent raises, PaperQA2 logs the exception, answers from whatever it has ("I cannot answer") and
        # reports the run as "unsure". That is an error here, not a declined answer, so watch its log for it.
        log, errors = logging.getLogger("paperqa.agents.main"), _AgentErrors()
        log.addHandler(errors)
        try:
            docs = self._docs()  # PaperQA2 adds the texts it reads to this, and they stay whole there
            response = asyncio.run(self._query(question, self.settings, docs=docs))
        except Exception as e:  # PaperQA2 and LiteLLM raise their own types; record the class, not the payload
            raise LLMError(f"PaperQA2 failed ({type(e).__name__})") from e
        finally:
            log.removeHandler(errors)
        if errors.names or str(getattr(response.status, "value", response.status)) == "fail":
            raise LLMError(f"PaperQA2 failed (its agent run failed: {', '.join(errors.names) or 'no cause logged'})")
        return to_answer(response.session, self.corpus, {t.name: t.text for t in docs.texts})
