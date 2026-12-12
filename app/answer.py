"""Ask a question: search, number the passages, call the LLM, map its citations back to papers and sections, and
optionally check that each cited passage supports the sentence that cites it."""
import logging
import re
from dataclasses import dataclass, field
from typing import Callable

from app import agent, arxiv, pdflocate
from app.config import settings
from app.corpus import Corpus
from app.chunks import Chunk
from app.llm import LLM, ClaimCheck, LLMError, Passage, RawAnswer, RawVerification, Turn, error_message
from app.retrieval import Hit

# [1], [1, 2], [1-3] (hyphen or en dash)
_MARKER = re.compile(r"\[\s*(\d+(?:\s*[,–-]\s*\d+)*)\s*\]")
_MAX_RANGE = 50  # a marker like [1-99999] must not expand into a huge set
NOTHING_FOUND = "I couldn't find anything about that in the reading list."
NO_PAPERS = "No papers indexed yet — run `python -m app.cli fetch` then `index`."
_PARTICLES = {"de", "van", "von", "di", "da", "le"}
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")
# a sentence ends at . ! or ? before whitespace and a capital, digit or opening mark; always after a marker and a
# full stop ("... [2]. next"); and after a trailing marker before a capital ("... stops. [1] Then")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'*\-•<])|(?<=\][.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+")
# A full stop that ends an abbreviation, not a sentence: "Fig. 3 shows", "Smith et al. (2020) report", "e.g. LSTMs".
# Its "." is hidden while the text is split, so the claim keeps its subject. "No." only before a number: "No. The
# paper says" ends a sentence.
_ABBREVIATION = re.compile(r"\b(?:[Ff]igs?|[Ee]qs?|[Ss]ecs?|[Tt]abs?|[Rr]efs?|al|vs|cf|e\.g|i\.e)\.(?=\s)"
                           r"|\bNos?\.(?=\s+\d)")
_HIDDEN_STOP = "\x00"
_ONLY_MARKERS = re.compile(r"^(?:\s*\[[\d\s,–-]+\]\s*[.,;:]?)+$")
MAX_CHECKS = 40  # claim-passage pairs per answer: bounds the cost of the check
UNCHECKED = "unchecked"
log = logging.getLogger(__name__)


@dataclass
class Citation:
    paper_id: str
    title: str
    authors: list[str]
    year: int
    section: str
    chunk_id: str
    quote: str
    quote_found: bool
    passage: int  # the 1-based passage number it came from
    pdf_page: int | None = None  # 1-based page of the paper's PDF holding the quote (or the passage), if found


@dataclass
class Reference:
    """A distinct (paper, section) that was cited, with every passage number that points at it."""
    paper_id: str
    title: str
    authors: list[str]
    year: int
    section: str
    passages: list[int]


@dataclass
class Support:
    """Whether one cited passage supports the sentence that cites it."""
    claim: str
    passage: int
    verdict: str  # supported, partial, unsupported, or unchecked when the check gave no verdict for this pair
    reason: str = ""


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    # [n] markers in the text whose n is out of range or was never cited; they stay in the text
    unresolved_markers: list[int] = field(default_factory=list)
    # passage numbers that were cited but never appear as a marker in the text
    unmarked_citations: list[int] = field(default_factory=list)
    # one entry per (sentence, passage it marks), in text order; empty when the check was not run
    support: list[Support] = field(default_factory=list)
    verify_error: str | None = None  # why the check failed; the answer itself is still good
    # follow-up searches the model ran (agentic retrieval only), "<paper id>: <query>" when limited to one paper
    searches: list[str] = field(default_factory=list)
    # chunk ids of the passages first shown in this turn, in number order: what a follow-up sends back as history
    new_passages: list[str] = field(default_factory=list)
    standalone: str | None = None  # a follow-up question as it was rewritten for the search

    def references(self) -> list[Reference]:
        """One entry per distinct (paper, section), in the order first cited."""
        out: dict[tuple[str, str], Reference] = {}
        for c in self.citations:
            ref = out.setdefault((c.paper_id, c.section),
                                 Reference(c.paper_id, c.title, c.authors, c.year, c.section, []))
            if c.passage not in ref.passages:
                ref.passages.append(c.passage)
        return list(out.values())


def _normalise(text: str) -> str:
    return _EDGE_PUNCT.sub("", " ".join(text.lower().split()))


def quote_in(quote: str, text: str) -> bool:
    q = _normalise(quote)
    return bool(q) and q in _normalise(text)


def surname(name: str) -> str:
    """Last word of a name, with lower-case particles kept: "Nando de Freitas" -> "de Freitas"."""
    words = name.split()
    if not words:
        return ""
    i = len(words) - 1
    while i > 0 and words[i - 1].lower() in _PARTICLES:
        i -= 1
    return " ".join(words[i:])


def _surname(authors: list[str]) -> str:
    return surname(authors[0]) or "Unknown" if authors else "Unknown"


def marker_numbers(text: str) -> set[int]:
    """Every passage number the text points at with [n], [n, m] or [n-m]."""
    out: set[int] = set()
    for body in _MARKER.findall(text):
        for part in body.split(","):
            ends = [int(x) for x in re.split(r"[–-]", part) if x.strip()]
            if len(ends) == 2 and 0 <= ends[1] - ends[0] <= _MAX_RANGE:
                out.update(range(ends[0], ends[1] + 1))
            else:
                out.update(ends)
    return out


def split_claims(text: str, n_passages: int) -> list[ClaimCheck]:
    """Sentences (or lines) of the answer that mark at least one existing passage, with the passages they mark."""
    hidden = _ABBREVIATION.sub(lambda m: m.group(0)[:-1] + _HIDDEN_STOP, text.replace(_HIDDEN_STOP, ""))
    parts = [x.strip().replace(_HIDDEN_STOP, ".") for x in _SENTENCE_END.split(hidden) if x and x.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ONLY_MARKERS.match(part):  # "... stops. [1]": the marker belongs to the sentence before
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    claims = []
    for part in merged:
        nums = sorted(n for n in marker_numbers(part) if 1 <= n <= n_passages)
        if nums:
            claims.append(ClaimCheck(len(claims) + 1, part, nums))
    return claims


def _limit(claims: list[ClaimCheck], budget: int) -> list[ClaimCheck]:
    out = []
    for c in claims:
        if budget <= 0:
            break
        out.append(ClaimCheck(c.number, c.text, c.passages[:budget]))
        budget -= len(out[-1].passages)
    return out


def map_support(claims: list[ClaimCheck], raw: RawVerification) -> list[Support]:
    """One Support per (claim, passage) asked about; a missing or out-of-range verdict leaves the pair unchecked."""
    got = {(v.claim, v.passage): v for v in raw.verdicts}
    out = []
    for c in claims:
        for n in c.passages:
            v = got.get((c.number, n))
            out.append(Support(c.text, n, v.verdict, v.reason) if v else Support(c.text, n, UNCHECKED))
    return out


def check_support(answer: Answer, llm: LLM) -> None:
    """Fill answer.support; an LLM failure is recorded in answer.verify_error rather than raised."""
    claims = _limit(split_claims(answer.text, len(answer.passages)), MAX_CHECKS)
    if not claims:
        return
    try:
        raw = llm.verify(claims, answer.passages)
    except LLMError as e:
        answer.verify_error = error_message(e)
        return
    answer.support = map_support(claims, raw)


def passage_of(corpus: Corpus, n: int, chunk: Chunk) -> Passage:
    meta = corpus.paper(chunk.paper_id)
    return Passage(n, chunk, meta.title, _surname(meta.authors), meta.year, " > ".join(chunk.section_path))


def make_passage(corpus: Corpus, n: int, hit: Hit) -> Passage:
    return passage_of(corpus, n, hit.chunk)


# What a conversation may carry into its next question. The web app counts a question once in its spend limits
# whatever history comes with it, and the history is the client's word for what was said, so its size is capped.
HISTORY_TURNS, HISTORY_PASSAGES, HISTORY_ANSWER_CHARS = 8, 120, 40000
TURN_PASSAGES = 20  # the most new passages one turn shows (k, or the agentic search's pool of 16)


def conversation_full(history: list[Turn]) -> bool:
    """Whether another question would not fit. A full conversation is ended, never trimmed from the front: its
    answers cite passages by numbers that count from the first turn."""
    passages = sum(len(turn.passages) for turn in history)
    return len(history) >= HISTORY_TURNS or passages > HISTORY_PASSAGES - TURN_PASSAGES


class HistoryGone(Exception):
    """A conversation refers to a passage the corpus no longer holds (its paper was removed or indexed again)."""


def history_turns(corpus: Corpus, rows: list[dict]) -> list[Turn]:
    """The earlier turns of a conversation, rebuilt from what a client sends back: each turn's question, its answer
    text and the chunk ids of the passages first shown with it (an answer's new_passages). Numbers run on from
    turn to turn, as they did when the answers were written, so the [n] in an old answer still points at its passage.
    """
    chunks = {c.id: c for c in corpus.chunks}
    turns: list[Turn] = []
    seen: set[str] = set()
    for row in rows:
        passages = []
        for chunk_id in row["passages"]:
            if chunk_id in seen:
                raise ValueError("a passage is listed twice in the history")
            if chunk_id not in chunks:
                raise HistoryGone(chunk_id)
            seen.add(chunk_id)
            passages.append(passage_of(corpus, len(seen), chunks[chunk_id]))
        if not row["question"].strip() or not row["answer"].strip():
            raise ValueError("a turn of the history has an empty question or answer")
        turns.append(Turn(row["question"], row["answer"], passages))
    return turns


def build_passages(question: str, corpus: Corpus, k: int) -> list[Passage]:
    return [make_passage(corpus, n, hit) for n, hit in enumerate(corpus.search(question, k), start=1)]


def pdf_page(paper_id: str, quote: str, passage: str) -> int | None:
    """Where the citation is in the downloaded PDF; None when there is no PDF, no match, or the PDF cannot be read."""
    try:
        loc = pdflocate.locate(arxiv.paper_dir(paper_id) / "paper.pdf", quote, passage)
    except Exception as e:  # a damaged PDF must not cost the answer
        log.warning("could not search the PDF of %s (%s)", paper_id, type(e).__name__)
        return None
    return loc.page if loc else None


def map_citations(raw: RawAnswer, passages: list[Passage], corpus: Corpus) -> list[Citation]:
    out = []
    for rc in raw.citations:
        if not 1 <= rc.passage <= len(passages):
            continue
        p = passages[rc.passage - 1]
        meta = corpus.paper(p.chunk.paper_id)
        out.append(Citation(meta.id, meta.title, meta.authors, meta.year, p.section, p.chunk.id, rc.quote,
                            quote_in(rc.quote, p.chunk.text), rc.passage, pdf_page(meta.id, rc.quote, p.chunk.text)))
    return out


def _standalone(question: str, history: list[Turn], llm: LLM) -> str | None:
    """The follow-up rewritten for the search, or None when that call failed (the question is then used as it is)."""
    try:
        return llm.standalone(history, question)
    except LLMError as e:
        log.warning("could not rewrite the follow-up question (%s); searching with it as asked", type(e).__name__)
        return None


def ask(question: str, corpus: Corpus, llm: LLM, k: int = 8, verify: bool = False, agentic: bool = False,
        emit: Callable[[dict], None] | None = None, history: list[Turn] | None = None) -> Answer:
    """With agentic, the model may run follow-up searches before answering; the first k passages are the same.

    With emit, each step is reported as it happens (the events are listed in app.stream) and the answer text is
    passed on while the model writes it. The "answer" event carries the returned object before its claim check.

    With history (history_turns), the question continues a conversation. It is rewritten to stand alone and the
    search runs on that; the model gets the earlier turns with their passages, and the passages found now that those
    did not show, numbered on from them. The answer's passages are all of them, so an old number can be cited.
    """
    say = emit or (lambda event: None)
    if not corpus.chunks:
        return Answer(NO_PAPERS)
    history = history or []
    shown = [p for turn in history for p in turn.passages]
    standalone = None
    if history:
        say({"type": "stage", "stage": "rewrite"})
        standalone = _standalone(question, history, llm)
        if standalone:
            say({"type": "rewrite", "question": standalone})
    search_for = standalone or question
    searches: list[str] = []
    if agentic:
        say({"type": "stage", "stage": "search"})
        passages, searches = agent.gather(search_for, corpus, llm, k, settings.agent_rounds,
                                          lambda n, hit: make_passage(corpus, n, hit),
                                          lambda query: say({"type": "search", "query": query}), known=shown)
    else:
        pool = agent.Pool(corpus, lambda n, hit: make_passage(corpus, n, hit), known=shown)
        pool.add(corpus.search(search_for, k))
        passages = pool.passages
    if not passages:
        return Answer(NOTHING_FOUND, searches=searches, standalone=standalone)
    new = passages[len(shown):]
    say({"type": "stage", "stage": "answer", "passages": len(passages)})
    extra: dict = {"history": history} if history else {}  # a first question calls the model as it always has
    if emit:
        extra["on_text"] = lambda text: emit({"type": "text", "text": text})
    raw = llm.answer(question, new, **extra)
    citations = map_citations(raw, passages, corpus)
    cited = {c.passage for c in citations}
    marked = marker_numbers(raw.answer)
    answer = Answer(raw.answer, citations, passages, sorted(marked - cited), sorted(cited - marked), searches=searches,
                    new_passages=[p.chunk.id for p in new], standalone=standalone)
    say({"type": "answer", "answer": answer})
    if verify:
        say({"type": "stage", "stage": "check"})
        check_support(answer, llm)
    return answer
