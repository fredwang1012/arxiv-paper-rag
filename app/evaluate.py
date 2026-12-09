"""Score retrieval, and optionally cited answers, against the labelled questions in eval/questions.jsonl.

    python -m app.evaluate [--k 1 3 5 8] [--answers [--systems plain agentic paperqa2] [--yes] [--no-verify]]
                           [--source latex|pdf] [--json out.json] [--questions path]

--source pdf runs the same eval on chunks cut from the page text of the PDFs, to measure what parsing the LaTeX buys.
Retrieval metrics need no LLM. --answers asks each system every question (plain: one call; agentic: up to
AGENT_ROUNDS + 1; paperqa2: its own agent), plus one call to grade the citations unless --no-verify is given, and
needs an API key.
"""
import argparse
import importlib.util
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from app import corpus as corpus_mod
from app import paperqa2, pdflocate  # the adapter itself imports paper-qa only when it is used
from app.answer import Answer, ask, check_support
from app.chunks import Chunk, search_text
from app.config import ROOT, settings
from app.llm import LLM, AnthropicLLM, LLMError, LLMUnavailable
from app.reranker import get_reranker
from app.retrieval import Hit, Index

QUESTIONS = ROOT / "eval" / "questions.jsonl"
DEFAULT_KS = [1, 3, 5, 8]
ANSWER_K = 8  # passages per answer, as in ask()
SOURCES = ("latex", "pdf")  # what the chunks are cut from: the LaTeX (the PDF only without it), or the PDF pages
# US dollars per million input and output tokens, from Anthropic's price list (December 2026); no prompt caching is used
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0)}

Search = Callable[[str, int], list[Hit]]


@dataclass
class Question:
    id: str
    question: str
    papers: list[str]  # arXiv ids that answer it
    # section-title substrings that answer it: one list for a single paper, or {paper id: list} per paper
    sections: list[str] | dict[str, list[str]] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)  # words a correct answer should contain
    type: str = ""  # factual, method, term or cross
    answer: str = ""  # reference answer: what a correct answer has to say (graded by app.judge)

    def gold_sections(self, paper_id: str) -> list[str]:
        if isinstance(self.sections, dict):
            return self.sections.get(paper_id, [])
        return self.sections if paper_id in self.papers else []


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                q = Question(**json.loads(line))
                if isinstance(q.sections, dict) and not set(q.sections) <= set(q.papers):
                    raise ValueError(f"sections name papers that are not gold: {sorted(set(q.sections) - set(q.papers))}")
                if isinstance(q.sections, list) and q.sections and len(q.papers) > 1:
                    raise ValueError("a question with several papers must give its sections per paper")
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
            out.append(q)
    return out


# ---------- metrics ----------

def section_matches(path: list[str], substrings: list[str]) -> bool:
    """Some substring occurs, ignoring case, in the section's own title (the last element of its path).

    The own title, not the joined path: "3 Model" must not also match its subsections "3 Model > 3.1 Inference".
    """
    title = path[-1].lower() if path else ""
    return any(s.lower() in title for s in substrings)


def paper_relevant(q: Question, paper_id: str) -> bool:
    return paper_id in q.papers


def section_relevant(q: Question, paper_id: str, path: list[str]) -> bool:
    """A gold paper and one of that paper's gold sections; a paper without gold sections falls back to the paper."""
    if not paper_relevant(q, paper_id):
        return False
    subs = q.gold_sections(paper_id)
    return not subs or section_matches(path, subs)


class GoldText:
    """The text of the gold sections, from the LaTeX chunks, to score a passage that was cut some other way.

    PDF pages and PaperQA2's page spans have no section titles, so their passages are compared by their words: a
    passage of a gold paper counts when at least half of its three-word runs occur in that paper's gold sections, or
    when it holds at least half the runs of one gold section (a long passage around a short section).
    """

    def __init__(self, chunks: list[Chunk]):
        self._runs: dict[tuple[str, tuple[str, ...]], set[str]] = {}  # (paper id, section path) -> its runs
        for c in chunks:
            self._runs.setdefault((c.paper_id, tuple(c.section_path)), set()).update(pdflocate.runs(c.text))

    def relevant(self, q: Question, paper_id: str, text: str) -> bool:
        if not paper_relevant(q, paper_id):
            return False
        subs = q.gold_sections(paper_id)
        if not subs:  # as for sections: a paper without gold sections falls back to the paper
            return True
        gold = [runs for (pid, path), runs in self._runs.items()
                if pid == paper_id and runs and section_matches(list(path), subs)]
        mine = pdflocate.runs(text)
        if not mine or not gold:
            return False
        return (2 * len(mine & set().union(*gold)) >= len(mine)
                or any(2 * len(mine & runs) >= len(runs) for runs in gold))


def all_papers_rank(q: Question, hit_papers: list[str]) -> int | None:
    """1-based rank by which every gold paper has appeared, None if some gold paper never does."""
    ranks = [first_rank([p == gold for p in hit_papers]) for gold in q.papers]
    return None if None in ranks else max(ranks)


def first_rank(flags: list[bool]) -> int | None:
    """1-based rank of the first relevant hit, None if there is none."""
    return next((i for i, f in enumerate(flags, start=1) if f), None)


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


LEVELS = {"paper": "paper", "section": "section", "text": "gold text"}  # level -> its name in the tables


def retrieval_eval(questions: list[Question], search: Search, ks: list[int], gold_text: GoldText | None = None,
                   sections: bool = True) -> dict:
    """Paper and section recall@k and MRR (over the top max(ks) hits), with the hits behind them per question.

    With gold_text, hits are also ranked by whether their text is that of a gold section; sections=False leaves the
    section level out, for chunks that carry no section titles.
    """
    depth = max(ks)
    rows = []
    for q in questions:
        hits = search(q.question, depth)
        rows.append({
            "id": q.id, "type": q.type,
            "paper_rank": first_rank([paper_relevant(q, h.chunk.paper_id) for h in hits]),
            "section_rank": first_rank([section_relevant(q, h.chunk.paper_id, h.chunk.section_path) for h in hits])
            if sections else None,
            **({"text_rank": first_rank([gold_text.relevant(q, h.chunk.paper_id, h.chunk.text) for h in hits])}
               if gold_text else {}),
            # cross-paper questions: how many gold papers show up, and by which rank all of them have
            "gold_papers_found": len({h.chunk.paper_id for h in hits} & set(q.papers)),
            "all_papers_rank": all_papers_rank(q, [h.chunk.paper_id for h in hits]) if len(q.papers) > 1 else None,
            "hits": [{"chunk_id": h.chunk.id, "paper_id": h.chunk.paper_id,
                      "section": " > ".join(h.chunk.section_path), "score": round(h.score, 4)} for h in hits],
        })
    summary = {}
    for level in [name for name, wanted in (("paper", True), ("section", sections), ("text", gold_text)) if wanted]:
        ranks = [r[f"{level}_rank"] for r in rows]
        summary[level] = {**{f"recall@{k}": recall_at(ranks, k) for k in ks}, "mrr": mrr(ranks)}
    # fraction of the cross-paper questions whose gold papers all appear in the top k
    multi = [r["all_papers_rank"] for q, r in zip(questions, rows) if len(q.papers) > 1]
    summary["all_papers"] = {**{f"recall@{k}": recall_at(multi, k) for k in ks}, "questions": len(multi)}
    return {"summary": summary, "questions": rows}


def answer_metrics(q: Question, a: Answer, sections: bool = True, gold_text: GoldText | None = None) -> dict:
    """Scores for one answer. sections=False leaves the section level out, for a system that cites pages; with
    gold_text, each cited passage is also judged by whether its text is that of a gold section."""
    cited = {c.paper_id for c in a.citations}
    gold = set(q.papers)
    text = a.text.lower()
    # section level: the distinct (paper, section) pairs cited, and those of them that are gold
    pairs = {(c.paper_id, c.section) for c in a.citations}
    gold_pairs = {(pid, section) for pid, section in pairs if section_relevant(q, pid, section.split(" > "))}
    # text level: the distinct passages cited, and the papers of those whose text is gold
    passages = {c.passage: a.passages[c.passage - 1].chunk for c in a.citations if 1 <= c.passage <= len(a.passages)}
    gold_passages = [chunk.paper_id for chunk in passages.values()
                     if gold_text and gold_text.relevant(q, chunk.paper_id, chunk.text)]
    return {
        "cited_papers": sorted(cited),
        "citation_precision": len(cited & gold) / len(cited) if cited else None,
        "citation_recall": len(cited & gold) / len(gold),
        "section_precision": len(gold_pairs) / len(pairs) if sections and pairs else None,
        "section_recall": len({pid for pid, _ in gold_pairs}) / len(gold) if sections else None,
        "text_precision": len(gold_passages) / len(passages) if gold_text and passages else None,
        "text_recall": len(set(gold_passages)) / len(gold) if gold_text else None,
        "quotes": sum(1 for c in a.citations if c.quote),  # a system that does not quote (PaperQA2) is left out
        "quotes_found": sum(c.quote_found for c in a.citations if c.quote),
        "keyword_hit": sum(k.lower() in text for k in q.keywords) / len(q.keywords) if q.keywords else None,
        # the prompt tells the model to return no citations when the passages do not answer the question
        "cannot_answer": not a.citations,
        # claim check: (sentence, passage) pairs graded, by verdict; unchecked pairs are left out
        **{v: sum(x.verdict == v for x in a.support) for v in VERDICTS},
        "verify_error": a.verify_error,
    }


VERDICTS = ("supported", "partial", "unsupported")


CACHE_WRITE, CACHE_READ = 1.25, 0.05  # of the input price, for both models in PRICES (5-minute cache)


def prompt_tokens(usage: list[dict]) -> int:
    """Everything the calls sent: plain input and what was written to or read from the cache."""
    return sum(u["input_tokens"] + u.get("cache_write_tokens", 0) + u.get("cache_read_tokens", 0) for u in usage)


def cost_usd(usage: list[dict]) -> float | None:
    """What the calls cost at PRICES, or None when one of them ran on a model with no price listed."""
    total = 0.0
    for u in usage:
        if u["model"] not in PRICES:
            return None
        per_in, per_out = PRICES[u["model"]]
        sent = (u["input_tokens"] + u.get("cache_write_tokens", 0) * CACHE_WRITE
                + u.get("cache_read_tokens", 0) * CACHE_READ)
        total += (sent * per_in + u["output_tokens"] * per_out) / 1_000_000
    return total


def _time_and_cost(rows: list[dict]) -> dict:
    seconds = [r["seconds"] for r in rows if "seconds" in r]
    used = [r["usage"] for r in rows if "usage" in r]
    costs = [u["cost_usd"] for u in used]
    priced = bool(costs) and None not in costs
    return {
        "seconds_median": statistics.median(seconds) if seconds else None,
        "seconds_max": max(seconds) if seconds else None,
        **{f"{key}_mean": _mean([u[key] for u in used]) for key in ("calls", "input_tokens", "output_tokens")},
        "cost_usd_mean": _mean(costs) if priced else None,
        "cost_usd_total": sum(costs) if priced else None,
    }


def summarize_answers(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    quotes = sum(r["quotes"] for r in ok)
    graded = {v: sum(r.get(v, 0) for r in ok) for v in VERDICTS}
    n_graded = sum(graded.values())
    return {
        "answered": len(ok),
        "errors": len(rows) - len(ok),
        "citation_precision": _mean([r["citation_precision"] for r in ok if r["citation_precision"] is not None]),
        "citation_recall": _mean([r["citation_recall"] for r in ok]),
        **{key: _mean([r[key] for r in ok if r.get(key) is not None])
           for key in ("section_precision", "section_recall", "text_precision", "text_recall")},
        "quote_found_rate": sum(r["quotes_found"] for r in ok) / quotes if quotes else None,
        "keyword_hit_rate": _mean([r["keyword_hit"] for r in ok if r["keyword_hit"] is not None]),
        "cannot_answer_rate": _mean([float(r["cannot_answer"]) for r in ok]),
        "claims_graded": n_graded,
        "support_rate": graded["supported"] / n_graded if n_graded else None,
        "unsupported_rate": graded["unsupported"] / n_graded if n_graded else None,
        "verify_errors": sum(1 for r in ok if r.get("verify_error")),
        **_time_and_cost(rows),
    }


SYSTEMS = ("plain", "agentic", "paperqa2")


def system_runner(system: str, corpus: corpus_mod.Corpus, llm: LLM, verify: bool) -> Callable[[str], Answer]:
    """question -> Answer for one of SYSTEMS; the claim check runs the same way for all of them."""
    if system in ("plain", "agentic"):
        return lambda question: ask(question, corpus, llm, k=ANSWER_K, verify=verify, agentic=system == "agentic")
    if system == "paperqa2":
        pqa = paperqa2.PaperQA2(corpus)  # needs paper-qa, which only the comparison run installs

        def run(question: str) -> Answer:
            a = pqa.ask(question)
            if verify:
                check_support(a, llm)
            return a
        return run
    raise ValueError(f"unknown system {system!r}")


def passage_rows(a: Answer) -> list[dict]:
    """The passages a citation or a graded claim points at, with their text, so that app.judge can grade the stored
    answer again without the corpus (or PaperQA2) at hand."""
    used = {c.passage for c in a.citations} | {s.passage for s in a.support}
    return [{"number": p.number, "paper_id": p.chunk.paper_id, "chunk_id": p.chunk.id, "title": p.title,
             "first_author": p.first_author, "year": p.year, "section": p.section, "text": p.chunk.text}
            for p in a.passages if p.number in used]


def answers_eval(questions: list[Question], corpus: corpus_mod.Corpus, llm: LLM,
                 on_progress: Callable[[dict], None] = lambda result: None, verify: bool = True,
                 system: str = "plain", run: Callable[[str], Answer] | None = None,
                 gold_text: GoldText | None = None, sections: bool | None = None) -> dict:
    """Ask every question; a refusal or transient failure is that question's error. LLMUnavailable propagates.

    With verify, each answer's citations are also graded (a second call); a failed grading is recorded on the row.
    Citations are scored by section unless the system cites pages (PaperQA2, or sections=False for PDF-text chunks),
    and by the text of their passages when gold_text is given. Every row records how long the question took (claim
    check included) and, when the LLM keeps a usage list as AnthropicLLM does, the calls, tokens and cost. PaperQA2
    calls the model through its own client, so its rows get the time only."""
    run = run or system_runner(system, corpus, llm, verify)
    sections = system != "paperqa2" if sections is None else sections
    rows: list[dict] = []
    reranked = settings.rerank == "auto" and get_reranker() is not None
    search = None if system == "paperqa2" else {  # what the answers' own searches ran on; PaperQA2 searches for itself
        "mode": corpus.index.mode,
        "rerank": {"model": settings.rerank_model, "depth": settings.rerank_depth} if reranked else None}
    result = {"system": system, "model": settings.llm_model, "effort": settings.llm_effort, "k": ANSWER_K,
              "search": search,
              "agent_rounds": settings.agent_rounds if system == "agentic" else None,
              "verify": {"model": settings.verify_model or settings.llm_model, "effort": settings.verify_effort}
              if verify else None,
              "summary": summarize_answers(rows), "questions": rows}
    on_progress(result)
    metered = system != "paperqa2" and isinstance(getattr(llm, "usage", None), list)
    for q in questions:
        start, first_call = time.perf_counter(), len(llm.usage) if metered else 0
        try:
            a = run(q.question)
        except LLMUnavailable:
            raise
        except LLMError as e:  # LLMTransient, LLMRefusal or a malformed response
            row = {"id": q.id, "type": q.type, "error": f"{type(e).__name__}: {e}"}
        else:
            row = {"id": q.id, "type": q.type, "answer": a.text, **answer_metrics(q, a, sections, gold_text),
                   "citations": [{"paper_id": c.paper_id, "section": c.section, "passage": c.passage,
                                  "chunk_id": c.chunk_id, "quote": c.quote, "quote_found": c.quote_found}
                                 for c in a.citations],
                   "searches": a.searches,
                   "support": [s.__dict__ for s in a.support],
                   "passages": passage_rows(a)}
        row["seconds"] = round(time.perf_counter() - start, 2)
        if metered:
            calls = llm.usage[first_call:]
            row["usage"] = {"calls": len(calls), "input_tokens": prompt_tokens(calls),
                            "cache_read_tokens": sum(c.get("cache_read_tokens", 0) for c in calls),
                            "output_tokens": sum(c["output_tokens"] for c in calls), "cost_usd": cost_usd(calls)}
        rows.append(row)
        result["summary"] = summarize_answers(rows)
        on_progress(result)
    return result


# ---------- output ----------

def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def retrieval_table(results: dict[str, dict], ks: list[int]) -> str:
    lines = ["| Retriever | Level | " + " | ".join(f"R@{k}" for k in ks) + " | MRR |",
             "| --- | --- | " + " | ".join("---" for _ in ks) + " | --- |"]
    for name, res in results.items():
        for level, label in LEVELS.items():
            if level not in res["summary"]:
                continue
            s = res["summary"][level]
            lines.append(f"| {name} | {label} | " + " | ".join(_fmt(s[f"recall@{k}"]) for k in ks)
                         + f" | {_fmt(s['mrr'])} |")
        s = res["summary"]["all_papers"]
        if s["questions"]:
            lines.append(f"| {name} | all gold papers ({s['questions']} cross) | "
                         + " | ".join(_fmt(s[f"recall@{k}"]) for k in ks) + " | n/a |")
    return "\n".join(lines)


def answers_table(results: dict[str, dict]) -> str:
    """One row per system; results maps a system name to its answers_eval result."""
    lines = [
        "| System | Model | Answered | Errors | Citation precision | Citation recall | Quote found | Supported "
        "| Unsupported | Keyword hit | Cannot answer |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, result in results.items():
        s = result["summary"]
        lines.append(
            f"| {name} | {result['model']} ({result['effort']}) | {s['answered']} | {s['errors']} "
            f"| {_fmt(s['citation_precision'])} | {_fmt(s['citation_recall'])} | {_fmt(s['quote_found_rate'])} "
            f"| {_fmt(s.get('support_rate'))} | {_fmt(s.get('unsupported_rate'))} | {_fmt(s['keyword_hit_rate'])} "
            f"| {_fmt(s['cannot_answer_rate'])} |")
    return "\n".join(lines)


def _money(x: float | None, places: int = 2) -> str:
    return "n/a" if x is None else f"${x:.{places}f}"


def _count(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def cost_table(results: dict[str, dict]) -> str:
    """Time and spend per system: seconds per question (claim check included), calls, tokens and dollars."""
    lines = ["| System | Median seconds | Slowest | Calls per question | Input tokens | Output tokens "
             "| Cost per question | Total cost |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, result in results.items():
        s = result["summary"]
        seconds = [f"{x:.1f}" if x is not None else "n/a" for x in (s["seconds_median"], s["seconds_max"])]
        calls = "n/a" if s["calls_mean"] is None else f"{s['calls_mean']:.1f}"
        lines.append(f"| {name} | {seconds[0]} | {seconds[1]} | {calls} | {_count(s['input_tokens_mean'])} "
                     f"| {_count(s['output_tokens_mean'])} | {_money(s['cost_usd_mean'], 3)} "
                     f"| {_money(s['cost_usd_total'])} |")
    return "\n".join(lines)


def citations_table(results: dict[str, dict]) -> str:
    """Citation precision and recall per system at each level: the paper, its section, and the gold sections' text."""
    lines = ["| System | Paper precision | Paper recall | Section precision | Section recall | Gold-text precision "
             "| Gold-text recall |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, result in results.items():
        s = result["summary"]
        scores = [s.get(f"{level}_{side}") for level in ("citation", "section", "text")
                  for side in ("precision", "recall")]
        lines.append(f"| {name} | " + " | ".join(map(_fmt, scores)) + " |")
    return "\n".join(lines)


def _write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(path)  # a crash mid-write never leaves a half-written report


def _display(path: Path) -> str:
    """Repo-relative when possible, so a committed report does not carry a local absolute path."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluate", description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, nargs="+", default=DEFAULT_KS, help="cut-offs for recall@k")
    parser.add_argument("--answers", action="store_true", help="also score LLM answers (one API call per question)")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation for --answers")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=["plain"],
                        help="with --answers, the systems to compare (default plain; paperqa2 needs paper-qa)")
    parser.add_argument("--no-verify", action="store_true",
                        help="with --answers, skip the claim check (one fewer call per question)")
    parser.add_argument("--source", choices=SOURCES, default="latex",
                        help="pdf: cut the chunks from the page text of the PDFs instead of the LaTeX (BM25 only; "
                             "pages have no section titles, so the section level is left out)")
    parser.add_argument("--no-rerank", action="store_true",
                        help="leave the +rerank rows out of the retrieval table, so the reranker (and PyTorch with "
                             "it) is never loaded; with EMBED=off and RERANK=off the whole run is keyword search")
    parser.add_argument("--json", type=Path, help="write per-question detail here")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    args = parser.parse_args(argv)
    ks = sorted(set(args.k))
    if ks[0] < 1:
        parser.error("--k values must be at least 1")

    questions = load_questions(args.questions)
    latex = corpus_mod.build()
    by_section = args.source == "latex"
    corpus = latex if by_section else corpus_mod.build_pdf()
    # papers added since (python -m app.cli add) would compete with the gold ones and move every number
    used = {paper_id for q in questions for paper_id in q.papers}
    extra = sorted(set(corpus.metas) - used)
    if extra:
        print(f"Leaving out {len(extra)} paper{'' if len(extra) == 1 else 's'} the questions do not use: "
              f"{', '.join(extra)}")
        latex, corpus = latex.only(used), corpus.only(used)
    if not corpus.chunks:
        print(f"No papers indexed under {settings.data_dir / 'papers'}: download the reading list first.",
              file=sys.stderr)
        return 1
    gold_text = GoldText(latex.chunks)  # the gold sections' own words, whatever the chunks are cut from

    titles = {pid: m.title for pid, m in corpus.metas.items()}
    bm25 = Index(corpus.chunks, [search_text(c, titles.get(c.paper_id, "")) for c in corpus.chunks])
    indexes = {"bm25": bm25}
    if corpus.index.mode == "hybrid":
        indexes["hybrid"] = corpus.index
    elif not by_section:
        print("hybrid: skipped, the PDF-text chunks are not embedded")
    else:
        print("hybrid: skipped, no embedder (install it with `uv sync --extra embed`)")
    retrievers: dict[str, Search] = {name: index.search for name, index in indexes.items()}  # first stage only
    # scored whatever RERANK says, so the comparison is there before turning it on; loading it loads PyTorch
    reranker = None if args.no_rerank else get_reranker(force=True)
    if args.no_rerank:
        print("rerank: left out (--no-rerank)")
    elif reranker is not None:
        for name, index in indexes.items():
            retrievers[f"{name}+rerank"] = (lambda query, k, index=index:
                                            index.reranked(query, k, reranker, settings.rerank_depth))
    else:
        print(f"rerank: skipped, {settings.rerank_model} could not be loaded (needs the embed extra)")

    results = {name: retrieval_eval(questions, search, ks, gold_text, by_section)
               for name, search in retrievers.items()}
    report: dict = {"date": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "questions_file": _display(args.questions), "n_questions": len(questions), "ks": ks,
                    "source": args.source, "chunks": len(corpus.chunks), "retrieval": results}
    print(f"Retrieval over {len(questions)} questions, {len(corpus.chunks)} chunks"
          + ("" if by_section else " of PDF page text") + ":\n")
    print(retrieval_table(results, ks))
    level = "section" if by_section else "text"
    for name, res in results.items():
        misses = [r["id"] for r in res["questions"] if r[f"{level}_rank"] is None]
        print(f"\n{name}: no {LEVELS[level]} in the top {max(ks)} for {len(misses)} question(s)"
              + (f": {', '.join(misses)}" if misses else ""))

    json_path = args.json
    if args.answers:
        json_path = json_path or settings.data_dir / "eval" / "answers.json"
        verify = settings.verify and not args.no_verify
        systems = list(dict.fromkeys(args.systems))
        if "paperqa2" in systems and importlib.util.find_spec("paperqa") is None:
            print("paperqa2 needs paper-qa, which is not installed. Run the comparison with it added:\n"
                  f"  uv run {paperqa2.WITH} python -m app.evaluate --answers --systems ... ", file=sys.stderr)
            return 1
        n = len(questions)
        print(f"\n--answers asks {n} questions of {', '.join(systems)}, with {settings.llm_model} at effort "
              f"{settings.llm_effort} ({ANSWER_K} first passages). This costs money:")
        for system in systems:
            print(f"  {system}: " + {
                "plain": f"{n} calls (one per question)",
                "agentic": f"up to {n * (settings.agent_rounds + 1)} calls ({settings.agent_rounds} search rounds "
                           f"and the answer, per question)",
                "paperqa2": f"PaperQA2's own agent decides; typically many calls per question, plus indexing",
            }[system])
        if verify:
            print(f"The claim check adds up to {n * len(systems)} more, to "
                  f"{settings.verify_model or settings.llm_model} at effort {settings.verify_effort} "
                  f"(skip it with --no-verify).")
        if not args.yes and not _confirm("Continue? [y/N] "):
            print("Cancelled; no LLM calls made.")
            return 1
        llm = llm or AnthropicLLM(record_usage=True)
        report["answers"] = {}

        for system in systems:
            def save(partial: dict, system=system) -> None:
                report["answers"][system] = partial
                _write_json(json_path, report)

            try:
                answers_eval(questions, corpus, llm, on_progress=save, verify=verify, system=system,
                             gold_text=gold_text, sections=None if by_section else False)
            except LLMUnavailable as e:
                report["answers"][system]["aborted"] = str(e)
                _write_json(json_path, report)
                print(f"\n{e}\nPartial results saved to {json_path}", file=sys.stderr)
                return 2
            except Exception as e:  # anything unforeseen: keep what was scored, name the class only (no payloads)
                if system in report["answers"]:
                    report["answers"][system]["aborted"] = f"unexpected {type(e).__name__}"
                _write_json(json_path, report)
                print(f"\n{system} stopped by an unexpected {type(e).__name__}. Partial results so far:\n",
                      file=sys.stderr)
                print(answers_table(report["answers"]))
                print(f"\nPartial results saved to {json_path}", file=sys.stderr)
                return 1
        print("\nAnswers:\n")
        print(answers_table(report["answers"]))
        print("\nCitations by level:\n")
        print(citations_table(report["answers"]))
        print("\nTime and cost per question:\n")
        print(cost_table(report["answers"]))

    if json_path:
        _write_json(json_path, report)
        print(f"\nPer-question detail: {json_path}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
