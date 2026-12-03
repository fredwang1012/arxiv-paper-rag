"""Measure jump-to-passage on the downloaded papers: how often a passage's page and highlight are found in its PDF.

    python -m app.locate_eval [--quotes answers.json] [--json out.json]

No LLM and no model. Every chunk is looked up twice: as a "passage" (its whole text, which is what a citation falls
back to when its quote is not found) and as a "sentence" (one sentence from its middle, standing in for a quote).
--quotes also looks up the quotes a model chose: every quoted citation in a report written by app.evaluate --answers.
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pymupdf

from app import arxiv, pdflocate
from app.chunks import _SENTENCE_END, chunk_sections
from app.config import settings
from app.corpus import _paper_folders
from app.sections import load_sections

LOOKUPS = ("passage", "sentence")
COUNTS = ("page_found", "page_confirmed", "highlight_found", "whole_quote")
_GAPS = re.compile(r"[\s-]+")


def sentence_of(text: str) -> str:
    """The middle one of the chunk's sentences of 8 to 40 words, or "" when it has none."""
    usable = [s for s in _SENTENCE_END.split(text) if 8 <= len(s.split()) <= 40]
    return usable[len(usable) // 2] if usable else ""


def confirmed_pages(pages: list[str], text: str) -> set[int]:
    """The pages (1-based) that hold the text, judged a second way: by the share of its three-word runs on each page.

    A page counts when it holds more than a tenth of the runs and at least half as many as the best page, so a text
    that crosses a page break confirms both pages.
    """
    words = [w for w in pdflocate._norm(text).split() if not pdflocate._LATEX_WORD.search(w)]
    runs = {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}
    if not runs:
        return set()
    shares = [sum(run in page for run in runs) / len(runs) for page in pages]
    return {n for n, share in enumerate(shares, start=1) if share > 0.1 and share >= max(shares) / 2}


def reads_back(page: pymupdf.Page, loc: pdflocate.Location) -> bool:
    """Whether the words drawn under the location's rectangles spell out every string it matched."""
    rects = [pymupdf.Rect(r) for r in loc.rects]
    under = "".join(pdflocate._fold(w[4]) for w in page.get_text("words")
                    if any(r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)) for r in rects))
    under = _GAPS.sub("", under)  # a word hyphenated at a line end reads "pre-" then "training"
    return bool(rects) and all(_GAPS.sub("", needle) in under for needle in loc.needles)


def measure(folder: Path) -> list[dict]:
    """One row per lookup for a paper's chunks."""
    pdf = folder / "paper.pdf"
    pages = pdflocate.page_texts(pdf)
    rows = []
    with pymupdf.open(pdf) as doc:
        for chunk in chunk_sections(load_sections(folder)):
            for lookup, quote, passage in (("passage", "", chunk.text), ("sentence", sentence_of(chunk.text), "")):
                text = quote or passage
                if not text:
                    continue
                loc = pdflocate.locate(pdf, quote, passage)
                rows.append({"chunk": chunk.id, "lookup": lookup, "page": loc.page if loc else None,
                             "confirmed": bool(loc) and loc.page in confirmed_pages(pages, text),
                             "highlight": bool(loc) and reads_back(doc[loc.page - 1], loc),
                             "whole_quote": bool(loc) and loc.needles == [pdflocate._norm(text)]})
    return rows


def measure_quotes(answers: dict) -> list[dict]:
    """One row per quoted citation in an --answers report: the model's quote looked up, alone, in its paper's PDF.

    Citations without a quote (PaperQA2 does not quote) and papers without a PDF are left out.
    """
    rows = []
    for system, result in answers.items():
        for question in result.get("questions", []):
            for citation in question.get("citations", []):
                quote, pdf = citation.get("quote"), arxiv.paper_dir(str(citation.get("paper_id"))) / "paper.pdf"
                if not quote or not pdf.is_file():
                    continue
                loc = pdflocate.locate(pdf, quote, "")
                with pymupdf.open(pdf) as doc:
                    rows.append({"system": system, "question": question.get("id"), "paper": citation["paper_id"],
                                 "lookup": "quote", "quote": quote, "page": loc.page if loc else None,
                                 "confirmed": bool(loc) and loc.page in confirmed_pages(pdflocate.page_texts(pdf),
                                                                                        quote),
                                 "highlight": bool(loc) and reads_back(doc[loc.page - 1], loc),
                                 "whole_quote": bool(loc) and loc.needles == [pdflocate._norm(quote)]})
    return rows


def _counts(rows: list[dict], whole: bool) -> dict[str, int]:
    out = {"lookups": len(rows), "page_found": sum(r["page"] is not None for r in rows),
           "page_confirmed": sum(r["confirmed"] for r in rows), "highlight_found": sum(r["highlight"] for r in rows)}
    if whole:  # a passage is never matched whole: it is longer than any window
        out["whole_quote"] = sum(r["whole_quote"] for r in rows)
    return out


def summarize(rows: list[dict]) -> dict[str, dict[str, int]]:
    return {lookup: _counts([r for r in rows if r["lookup"] == lookup], whole=lookup == "sentence")
            for lookup in LOOKUPS}


def table(summaries: dict[str, dict], first: str = "Paper") -> str:
    lines = [f"| {first} | Lookup | Lookups | Page found | Page confirmed | Highlight found | Whole quote |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, summary in summaries.items():
        for lookup, s in summary.items():
            rates = [f"{s[c] / s['lookups']:.2f}" if c in s and s["lookups"] else "n/a" for c in COUNTS]
            lines.append(f"| {name} | {lookup} | {s['lookups']} | " + " | ".join(rates) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.locate_eval", description=__doc__.splitlines()[0])
    parser.add_argument("--quotes", type=Path, metavar="ANSWERS_JSON",
                        help="also look up the model's quotes in this report from app.evaluate --answers")
    parser.add_argument("--json", type=Path, help="write the counts and one row per lookup here")
    args = parser.parse_args(argv)

    papers: dict[str, dict] = {}
    rows: list[dict] = []
    for folder in _paper_folders(settings.data_dir):
        if not (folder / "paper.pdf").is_file():
            print(f"{folder.name}: skipped, no PDF")
            continue
        mine = measure(folder)
        papers[folder.name] = summarize(mine)
        rows += mine
    if not rows:
        print(f"No papers with a PDF under {settings.data_dir / 'papers'}: download the reading list first.",
              file=sys.stderr)
        return 1

    total = summarize(rows)
    print(f"Jump-to-passage over {len(papers)} paper(s), {total['passage']['lookups']} chunks:\n")
    print(table({**papers, "all": total}))
    print()
    for lookup in LOOKUPS:
        for label, missed in (("no page", lambda r: r["page"] is None),
                              ("page not confirmed", lambda r: r["page"] is not None and not r["confirmed"]),
                              ("no highlight", lambda r: r["page"] is not None and not r["highlight"])):
            ids = [r["chunk"] for r in rows if r["lookup"] == lookup and missed(r)]
            if ids:
                print(f"{lookup}: {label} for {', '.join(ids)}")
    quotes: dict[str, dict] = {}
    quote_rows: list[dict] = []
    if args.quotes:
        quote_rows = measure_quotes(json.loads(args.quotes.read_text(encoding="utf-8")).get("answers", {}))
        for system in dict.fromkeys(r["system"] for r in quote_rows):
            quotes[system] = _counts([r for r in quote_rows if r["system"] == system], whole=True)
        print()
        print(f"Model quotes in {args.quotes.name}, each looked up alone in its paper:")
        print()
        print(table({system: {"quote": counts} for system, counts in quotes.items()}, first="System"))
        print()
        for system in quotes:
            for label, missed in (("no page", lambda r: r["page"] is None),
                                  ("no highlight", lambda r: r["page"] is not None and not r["highlight"])):
                ids = sorted({r["question"] for r in quote_rows if r["system"] == system and missed(r)})
                if ids:
                    print(f"{system}: {label} for {', '.join(ids)}")
    if args.json:
        report = {"date": datetime.now().astimezone().isoformat(timespec="seconds"), "papers": papers, "all": total,
                  "lookups": rows}
        if args.quotes:
            report |= {"quotes": quotes, "quote_lookups": quote_rows}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"\nPer-lookup detail: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
