"""Split a downloaded paper into cited sections: from LaTeX when it parses, else from the PDF pages."""
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.latex import latex_sections
from app.pdftext import pdf_sections


log = logging.getLogger(__name__)


@dataclass
class Section:
    paper_id: str
    path: list[str]  # e.g. ["3 Model", "3.1 Inference"]
    text: str
    source: Literal["latex", "pdf"]


def _paper_id(paper_dir: Path) -> str:
    try:
        return json.loads((paper_dir / "meta.json").read_text(encoding="utf-8"))["id"]
    except (OSError, ValueError, KeyError, TypeError):  # TypeError: valid JSON that is not an object
        return paper_dir.name  # the folder name is the id with "/" replaced by "_"


# A LaTeX parse holding less than this share of the PDF's text missed most of the paper (an include form or layout
# the parser does not know, so only the abstract came through): the PDF's pages are indexed instead. Normal papers
# parse to most of their PDF's text; the PDF also holds the references, which the LaTeX parse leaves out.
MIN_LATEX_SHARE = 0.3
MIN_PDF_CHARS = 2_000  # below this the PDF is too short for the comparison to mean anything


def _chars(parsed: list[tuple[list[str], str]]) -> int:
    return sum(len(text) for _, text in parsed)


def load_sections(paper_dir: Path) -> list[Section]:
    paper_id = _paper_id(paper_dir)
    try:
        parsed, source = latex_sections(paper_dir), "latex"
    except Exception as e:  # one odd source (even a MemoryError) must not lose the paper: use its PDF
        log.warning("LaTeX parsing failed for %s (%s); using the PDF", paper_id, type(e).__name__)
        parsed, source = [], "latex"
    if not parsed:
        return [Section(paper_id, path, text, "pdf") for path, text in pdf_sections(paper_dir)]
    try:
        pdf = pdf_sections(paper_dir)
    except Exception as e:  # a damaged PDF: keep what the LaTeX gave
        log.warning("could not read the PDF of %s (%s) to compare with its LaTeX", paper_id, type(e).__name__)
        pdf = []
    if _chars(pdf) >= MIN_PDF_CHARS and _chars(parsed) < MIN_LATEX_SHARE * _chars(pdf):
        log.warning("the LaTeX of %s gave %d characters against the PDF's %d; using the PDF", paper_id,
                    _chars(parsed), _chars(pdf))
        parsed, source = pdf, "pdf"
    return [Section(paper_id, path, text, source) for path, text in parsed]
