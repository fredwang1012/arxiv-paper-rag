"""Find a cited passage in the paper's PDF: its page, the rectangles around it, and the PDF with those highlighted.

The passages come from LaTeX, so a quote rarely matches the PDF text exactly (ligatures, hyphenation, macros). The
whole quote is tried first, then six-word windows of it, then windows of the passage; the page with the most window
matches wins. Matching runs over the page's own words, normalised the same way as the quote, so every match comes
with the rectangles of the words it covers.
"""
import functools
import re
import unicodedata
from array import array
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import pymupdf

WINDOW, STEP, MAX_WINDOWS = 6, 3, 24
_LATEX_WORD = re.compile(r"[\\$^_{}~]")
_UNRESOLVED_REF = re.compile(r"[(\[]*\?+[)\].,;:]*")  # what the LaTeX parser leaves where a \ref or \cite was
# typographic quotes and dashes as the PDF draws them, and as LaTeX source spells them, both to their plain forms
_PLAIN = str.maketrans("‘’“”–—−", "''\"\"---")
_TEX_MARKS = re.compile(r"``|''|-{2,3}")

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points, from the top-left corner of the page


@dataclass
class Location:
    page: int  # 1-based
    needles: list[str]  # the strings that matched on that page
    rects: list[Rect]  # one per line of matched text, in reading order
    size: tuple[float, float]  # the page's width and height in points


@dataclass(frozen=True)
class _Page:
    """A page's words, normalised and joined by single spaces, with where each one is drawn.

    A word hyphenated at a line end is one word here with two parts. Arrays keep a long paper to about a megabyte.
    """
    text: str
    starts: array  # for each word, its offset in text
    first_part: array  # for each word, the index of its first part; one more entry closes the last word
    part_lines: array  # for each part, a number that is the same for parts on the same line
    part_rects: array  # for each part, x0, y0, x1, y1
    size: tuple[float, float]


def _fold(text: str) -> str:
    """Lower case, with ligatures, typographic quotes and dashes replaced by plain characters."""
    text = unicodedata.normalize("NFKC", text).translate(_PLAIN)
    return _TEX_MARKS.sub(lambda m: "-" if m[0][0] == "-" else '"', text).lower()


def _norm(text: str) -> str:
    return " ".join(_fold(text).replace("-\n", "").split())


def runs(text: str) -> set[str]:
    """The three-word runs of a text, folded as the PDF words are, without words that hold LaTeX commands."""
    words = [w for w in _norm(text).split() if not _LATEX_WORD.search(w)]
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


def _read_page(page: pymupdf.Page) -> _Page:
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, number in line
    lines: dict[tuple[int, int], int] = {}
    tokens: list[str] = []
    starts, first_part, part_lines, part_rects = array("I"), array("I"), array("I"), array("f")
    offset = i = 0
    while i < len(words):
        token, begin = "", len(part_lines)
        while True:  # one word, or the pieces of a word hyphenated at a line end
            x0, y0, x1, y1, word, block, line = words[i][:7]
            part_lines.append(lines.setdefault((block, line), len(lines)))
            part_rects.extend((x0, y0, x1, y1))
            word = unicodedata.normalize("NFKC", word)
            i += 1
            if len(word) > 1 and word.endswith("-") and i < len(words) and tuple(words[i][5:7]) != (block, line):
                token += word[:-1]
            else:
                token += word
                break
        token = " ".join(_fold(token).split())
        if not token:  # nothing left to match: forget its parts
            del part_lines[begin:], part_rects[4 * begin:]
            continue
        tokens.append(token)
        starts.append(offset)
        first_part.append(begin)
        offset += len(token) + 1
    first_part.append(len(part_lines))
    return _Page(" ".join(tokens), starts, first_part, part_lines, part_rects, (page.rect.width, page.rect.height))


@functools.lru_cache(maxsize=16)
def _pages(path: str, mtime_ns: int) -> tuple[_Page, ...]:
    with pymupdf.open(path) as doc:
        return tuple(_read_page(page) for page in doc)


def page_texts(pdf: Path) -> list[str]:
    """Each page's words as locate() sees them: normalised and joined by single spaces."""
    return [page.text for page in _pages(str(pdf), pdf.stat().st_mtime_ns)]


def _windows(text: str) -> list[str]:
    """Six-word windows over runs of words a PDF can show: no LaTeX commands, math or unresolved references."""
    out: list[str] = []
    run: list[str] = []
    for word in _norm(text).split() + [""]:
        if word and not _LATEX_WORD.search(word) and not _UNRESOLVED_REF.fullmatch(word):
            run.append(word)
            continue
        if len(run) >= WINDOW:
            last = len(run) - WINDOW
            out += [" ".join(run[i:i + WINDOW]) for i in [*range(0, last, STEP), last]]  # the last one ends the run
        elif len(run) >= 3 and not out:
            out.append(" ".join(run))
        run = []
    return out[:MAX_WINDOWS]


def _rects(page: _Page, needles: list[str]) -> list[Rect]:
    """A rectangle for each line of each stretch of words the needles cover, wherever they appear on the page."""
    covered: set[int] = set()
    for needle in needles:
        at = page.text.find(needle)
        while at >= 0:
            first = bisect_right(page.starts, at) - 1
            covered.update(range(first, bisect_right(page.starts, at + len(needle) - 1)))
            at = page.text.find(needle, at + 1)
    rects: list[list[float]] = []
    line = previous = None
    for word in sorted(covered):
        for part in range(page.first_part[word], page.first_part[word + 1]):
            x0, y0, x1, y1 = page.part_rects[4 * part:4 * part + 4]
            if page.part_lines[part] == line and previous is not None and word - previous <= 1:
                box = rects[-1]
                box[:] = min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)
            else:
                rects.append([x0, y0, x1, y1])
            line, previous = page.part_lines[part], word
    return [tuple(box) for box in rects]


def _location(number: int, page: _Page, needles: list[str]) -> Location:
    return Location(number, needles, _rects(page, needles), page.size)


def locate(pdf: Path, quote: str, passage: str) -> Location | None:
    """Where the quote (or, failing that, the passage) is in the PDF, or None when nothing matches."""
    if not pdf.is_file():
        return None
    pages = _pages(str(pdf), pdf.stat().st_mtime_ns)
    whole = _norm(quote)
    if len(whole.split()) >= 3 and not _LATEX_WORD.search(whole):
        for number, page in enumerate(pages, start=1):
            if whole in page.text:
                return _location(number, page, [whole])
    for source in (quote, passage):
        hits: dict[int, list[str]] = {}
        for needle in _windows(source):
            for number, page in enumerate(pages, start=1):
                if needle in page.text:
                    hits.setdefault(number, []).append(needle)
        if hits:
            number = max(hits, key=lambda n: (len(hits[n]), -n))
            return _location(number, pages[number - 1], hits[number])
    return None


def highlighted(pdf: Path, location: Location) -> bytes:
    """The PDF with the location's rectangles highlighted on its page."""
    with pymupdf.open(pdf) as doc:
        if location.rects:
            doc[location.page - 1].add_highlight_annot([pymupdf.Rect(r) for r in location.rects])
        return doc.tobytes()
