"""Turn a paper's LaTeX source (gzipped tar or single gzipped .tex) into (section path, plain text) pairs."""
import gzip
import logging
import posixpath
import re
import tarfile
import unicodedata
import zlib
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)

MAX_INPUT_DEPTH = 10
# Limits against hostile or broken archives: decompression bombs and \input amplification
MAX_TEX_BYTES = 20_000_000  # one .tex member, or the decompressed single file
MAX_TOTAL_BYTES = 50_000_000
TAR_SLACK_BYTES = 1_000_000  # tar headers and padding, on top of the member sizes
MAX_MEMBERS = 5_000
MAX_MAIN_CANDIDATES = 20
MAX_INLINE_CHARS = 5_000_000  # total size of files pulled in by \input/\include
MAX_INLINE_OPS = 2_000
MAX_BODY_CHARS = 8_000_000
MAX_SECTION_CHARS = 2_000_000
MAX_UNWRAP_PASSES = 20
# \part and \chapter (books, theses, report-class papers) sit above \section; a part is not numbered in the path
_LEVELS = {"part": 0, "chapter": 1, "section": 2, "subsection": 3, "subsubsection": 4}
_PREFERRED_MAIN = ("main.tex", "ms.tex")
# an optional [...] argument: bounded and single-line, so an unclosed "[" cannot make a pattern scan far
_OPT = r"\[[^\]\n]{0,200}\]"
_OPT_ML = r"\[[^\]]{0,200}\]"  # may span lines, e.g. \begin{itemize}[...] settings; still bounded


# ---------- reading the source ----------

def _decode(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    if text.count("\ufffd") > max(5, len(text) // 200):  # many bad bytes: probably latin-1, not utf-8
        text = data.decode("latin-1")
    return text


def _strip_comments(text: str) -> str:
    # an odd number of backslashes before % escapes it; an even number (e.g. a "\\" line break) does not
    return re.sub(r"(?<!\\)((?:\\\\)*)%[^\n]*", r"\1", text)


def _norm(name: str) -> str:
    name = name.replace("\\", "/").strip()
    if not name:
        return ""
    return posixpath.normpath(name).removeprefix("./").lstrip("/")  # normpath folds "a/../b" (subfiles use ../)


class _TooBig(Exception):
    pass


class _LimitedReader:
    """File-like wrapper that raises once more than `limit` bytes have been read from it."""

    def __init__(self, fileobj, limit: int):
        self._f, self._left = fileobj, limit

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._left + 1
        data = self._f.read(min(size, self._left + 1))
        self._left -= len(data)
        if self._left < 0:
            raise _TooBig
        return data


def _read_tex_files(folder: Path) -> dict[str, str]:
    """name -> comment-free text of every .tex file in the source; empty when there is no usable source."""
    tar_path, gz_path = folder / "source.tar.gz", folder / "source.gz"  # not source.* : source.none must not match
    try:
        if tar_path.exists():
            files, total = {}, 0
            try:
                # streaming mode over a byte-limited reader: members are read in memory, never extracted, and
                # skipped members still count because they are decompressed to reach the next header
                with gzip.open(tar_path, "rb") as gz, \
                        tarfile.open(fileobj=_LimitedReader(gz, MAX_TOTAL_BYTES + TAR_SLACK_BYTES), mode="r|") as tar:
                    for count, member in enumerate(tar):
                        total += max(member.size, 0)
                        if count >= MAX_MEMBERS or total > MAX_TOTAL_BYTES:
                            log.warning("LaTeX source in %s is too large; reading only part of it", folder)
                            break
                        if not (member.isfile() and member.name.lower().endswith(".tex")):
                            continue
                        if member.size > MAX_TEX_BYTES:
                            log.warning("skipping oversized %s in %s", member.name, folder)
                            continue
                        files[_norm(member.name)] = _decode(tar.extractfile(member).read())
            except _TooBig:
                log.warning("LaTeX source in %s decompresses to too much data; using what was read", folder)
        elif gz_path.exists():
            data = zlib.decompressobj(wbits=31).decompress(gz_path.read_bytes(), MAX_TEX_BYTES + 1)
            if len(data) > MAX_TEX_BYTES:
                log.warning("source.gz in %s is too large; ignoring it", folder)
                return {}
            files = {"main.tex": _decode(data)}
        else:
            return {}
    except (OSError, EOFError, tarfile.TarError, zlib.error, MemoryError) as e:
        log.warning("could not read LaTeX source in %s: %s", folder, e)
        return {}
    return {name: _strip_comments(text) for name, text in files.items()}


def _basenames(files: dict[str, str]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for n in files:
        base = PurePosixPath(n).name
        index.setdefault(base, []).append(n)
        if base.endswith(".tex"):
            index.setdefault(base[:-4], []).append(n)
    return index


def _lookup(files: dict[str, str], by_base: dict[str, list[str]], target: str, here: str = "") -> str | None:
    """The file a \\input-like command names: as written, then relative to `here` (the including file's folder),
    then by its base name when only one file has it."""
    target = _norm(target)
    if not target:
        return None
    tried = [target] + ([_norm(f"{here}/{target}")] if here else [])
    for base in tried:
        for name in (base, base + ".tex"):
            if name in files:
                return name
    matches = by_base.get(PurePosixPath(target).name, [])
    return matches[0] if len(matches) == 1 else None


def _new_budget() -> dict:
    return {"chars": 0, "ops": 0, "warned": False}


# Commands that pull in another file. Group 1: \\input{x}, \\include{x}, \\subfile{x}, \\InputIfFileExists{x}{..}{..}
# (its other two groups are left to the text cleanup). Group 2: a brace-less \\input x, whose name ends at a space;
# (?![A-Za-z@]) keeps \\inputenc and \\inputminted out. Groups 3 and 4: \\import{dir}{file} and its kin from the
# import package; the sub- forms are relative to the including file's folder.
_INCLUDE = re.compile(
    r"\\(?:input|include|subfile|InputIfFileExists)\s*\{([^{}]*)\}"
    r"|\\input(?![A-Za-z@])[ \t]*([^\s{}\\%]+)"
    r"|\\((?:sub)?(?:import|inputfrom|includefrom))\*?\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
# a child of the subfiles package (or a standalone figure) is a whole document of its own: only its body is inlined,
# and it is never the main file
_CHILD_CLASS = re.compile(r"\\documentclass\s*(?:\[[^\]]{0,500}\])?\s*\{\s*(?:subfiles|standalone)\s*\}")
_DOC_OPEN, _DOC_CLOSE = "\\begin{document}", "\\end{document}"


def _child_body(text: str) -> str:
    """An included file's text; for a file with its own \\begin{document}, only what is between that and the end."""
    start = text.find(_DOC_OPEN)
    if start < 0:
        return text
    end = text.find(_DOC_CLOSE, start)
    return text[start + len(_DOC_OPEN):end if end >= 0 else len(text)]


def _inline(files: dict[str, str], main: str, by_base: dict[str, list[str]], budget: dict | None = None) -> str:
    """Expand \\input/\\include/\\subfile/\\import recursively; a shared budget stops repeated includes from
    multiplying the text."""
    budget = budget if budget is not None else _new_budget()

    def expand(name: str, stack: tuple[str, ...], text: str) -> str:
        parent = str(PurePosixPath(name).parent)
        here = "" if parent == "." else parent

        def repl(m: re.Match) -> str:
            if budget["ops"] >= MAX_INLINE_OPS or budget["chars"] >= MAX_INLINE_CHARS:
                if not budget["warned"]:
                    budget["warned"] = True
                    log.warning("\\input expansion budget exhausted; dropping further includes")
                return ""
            budget["ops"] += 1  # every match is charged, found or not
            if m.group(3):  # \\import{dir}{file}: dir is from the main file's folder, \\subimport's from this one's
                folder, target = m.group(4).strip(), m.group(5).strip()
                target = f"{folder.rstrip('/')}/{target}" if folder else target
                found = _lookup(files, by_base, target, here if m.group(3).startswith("sub") else "")
            else:
                found = _lookup(files, by_base, (m.group(1) if m.group(1) is not None else m.group(2)).strip(), here)
            if found is None or found in stack or len(stack) > MAX_INPUT_DEPTH:  # missing, cycle or too deep
                return ""
            budget["chars"] += len(files[found])
            return "\n" + expand(found, stack + (found,), _child_body(files[found])) + "\n"

        return _INCLUDE.sub(repl, text)

    return expand(main, (main,), files[main])


def _find_main(files: dict[str, str]) -> tuple[str, str] | None:
    """The main file and its text with \\input/\\include expanded; None when no file has a \\documentclass."""
    candidates = [n for n, t in files.items() if r"\documentclass" in t]
    # a subfiles child names the main file in its class options and is not the paper; keep them only if alone
    candidates = [n for n in candidates if not _CHILD_CLASS.search(files[n])] or candidates
    if not candidates:
        return None
    by_base = _basenames(files)
    for preferred in _PREFERRED_MAIN:
        for n in sorted(candidates):
            if PurePosixPath(n).name.lower() == preferred:
                return n, _inline(files, n, by_base)
    # the real paper is the one that pulls in the most text (a bundled style-guide example can be longer on its own);
    # only the largest few files are tried, sharing one inlining budget
    budget = _new_budget()
    best: tuple[str, str] | None = None
    for n in sorted(candidates, key=lambda n: len(files[n]), reverse=True)[:MAX_MAIN_CANDIDATES]:
        text = _inline(files, n, by_base, budget)
        if best is None or len(text) > len(best[1]):
            best = n, text
    return best


def _replace_pairs(text: str, opener: re.Pattern, closer, fn) -> str:
    """Replace each opener...closer span with fn(match, inner). Linear: when a closer is missing the opener is
    left alone, and later openers needing the same closer are not searched for again."""
    out, pos, missing = [], 0, set()
    for m in opener.finditer(text):
        close = closer(m)
        if m.start() < pos or close in missing:
            continue
        end = text.find(close, m.end())
        if end < 0:
            missing.add(close)
            continue
        out += [text[pos:m.start()], fn(m, text[m.end():end])]
        pos = end + len(close)
    out.append(text[pos:])
    return "".join(out)


_MACRO_DEF = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*\{?\\([A-Za-z]+)\}?\s*(?=[{\[])"
                        r"|\\def\s*\\([A-Za-z]+)\s*(?=\{)")
_MACRO_USE = re.compile(r"\\([A-Za-z]+)(\{\})?")
MAX_MACROS = 2_000  # definitions looked at, counting repeats
MAX_MACRO_BODY = 200
_MACRO_SCAN = 500  # give up looking for the closing brace of a definition after this many characters


def _short_body(text: str, pos: int) -> str | None:
    """Body of the {...} group at pos if it closes within MAX_MACRO_BODY characters, else None."""
    depth = 0
    for i in range(pos, min(len(text), pos + _MACRO_SCAN)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[pos + 1:i] if i - pos - 1 <= MAX_MACRO_BODY else None
    return None


def _expand_macros(text: str) -> str:
    """Substitute the paper's own short argument-free macros, e.g. \\newcommand{\\model}{NPI}, so names and titles
    read well. Work and output are bounded: a hostile source cannot make the text grow past MAX_BODY_CHARS."""
    macros: dict[str, str] = {}
    for attempts, m in enumerate(_MACRO_DEF.finditer(text)):
        if attempts >= MAX_MACROS:
            break
        name = m.group(1) or m.group(2)
        if name in macros or not text.startswith("{", m.end()):  # "[" would mean the macro takes arguments
            continue
        body = _short_body(text, m.end())
        if body is not None:
            macros[name] = body
    if not macros:
        return text
    for _ in range(2):  # a macro body may use another macro
        out, pos, size = [], 0, len(text)
        for m in _MACRO_USE.finditer(text):
            body = macros.get(m.group(1))
            if body is None:
                continue
            size += len(body) - len(m.group(0))
            if size > MAX_BODY_CHARS:  # stop expanding; the remaining uses stay as written
                break
            out += [text[pos:m.start()], body]
            pos = m.end()
        out.append(text[pos:])
        text = "".join(out)
    return text


_COMMENT_OPEN = re.compile(r"\\begin\{comment\}")
_IFFALSE = re.compile(r"\\iffalse(?![A-Za-z])")
_FI = re.compile(r"\\fi(?![A-Za-z])")


def _drop_hidden(text: str) -> str:
    """Remove what the author switched off and the PDF does not show: \\iffalse ... \\fi and the comment
    environment. Linear: an \\iffalse with no \\fi after it is left alone and ends the search."""
    text = _replace_pairs(text, _COMMENT_OPEN, lambda m: "\\end{comment}", lambda m, inner: " ")
    out, pos = [], 0
    for m in _IFFALSE.finditer(text):
        if m.start() < pos:
            continue
        end = _FI.search(text, m.end())
        if end is None:
            break
        shown = text[m.end():end.start()].partition("\\else")[2]  # \iffalse hidden \else shown \fi
        out += [text[pos:m.start()], " ", shown, " "]
        pos = end.end()
    out.append(text[pos:])
    return "".join(out)


def _body(text: str) -> str:
    """Text between \\begin{document} and \\end{document} without the bibliography (appendices after it stay)."""
    start = re.search(r"\\begin\{document\}", text)
    if start:
        text = text[start.end():]
    end = text.find("\\end{document}")
    if end >= 0:
        text = text[:end]
    text = re.sub(r"\\bibliography(?:style)?\s*\{[^{}]*\}|\\printbibliography(?![A-Za-z])(?:\s*" + _OPT + ")?",
                  "", text)
    text = _replace_pairs(text, re.compile(r"\\begin\{thebibliography\}"),
                          lambda m: "\\end{thebibliography}", lambda m, inner: "")
    return _drop_hidden(text[:MAX_BODY_CHARS])


# ---------- splitting into sections ----------

def _braced(text: str, pos: int) -> tuple[str, int]:
    """Contents of the {...} group whose "{" is at pos, and the index after its closing brace."""
    depth = 0
    for i in range(pos, len(text)):
        escaped = i > 0 and text[i - 1] == "\\"
        if text[i] == "{" and not escaped:
            depth += 1
        elif text[i] == "}" and not escaped:
            depth -= 1
            if depth == 0:
                return text[pos + 1:i], i + 1
    return text[pos + 1:], len(text)


_HEADING = re.compile(r"\\(part|chapter|section|subsection|subsubsection)(\*?)(?:\s*" + _OPT + r")?\s*(?=\{)"
                      r"|\\appendix\b")
_CHAPTER = re.compile(r"\\chapter\*?(?:\s*" + _OPT + r")?\s*\{")


def _number(counters: list[int], first: int, level: int, appendix: bool) -> str:
    """The heading's number, from the top numbered level (chapter in a book, else section) down to its own."""
    parts = [str(c) for c in counters[first:level + 1]]
    if appendix and 1 <= counters[first] <= 26:
        parts[0] = chr(ord("A") + counters[first] - 1)
    return ".".join(parts)


def _split(body: str) -> list[tuple[list[str], str]]:
    """Cut the body at headings into (path, raw text); text before the first heading gets the path ["Introduction"]."""
    pieces: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []  # (level, "number title") for the headings in force
    counters = [0] * len(_LEVELS)
    # with chapters, sections are numbered within them (2.1); without, numbering starts at the section as before
    first = _LEVELS["chapter"] if _CHAPTER.search(body) else _LEVELS["section"]
    appendix = False
    current = ["Introduction"]
    pos = 0

    for m in _HEADING.finditer(body):
        if m.start() < pos:  # inside a title already consumed
            continue
        pieces.append((current, body[pos:m.start()]))
        if m.group(0).startswith(r"\appendix"):
            appendix = True
            counters[first:] = [0] * (len(counters) - first)
            pos = m.end()
            continue
        level = _LEVELS[m.group(1)]
        title_raw, pos = _braced(body, m.end())
        title = clean_text(title_raw)
        if m.group(2) == "" and level >= first:
            counters[level] += 1
            for deeper in range(level + 1, len(counters)):
                counters[deeper] = 0
            element = f"{_number(counters, first, level, appendix)} {title}"
        else:
            element = title
        path = [p for p in path if p[0] < level] + [(level, element)]
        current = [p[1] for p in path]
    pieces.append((current, body[pos:]))
    return pieces


# ---------- LaTeX to text ----------

_MATH_ENVS = "equation|align|gather|multline|eqnarray|displaymath|math"
_MATH_OPEN = re.compile(rf"\\\[|\\\(|\\begin\{{({_MATH_ENVS}\*?)\}}")
_MATH_DOLLARS = re.compile(r"\$\$.+?\$\$|(?<!\\)\$.+?(?<!\\)\$", re.S)
_FLOAT_OPEN = re.compile(r"\\begin\{((?:figure|table|wrapfigure|wraptable|sidewaysfigure|sidewaystable)\*?)\}")
# Commands with one text argument, which stays: \textbf{X} is X. \caption is here for the ones outside a float
# (an algorithm's); a float's own are taken out with it before this.
_FORMATTING = ("textbf|textit|emph|texttt|textsc|textrm|textsf|textsl|textup|textmd|underline|mbox|hbox|fbox"
               "|makebox|framebox|url|nolinkurl|hyperref|textnormal|uppercase|lowercase|MakeUppercase|MakeLowercase"
               "|centerline|paragraph|subparagraph|textsuperscript|textsubscript|textcircled|hl|ul|st|sout|uline"
               "|uwave|caption")
# Commands whose last argument is the text and whose one or two before it are a colour, a link, a size or a
# language: \textcolor{red}{X}, \href{https://...}{X}, \raisebox{-1pt}{X}, \resizebox{\width}{!}{X} are X.
_WRAP_ONE = "textcolor|colorbox|href|hyperlink|hypertarget|foreignlanguage|scalebox|raisebox|parbox|rotatebox|adjustbox"
_WRAP_TWO = "resizebox|fcolorbox"
# Old-style switches that change the font or its size until the group ends: {\bf X} and {\small X} are X.
_SWITCHES = ("bf|it|em|sc|tt|rm|sl|sf|bfseries|mdseries|itshape|upshape|scshape|slshape|rmfamily|sffamily|ttfamily"
             "|normalfont|tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|raggedright"
             "|raggedleft|sloppy|protect")
_NOTES = re.compile(r"\\(?:footnote|footnotetext|thanks)(?![A-Za-z])(?:\s*" + _OPT + r")?\s*\{")
_ENSUREMATH = re.compile(r"\\ensuremath\s*\{")
MAX_NOTE_CHARS = 5_000  # one footnote's text
MAX_ENSUREMATH_CHARS = 500
MAX_GROUP_MISSES = 5  # openers with no closing brace in reach that are looked at: each costs a scan
_CITE = r"\\(?:cite[a-zA-Z]*|nocite|parencite|textcite)\*?(?:\s*" + _OPT + r"){0,4}\s*\{[^{}]*\}"
_REF = r"\\(?:ref|eqref|autoref|cref|Cref|pageref|nameref|vref)\*?\s*\{[^{}]*\}"


def _dollars(inner: str) -> str:
    inner = re.sub(r"\\label\{[^{}]*\}", "", inner)
    return "$" + " ".join(inner.split()) + "$"


def _math_closer(m: re.Match) -> str:
    return {"\\[": "\\]", "\\(": "\\)"}.get(m.group(0)) or "\\end{" + m.group(1) + "}"


# ---------- tables ----------

# The environments that hold table rows. array is left out: it is nearly always a matrix inside math.
_TABULARS = r"tabular\*?|tabularx|tabulary|longtable\*?|supertabular\*?|xtabular\*?"
_TAB_TOKEN = re.compile(r"\\(begin|end)\s*\{(" + _TABULARS + r")\}")
_TAB_WIDTH = {"tabular*", "tabularx", "tabulary", "supertabular*", "xtabular*"}  # a width before the column spec
# Rules and spacing between rows: dropped. Each has its own argument shape, so a cell like {\bf A} after \hline stays.
_TAB_RULES = re.compile(
    r"\\(?:hline|hdashline|endhead|endfirsthead|endfoot|endlastfoot|morecmidrules)(?![A-Za-z])"
    r"|\\(?:toprule|midrule|bottomrule|addlinespace)(?![A-Za-z])(?:\s*\[[^\]\n]{0,50}\])?"
    r"|\\(?:cline|hhline|rowcolor|cellcolor|cmidrule)(?![A-Za-z])\s*(?:\[[^\]\n]{0,50}\])?\s*(?:\([^)\n]{0,20}\))?"
    r"\s*\{[^{}]{0,100}\}"
    r"|\\specialrule\s*(?:\{[^{}]{0,50}\}\s*){3}"
    r"|\\rule\s*(?:\[[^\]\n]{0,50}\])?\s*(?:\{[^{}]{0,50}\}\s*){2}")
_TAB_SPAN = re.compile(r"\\(multicolumn|multirow|makecell|shortstack|thead|caption)\*?(?![A-Za-z])\s*")
_SPAN_ARGS = {"multicolumn": "mm", "multirow": "ommo"}  # the arguments before the cell text; others: one [..]
MAX_TABLE_CHARS = 4_000  # one table's text: a huge results table must not crowd out the prose around it
MAX_TABLE_TOKENS = 2_000
# A converted table is marked so a float can keep it with its caption; the marks are removed after that.
_ROWS_OPEN, _ROWS_CLOSE = "\x01", "\x02"


def _skip_args(text: str, pos: int, shape: str) -> int:
    """Index after the arguments at pos: shape has "o" for an optional [..] and "m" for a {..} group."""
    for kind in shape:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if kind == "o":
            if text.startswith("[", pos):
                end = text.find("]", pos, pos + 200)
                pos = end + 1 if end >= 0 else pos
        elif text.startswith("{", pos):
            pos = _braced(text, pos)[1]
    return pos


def _spans(text: str) -> str:
    """\\multicolumn{n}{spec}{X}, \\multirow[pos]{n}{width}[fix]{X}, \\makecell[c]{X} and a longtable's \\caption{X}
    become X (a \\\\ inside X stays inside its brace group, so it does not end the row)."""
    out, pos = [], 0
    for m in _TAB_SPAN.finditer(text):
        if m.start() < pos:
            continue
        at = _skip_args(text, m.end(), _SPAN_ARGS.get(m.group(1), "o"))
        if at >= len(text):  # an argument never closed: the rest stays as it is (and is not scanned again)
            break
        if not text.startswith("{", at):
            continue
        cell, end = _braced(text, at)
        out += [text[pos:m.start()], cell]
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _rows(text: str) -> list[list[str]]:
    """Cut a table body into rows at \\\\ and cells at &, but not inside braces (\\makecell{a \\\\ b}) or at \\&."""
    rows, cells, cell, depth, i = [], [], [], 0, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            if depth == 0 and text.startswith("\\\\", i):
                cells.append("".join(cell))
                rows.append(cells)
                cells, cell = [], []
                i = _skip_args(text, i + 2, "o")
                continue
            cell.append(text[i:i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "&" and depth == 0:
            cells.append("".join(cell))
            cell = []
            i += 1
            continue
        cell.append(ch)
        i += 1
    cells.append("".join(cell))
    rows.append(cells)
    return rows


def _table_text(name: str, inner: str) -> str:
    """A tabular's rows as plain lines, cells joined by spaces so they read as the PDF's words do."""
    body = inner[_skip_args(inner, 0, "omm" if name in _TAB_WIDTH else "om"):]  # position, width, column spec
    body = _spans(_TAB_RULES.sub(" ", body.replace("\\tabularnewline", "\\\\")))
    lines = [" ".join(c.strip() for c in row if c.strip()) for row in _rows(body)]
    text = "\n".join(line for line in lines if line)[:MAX_TABLE_CHARS]
    return f"\n{_ROWS_OPEN}{text}{_ROWS_CLOSE}\n"


def _tables(text: str) -> str:
    """Every tabular-like environment turned into its rows, inner ones first. Linear: one pass over the begin and
    end markers with a stack; an end that matches no open table is left alone, and so is an unclosed begin."""
    levels: list[list[str]] = [[]]
    stack: list[re.Match] = []
    pos = 0
    for count, t in enumerate(_TAB_TOKEN.finditer(text)):
        if count >= MAX_TABLE_TOKENS:
            break
        if t.group(1) == "begin":
            levels[-1].append(text[pos:t.start()])
            stack.append(t)
            levels.append([])
            pos = t.end()
        elif stack and stack[-1].group(2) == t.group(2):
            levels[-1].append(text[pos:t.start()])
            opener, inner = stack.pop(), "".join(levels.pop())
            levels[-1].append(_table_text(opener.group(2), inner))
            pos = t.end()
    levels[-1].append(text[pos:])
    while stack:  # unclosed: put the opener back as it was
        opener, inner = stack.pop(), "".join(levels.pop())
        levels[-1].append(opener.group(0) + inner)
    return "".join(levels[0])


def _captions(m: re.Match, inner: str) -> str:
    """Keep the \\caption{} text of a figure, and of a table also its rows, in the order they come."""
    keep_rows = "table" in m.group(1)
    found, pos = [], 0
    for c in re.finditer(r"\\caption\*?(?:\s*" + _OPT_ML + r")?\s*(?=\{)", inner):
        if c.start() < pos:
            continue
        cap, pos = _braced(inner, c.end())
        found.append((c.start(), cap))
    if keep_rows:
        found += [(r.start(), r.group(1)) for r in re.finditer(f"{_ROWS_OPEN}([^{_ROWS_CLOSE}]*){_ROWS_CLOSE}", inner)]
    out = [text for _, text in sorted(found, key=lambda f: f[0])]
    return "\n\n" + "\n\n".join(out) + "\n\n" if out else "\n\n"


# Environments whose opener takes a width or a setting in braces, which is not text:
# \begin{minipage}[t]{0.5\textwidth}
_BOXES = re.compile(r"\\begin\s*\{(?:minipage|multicols\*?|adjustbox|subfigure|subtable|tabular\*|tabularx|tabulary"
                    r"|wrapfigure|wraptable)\}(?:\s*" + _OPT_ML + r"){0,3}"
                    r"\s*\{[^{}]{0,200}(?:\{[^{}]{0,200}\}[^{}]{0,200}){0,5}\}")


# ---------- accents, symbols, footnotes and pseudocode ----------

_COMBINING = {"`": "\u0300", "'": "\u0301", "^": "\u0302", "~": "\u0303", '"': "\u0308", "=": "\u0304",
              ".": "\u0307", "u": "\u0306", "v": "\u030c", "H": "\u030b", "c": "\u0327", "k": "\u0328",
              "r": "\u030a", "d": "\u0323", "b": "\u0331"}
_DOTLESS = r"\\[ij](?![A-Za-z])"
_LETTER = r"[^\W\d_]"
# \"o, \"{o}, \'{\i}, \"\i (which takes the space after it) and \v{c}; a letter-named accent needs its braces, so
# that a macro of the paper's own called \c or \d is left alone. \t{oo} is a tie: the letters stay.
_ACCENT = re.compile(
    r"\\(?:([`'^~\"=.])(?:\{\s*(" + _DOTLESS + "|" + _LETTER + r")\s*\}|(" + _DOTLESS + r")[ \t]?"
    r"|(" + _LETTER + r"))"
    r"|([uvHckrdb])\s*\{\s*(" + _DOTLESS + "|" + _LETTER + r")\s*\}"
    r"|t\s*\{\s*([A-Za-z]{2})\s*\})")


def _accented(m: re.Match) -> str:
    """The accented letter as one character; the bare letter when Unicode has no such letter."""
    if m.group(7):
        return m.group(7)
    base = (m.group(2) or m.group(3) or m.group(4) or m.group(6)).strip().lstrip("\\")  # \i and \j lose their dot
    made = unicodedata.normalize("NFC", base + _COMBINING[m.group(1) or m.group(5)])
    return made if len(made) == 1 else base


_TILDE, _BACKSLASH = "\x03", "\x04"  # stand-ins for a literal ~ and \, put back when the cleanup is over
# Letters: like TeX, they take the space after them (stra\ss e is one word); \ss{} keeps it.
_LETTERS = {"o": "ø", "O": "Ø", "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "aa": "å", "AA": "Å", "ss": "ß",
            "l": "ł", "L": "Ł", "i": "i", "j": "j"}
# Symbols and logos. The space after one is kept: "\LaTeX is" reads better as two words than as TeX would set it.
_SYMBOLS = {"ldots": "...", "dots": "...", "textellipsis": "...", "S": "§", "P": "¶", "dag": "†", "textdagger": "†",
            "ddag": "‡", "textdaggerdbl": "‡", "copyright": "©", "textcopyright": "©", "pounds": "£",
            "textsterling": "£", "texteuro": "€", "euro": "€", "textregistered": "®", "texttrademark": "™",
            "textdegree": "°", "textpercent": "%", "textbullet": "•", "textendash": "–", "textemdash": "—",
            "textquoteleft": "'", "textquoteright": "'", "textquotesingle": "'", "lq": "'", "rq": "'",
            "textquotedblleft": '"', "textquotedblright": '"', "textasciicircum": "^", "textbar": "|",
            "textless": "<", "textgreater": ">", "textunderscore": "_", "textdollar": "$", "slash": "/",
            "LaTeX": "LaTeX", "TeX": "TeX", "BibTeX": "BibTeX", "textasciitilde": _TILDE,
            "textbackslash": _BACKSLASH}
_SYMBOL = re.compile(r"\\(" + "|".join(sorted(_SYMBOLS | _LETTERS, key=len, reverse=True))
                     + r")(?![A-Za-z])(\{\}|[ \t]*)")


def _symbol(m: re.Match) -> str:
    if m.group(1) in _LETTERS:
        return _LETTERS[m.group(1)]
    return _SYMBOLS[m.group(1)] + ("" if m.group(2) == "{}" else m.group(2))


def _note(inner: str, after: str) -> str:
    """A footnote's text in brackets, apart from the word before it: "use\\footnote{See the appendix.}" is
    "use (See the appendix.)", where joined on it made "useSee" and neither word could be searched for."""
    inner = inner.strip()
    if not inner:
        return " "
    return f" ({inner})" + ("" if after and after in ".,;:!?)" else " ")


def _groups(text: str, opener: re.Pattern, limit: int, fn) -> str:
    """Each opener{X} replaced by fn(X, the character after it), whatever X holds: the closing brace is found by
    counting. Bounded: a group that does not close within limit characters stays, and a few of those end it."""
    out, pos, misses = [], 0, 0
    for m in opener.finditer(text):
        if m.start() < pos:
            continue
        end = _group_end(text, m.end() - 1, limit)
        if end is None:
            misses += 1
            if misses >= MAX_GROUP_MISSES:
                break
            continue
        out += [text[pos:m.start()], fn(text[m.end():end], text[end + 1:end + 2])]
        pos = end + 1
    out.append(text[pos:])
    return "".join(out)


# Pseudocode of the algorithmicx and algorithmic packages (\If{..} and \IF{..}), worded as the PDF prints it.
_ALGO_OPEN = re.compile(r"\\begin\{algorithmic\}(?:\s*" + _OPT + r")?")
_ALGO_WORDS = {"State": "", "Statex": "", "Require": "Require:", "Ensure": "Ensure:", "If": "if",
               "ElsIf": "else if", "Else": "else", "EndIf": "end if", "While": "while", "EndWhile": "end while",
               "For": "for", "ForAll": "for all", "EndFor": "end for", "Loop": "loop", "EndLoop": "end loop",
               "Repeat": "repeat", "Until": "until", "Function": "function", "EndFunction": "end function",
               "Procedure": "procedure", "EndProcedure": "end procedure", "Return": "return", "Comment": "▷",
               "Call": ""}
_ALGO_AFTER = {"If": " then", "ElsIf": " then", "While": " do", "For": " do", "ForAll": " do"}
_ALGO_KEY = {spelling: name for name in _ALGO_WORDS for spelling in (name, name.upper())}
_ALGO_CONDITION = re.compile(r"\\(" + "|".join(s for s, n in _ALGO_KEY.items() if n in _ALGO_AFTER)
                             + r")(?![A-Za-z])\s*\{([^{}]*)\}")
_ALGO_NAMED = re.compile(r"\\(Function|FUNCTION|Procedure|PROCEDURE|Call|CALL)(?![A-Za-z])\s*\{([^{}]*)\}"
                         r"\s*\{([^{}]*)\}")
_ALGO_WORD = re.compile(r"\\(" + "|".join(sorted(_ALGO_KEY, key=len, reverse=True)) + r")(?![A-Za-z])")


def _pseudocode(inner: str) -> str:
    """\\If{c} is "if c then", \\Function{Run}{x} is "function Run(x)", \\EndWhile is "end while" and
    \\Comment{c} is "▷ c". A condition that holds braces of its own keeps its keyword and goes without the
    closing word."""
    inner = _ALGO_CONDITION.sub(
        lambda m: f" {_ALGO_WORDS[_ALGO_KEY[m.group(1)]]} {m.group(2)}{_ALGO_AFTER[_ALGO_KEY[m.group(1)]]} ", inner)
    inner = _ALGO_NAMED.sub(lambda m: f" {_ALGO_WORDS[_ALGO_KEY[m.group(1)]]} {m.group(2)}({m.group(3)}) ", inner)
    return " " + _ALGO_WORD.sub(lambda m: f" {_ALGO_WORDS[_ALGO_KEY[m.group(1)]]} ", inner) + " "


_LINE_BREAK = re.compile(r"\\\\\*?(?:[ \t]*\[-?[\d.]+\s*(?:pt|em|ex|mm|cm|in|bp|pc)\])?")  # \\ and \\[2pt]
_GAPS = re.compile(r"\\(?:noindent|xspace|centering|maketitle|newpage|clearpage|pagebreak|bigskip|medskip|smallskip"
                   r"|par|indent|newline|linebreak|break|relax|quad|qquad|enspace|enskip|thinspace|hfill|vfill)"
                   r"(?![A-Za-z])\s*")
_SWITCH = re.compile(rf"\\(?:{_SWITCHES})(?![A-Za-z])\s*")
_MARK = re.compile(r"\\footnotemark(?![A-Za-z])(?:\s*" + _OPT + r")?")
# Commands that print nothing, with their arguments: spacing, colour changes, lengths and counters.
_SILENT = re.compile(
    r"\\(?:vspace|hspace|vskip|hskip|[hv]?phantom)\*?\s*\{[^{}]*\}"
    r"|\\(?:color|pagecolor)\s*(?:" + _OPT + r")?\s*\{[^{}]*\}"
    r"|\\(?:setlength|addtolength)\s*(?:\{\s*\\[A-Za-z@]+\s*\}|\\[A-Za-z@]+)\s*\{[^{}]*\}"
    r"|\\(?:setcounter|addtocounter)\s*\{[^{}]*\}\s*\{[^{}]*\}"
    r"|\\definecolor\s*(?:\{[^{}]*\}\s*){3}")
# A macro (re)defined in the body, like \renewcommand*{\small}{\footnotesize}: the definition prints nothing.
_DEFINITION = re.compile(r"\\(?:re)?newcommand\*?\s*(?:\{\s*\\[A-Za-z@]+\s*\}|\\[A-Za-z@]+)(?:\s*" + _OPT
                         + r"){0,2}\s*\{[^{}]*\}")
_ARG = r"\s*\{[^{}]*\}"
_OPTS = r"(?:\s*" + _OPT + r"){0,2}"
_UNWRAP = re.compile(rf"\\(?:{_FORMATTING})\*?{_OPTS}\s*\{{([^{{}}]*)\}}")
_UNWRAP_ONE = re.compile(rf"\\(?:{_WRAP_ONE})\*?{_OPTS}{_ARG}{_OPTS}\s*\{{([^{{}}]*)\}}")
_UNWRAP_TWO = re.compile(rf"\\(?:{_WRAP_TWO})\*?{_OPTS}{_ARG}{_ARG}\s*\{{([^{{}}]*)\}}")
_TEX_OR_PDF = re.compile(r"\\texorpdfstring\s*\{([^{}]*)\}" + _ARG)  # the first is what the paper prints
_ENQUOTE = re.compile(r"\\enquote\*?\s*\{([^{}]*)\}")
_NOTE_INNER = re.compile(_NOTES.pattern + r"([^{}]*)\}")
_GROUP = re.compile(r"\{([^{}]*)\}")
_ARG_BEFORE = re.compile(r"(?:\\[A-Za-z@]+\*?|[\]}])\s*$")  # what comes before a group that is an argument
_ARG_REACH = 60  # how far back from a "{" a command name is looked for
_GLUED = re.compile(r"(\\[A-Za-z@]+\*?(?:" + _OPT + r")?)(?=\{)")
_THIN_SPACE = re.compile(r"\\[ \t\n,;:]")
_NO_SPACE = re.compile(r"\\[!/@-]")


def _bare(m: re.Match) -> str:
    """A group that is no command's argument, like {\\bf X} once the \\bf is gone, is its contents."""
    before = m.string[max(0, m.start() - _ARG_REACH):m.start()]
    return m.group(0) if _ARG_BEFORE.search(before) else m.group(1)


def clean_text(raw: str) -> str:
    """Light LaTeX-to-text: math kept as $...$, citations and refs replaced, accents and symbols as characters,
    formatting, font and colour commands unwrapped, footnotes in brackets, tables as rows of words."""
    text = _replace_pairs(_tables(raw), _FLOAT_OPEN, lambda m: "\\end{" + m.group(1) + "}", _captions)
    text = text.replace(_ROWS_OPEN, " ").replace(_ROWS_CLOSE, " ")  # a table outside a float keeps its rows
    maths: list[str] = []

    def stash(inner: str) -> str:
        maths.append(_dollars(inner))
        return f"\x00{len(maths) - 1}\x00"

    # protect math from the rewrites below
    text = _replace_pairs(text, _MATH_OPEN, _math_closer, lambda m, inner: stash(inner))
    text = _MATH_DOLLARS.sub(lambda m: stash(m.group(0).strip("$") if m.group(0).startswith("$$") else m.group(0)[1:-1]),
                             text)
    text = _groups(text, _ENSUREMATH, MAX_ENSUREMATH_CHARS, lambda inner, after: stash(inner))
    # line breaks and escaped braces go first: after this a backslash starts a command and a brace opens a group
    text = re.sub(r"\\[{}]", "", _LINE_BREAK.sub(" ", text))
    text = _replace_pairs(text, _ALGO_OPEN, lambda m: "\\end{algorithmic}", lambda m, inner: _pseudocode(inner))
    text = re.sub(r"\\label\s*\{[^{}]*\}", "", text)
    text = re.sub(_CITE, "[cite]", text)
    text = re.sub(_REF, "?", text)
    text = _DEFINITION.sub(" ", text)
    for _ in range(2):  # twice: an accent on an accented letter, \d{\^a}
        text = _ACCENT.sub(_accented, text)
    text = text.replace("\\~{}", _TILDE).replace("\\^{}", "^")
    text = _SYMBOL.sub(_symbol, text)
    text = _SWITCH.sub("", _GAPS.sub(" ", text))
    text = _SILENT.sub(" ", _MARK.sub("", text))
    text = re.sub(r"\\item\b\s*(?:" + _OPT_ML + r")?", "\n- ", text)
    text = _BOXES.sub(" ", text)
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}(?:" + _OPT_ML + r")?", " ", text)
    text = _groups(text, _NOTES, MAX_NOTE_CHARS, _note)
    for _ in range(MAX_UNWRAP_PASSES):  # innermost first, so nested macros unwrap
        new = _UNWRAP_TWO.sub(r"\1", _UNWRAP_ONE.sub(r"\1", _UNWRAP.sub(r"\1", text)))
        new = _ENQUOTE.sub(r'"\1"', _TEX_OR_PDF.sub(r"\1", new))
        new = _NOTE_INNER.sub(lambda m: _note(m.group(1), m.string[m.end():m.end() + 1]), new)
        new = _GROUP.sub(_bare, new)
        if new == text:
            break
        text = new
    text = text.replace("~", " ").replace("``", '"').replace("''", '"')
    text = _NO_SPACE.sub("", _THIN_SPACE.sub(" ", text))
    text = re.sub(r"\\([%&_#$])", r"\1", text)
    # a command this does not know keeps its name, apart from its arguments' words: \figref{pull} is "\figref pull"
    text = _GLUED.sub(r"\1 ", text).replace("}{", " ").replace("{", "").replace("}", "")
    text = re.sub(r"\x00(\d+)\x00", lambda m: maths[int(m.group(1))], text)
    return " ".join(text.replace(_TILDE, "~").replace(_BACKSLASH, "\\").split())


# ---------- entry point ----------

_ABS_OPEN, _ABS_CLOSE = "\\begin{abstract}", "\\end{abstract}"


def _abstract_span(body: str) -> tuple[int, int] | None:
    """(start of the opener, start of the closer) of the first \\begin{abstract} that has a closer, else None.
    Linear: each marker is searched forward only, and a missing closer ends the search."""
    start = body.find(_ABS_OPEN)
    if start < 0:
        return None
    close = body.find(_ABS_CLOSE, start + len(_ABS_OPEN))
    return (start, close) if close >= 0 else None

# Journal classes (Springer, MDPI, A&A and others) give the abstract as \abstract{...}, in the body or in the
# preamble, instead of the environment. A&A's has five groups: \abstract{context}{aims}{methods}{results}{conclusions}.
_ABS_MACRO = re.compile(r"\\abstract\s*\{")
_ABS_DEFINED = re.compile(r"\\(?:(?:re)?newcommand|providecommand|def|edef|gdef|let)\*?\s*\{?\s*$")
_NEXT_GROUP = re.compile(r"\s*\{")
MAX_ABSTRACT_TRIES = 5  # openers looked at: a file of unclosed ones must not cost a scan each
MAX_ABSTRACT_GROUPS = 6


def _group_end(text: str, pos: int, limit: int) -> int | None:
    """Index of the brace that closes the group opened at pos, or None when it is not within limit characters."""
    depth, i, stop = 0, pos, min(len(text), pos + limit)
    while i < stop:
        ch = text[i]
        if ch == "\\":  # an escaped character, \{ and \} among them
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _abstract_macro(text: str) -> tuple[int, int, str] | None:
    """(start, end, contents) of the first \abstract{...} that is a use of the macro, not a definition of it
    (\renewcommand\abstract{...}); its groups are joined. None when there is none or it never closes."""
    for tries, m in enumerate(_ABS_MACRO.finditer(text)):
        if tries >= MAX_ABSTRACT_TRIES:
            break
        if _ABS_DEFINED.search(text, max(0, m.start() - 40), m.start()):
            continue
        groups, at = [], m.end() - 1
        while len(groups) < MAX_ABSTRACT_GROUPS:
            end = _group_end(text, at, MAX_SECTION_CHARS)
            if end is None:
                break
            groups.append(text[at + 1:end])
            following = _NEXT_GROUP.match(text, end + 1)
            if not following:
                break
            at = following.end() - 1
        if groups and "#1" not in groups[0]:
            return m.start(), at if end is None else end + 1, "\n\n".join(groups)
    return None


def latex_sections(folder: Path) -> list[tuple[list[str], str]]:
    """(path, text) for each non-empty section; empty when the paper has no usable LaTeX source."""
    files = _read_tex_files(folder)
    found = _find_main(files)
    if found is None:
        return []
    expanded = _expand_macros(found[1])
    body = _body(expanded)

    sections: list[tuple[list[str], str]] = []
    abstract = _abstract_span(body)
    if abstract:
        sections.append((["Abstract"], clean_text(body[abstract[0] + len(_ABS_OPEN):abstract[1]])))
        body = body[:abstract[0]] + body[abstract[1] + len(_ABS_CLOSE):]
    else:
        macro = _abstract_macro(body)
        if macro:
            body = body[:macro[0]] + body[macro[1]:]  # so it is not read again as the text before the first section
        else:
            opening = expanded.find("\\begin{document}")
            macro = _abstract_macro(expanded[:opening][:MAX_BODY_CHARS]) if opening > 0 else None
        text = clean_text(macro[2][:MAX_SECTION_CHARS]) if macro else ""
        if text:
            sections.append((["Abstract"], text))
    for i, (path, raw) in enumerate(_split(body)):
        text = clean_text(raw[:MAX_SECTION_CHARS])
        if i == 0 and "\\" in text:  # title/author blocks and publisher macros, not prose
            continue
        sections.append((path, text))
    return [(p, t) for p, t in sections if t]
