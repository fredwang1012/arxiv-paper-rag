"""The papers on disk: the fixed reading list, and adding or removing a paper by its arXiv id."""
import gzip
import json
import re
import shutil
import tomllib
import urllib.error

from app import arxiv
from app.arxiv import PaperMeta
from app.config import ROOT

READING_LIST = ROOT / "readinglist.toml"

FETCH_ERRORS = (urllib.error.URLError, OSError, EOFError, gzip.BadGzipFile)  # HTTPError is a URLError
KEPT = "Papers already saved are kept"

# 1706.03762 (five digits from 2015 on, four before) or the older cs/0112017 and math.GT/0309136
_NEW = r"(?P<yymm>\d{4})\.(?P<number>\d{4,5})"
_OLD = r"[a-z][a-z-]*(?:\.[A-Z]{2})?/\d{7}"
_PASTED = re.compile(
    rf"(?i:(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/|arxiv:)?(?P<id>{_NEW}|{_OLD})(?:v\d+)?(?i:\.pdf)?")
NOT_AN_ID = "not an arXiv id (expected one like 1706.03762, or an arxiv.org link)"


class UnknownPaper(LookupError):
    """arXiv has no such paper, or it is not among the downloaded ones."""


class OnReadingList(Exception):
    """The paper is part of the fixed reading list, which the eval's questions are about."""


def reading_list_ids() -> list[str]:
    with READING_LIST.open("rb") as f:
        return [p["id"] for p in tomllib.load(f)["paper"]]


def listed() -> set[str]:
    """The reading list's ids without versions, as papers are stored."""
    return {re.sub(r"v\d+$", "", i) for i in reading_list_ids()}


def normalize_id(text: str) -> str:
    """The versionless arXiv id in what a person might paste: an id, "arXiv:<id>", or an abs or pdf link.

    Anything else raises ValueError, so nothing but a well-formed id reaches a URL or a folder name.
    """
    m = _PASTED.fullmatch(text.strip()) if isinstance(text, str) and len(text) <= 200 else None
    if m and m["yymm"]:
        month_ok = 1 <= int(m["yymm"][2:]) <= 12
        m = m if month_ok and len(m["number"]) == (5 if m["yymm"] >= "1501" else 4) else None
    if not m:
        raise ValueError(NOT_AN_ID)
    return m["id"]


def saved_meta(paper_id: str) -> PaperMeta | None:
    try:
        return PaperMeta(**json.loads((arxiv.paper_dir(paper_id) / "meta.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def _complete(paper_id: str) -> bool:
    folder = arxiv.paper_dir(paper_id)
    return (folder / "paper.pdf").is_file() and any(
        (folder / name).exists() for name in ("source.tar.gz", "source.gz", "source.none"))


def add(text: str) -> tuple[PaperMeta, bool]:
    """Download one paper from arXiv; returns its metadata and whether anything had to be fetched.

    A paper that is already complete on disk costs no request. Network failures are raised as they are
    (FETCH_ERRORS); fetch_failure puts them in words.
    """
    paper_id = normalize_id(text)
    meta = saved_meta(paper_id)
    if meta and _complete(paper_id):
        return meta, False
    if meta is None:
        try:
            (meta,) = arxiv.fetch_meta([paper_id])
        except ValueError as e:
            raise UnknownPaper(f"arXiv has no paper with the id {paper_id}") from e
    arxiv.download(meta)
    return meta, True


def remove(text: str) -> PaperMeta | None:
    """Delete a downloaded paper's folder; returns its metadata when that was still readable."""
    paper_id = normalize_id(text)
    if paper_id in listed():
        raise OnReadingList(f"{paper_id} is on the reading list (readinglist.toml) and cannot be removed")
    folder = arxiv.paper_dir(paper_id)
    if not folder.is_dir():
        raise UnknownPaper(f"{paper_id} is not downloaded")
    meta = saved_meta(paper_id)
    shutil.rmtree(folder)
    return meta or PaperMeta(paper_id, 1, "", [], 0, "", "")


def saved() -> list[PaperMeta]:
    """The details of every paper that has a folder with readable details."""
    root = arxiv.paper_dir("x").parent
    folders = sorted(root.iterdir()) if root.is_dir() else []
    return [m for m in (saved_meta(f.name.replace("_", "/")) for f in folders) if m]


def downloaded() -> set[str]:
    """Ids of the papers that have a folder with readable details."""
    return {m.id for m in saved()}


def fetch_failure(e: BaseException) -> str:
    """One line saying what stopped the fetch: status codes and error classes only, never the response text."""
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (429, 503):
            return f"arXiv is throttling requests (HTTP {e.code}). {KEPT}; try again in a few minutes."
        return f"arXiv answered HTTP {e.code}. {KEPT}."
    if isinstance(e, arxiv.FetchError):
        return f"{e}. {KEPT}; try again in a few minutes."
    if isinstance(e, (EOFError, gzip.BadGzipFile)):
        return f"arXiv sent an incomplete or damaged file. {KEPT}; try again."
    if isinstance(e, OSError) and not isinstance(e, urllib.error.URLError) and e.filename is not None:
        # an OSError that names a file came from saving one (no permission, disk full), not from the network
        return f"Could not write {e.filename} ({e.strerror or type(e).__name__}). {KEPT}."
    return f"arXiv could not be reached ({type(e).__name__}). {KEPT}; try again in a few minutes."
