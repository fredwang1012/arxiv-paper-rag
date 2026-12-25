"""The daily digest: the papers newly submitted to chosen arXiv categories, kept as one file a day.

A digest starts where the last one with the same choice ended, so a weekend or a missed day loses nothing (up to a
week back). The first one covers the day before the newest paper: arXiv lists a paper only once it is announced, so
"the last 24 hours by the clock" would often hold nothing. arXiv is asked for the newest papers first, a page at a
time, 3 seconds apart.
"""
import json
import os
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from app import arxiv, library
from app.config import settings

# cs.RO, stat.ML, hep-th, cond-mat.mes-hall: nothing else reaches the query
_CATEGORY = re.compile(r"[a-z][a-z-]{1,20}(?:\.[A-Za-z][A-Za-z-]{1,10})?")
_KEYWORD = re.compile(r"[^\W_]+(?:[ -][^\W_]+)*")  # words, spaces and hyphens: it is sent inside quotes
MAX_CATEGORIES = MAX_KEYWORDS = 10
MAX_KEYWORD_CHARS = 60
PAGE = 100  # papers asked for in one request
LIMIT, MAX_LIMIT = 100, 500  # the most papers in one digest: by default, and at all
FIRST, FURTHEST = timedelta(days=1), timedelta(days=7)  # how far back a first digest goes, and any digest
NO_CHOICE = ("no arXiv categories chosen: name some (cs.RO, stat.ML, ...) or set DIGEST_CATEGORIES; "
             "with papers in the library, theirs are used")
_STAMP = "%Y-%m-%dT%H:%M:%SZ"
_FILE = re.compile(r"\d{4}-\d{2}-\d{2}\.json")


def today() -> date:
    return date.today()


def _folder() -> Path:
    return settings.data_dir / "digests"


def _clean(items: list[str], pattern: re.Pattern, most: int, what: str, example: str) -> list[str]:
    if len(items) > most:
        raise ValueError(f"too many: a digest takes at most {most} {what}")
    kept: list[str] = []
    for item in items:
        text = " ".join(str(item).split())
        if len(text) > MAX_KEYWORD_CHARS or not pattern.fullmatch(text):
            raise ValueError(f"not {what}: {text[:MAX_KEYWORD_CHARS]!r} (expected something like {example})")
        if text not in kept:
            kept.append(text)
    return kept


def _library_categories() -> list[str]:
    counts = Counter(m.primary_category for m in library.saved() if _CATEGORY.fullmatch(m.primary_category))
    return [c for c, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))][:MAX_CATEGORIES]


def chosen(categories: list[str] | None = None, keywords: list[str] | None = None) -> tuple[list[str], list[str]]:
    """The categories and keywords a digest is made for: what was passed, else the settings, else (for the
    categories) those of the papers in the library. ValueError when one is malformed or no category is left."""
    categories = categories or settings.digest_categories or _library_categories()
    categories = _clean(categories, _CATEGORY, MAX_CATEGORIES, "an arXiv category", "cs.RO or stat.ML")
    if not categories:
        raise ValueError(NO_CHOICE)
    keywords = settings.digest_keywords if keywords is None else keywords
    return categories, _clean(keywords, _KEYWORD, MAX_KEYWORDS, "a keyword", "imitation learning")


def query(categories: list[str], keywords: list[str]) -> str:
    """The arXiv query: in any of the categories and, with keywords, holding one in its title or abstract."""
    within = " OR ".join(f"cat:{c}" for c in categories)
    if len(categories) > 1:
        within = f"({within})"
    if not keywords:
        return within
    about = " OR ".join(f'ti:"{k}" OR abs:"{k}"' for k in keywords)
    return f"{within} AND ({about})"


def _when(stamp: str) -> datetime:
    return datetime.strptime(stamp, _STAMP).replace(tzinfo=timezone.utc)


def _read(path: Path) -> dict | None:
    """A saved digest, or None when the file is not one."""
    try:
        made = json.loads(path.read_text(encoding="utf-8"))
        if not all(isinstance(p, dict) and isinstance(p.get("id"), str) for p in made["papers"]):
            return None
        for key in ("after", "newest"):
            if made[key] is not None:
                _when(made[key])
        return made if isinstance(made["categories"], list) and isinstance(made["keywords"], list) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _saved() -> list[tuple[str, dict]]:
    """The saved digests that can be read, the latest day first, each with its day."""
    folder = _folder()
    files = folder.iterdir() if folder.is_dir() else []
    names = sorted((p.name for p in files if _FILE.fullmatch(p.name)), reverse=True)
    read = ((name[:-5], _read(folder / name)) for name in names)
    return [(day, made) for day, made in read if made is not None]


def latest() -> dict | None:
    return next((made for _, made in _saved()), None)


def path_of(made: dict) -> Path:
    return _folder() / f"{made['date']}.json"


def _paper(meta: arxiv.PaperMeta, published: str) -> dict:
    return {"id": meta.id, "title": meta.title, "authors": meta.authors, "year": meta.year,
            "category": meta.primary_category, "abstract": meta.abstract, "published": published}


def _same_choice(made: dict, categories: list[str], keywords: list[str]) -> bool:
    """Whether a saved digest was made for these categories and keywords, in any order."""
    return ({str(c) for c in made["categories"]} == set(categories)
            and {str(k).casefold() for k in made["keywords"]} == {k.casefold() for k in keywords})


def make(categories: list[str] | None = None, keywords: list[str] | None = None, limit: int = LIMIT) -> dict:
    """Ask arXiv for the papers submitted since the last digest with this choice, save them as today's digest and
    return it. Making it again on the same day covers the same time again and replaces the file."""
    categories, keywords = chosen(categories, keywords)
    limit = max(1, min(limit, MAX_LIMIT))
    day = today().isoformat()
    last = next((made for made_on, made in _saved() if made_on < day and made["newest"]
                 and _same_choice(made, categories, keywords)), None)
    since = _when(last["newest"]) if last else None
    asked = query(categories, keywords)

    papers: list[dict] = []
    seen: set[str] = set()
    top = cutoff = None
    truncated = False
    for start in range(0, MAX_LIMIT + PAGE, PAGE):
        page = arxiv.newest(asked, start, PAGE)
        for meta, published in page:
            when = _when(published)
            if top is None:
                top = when
                cutoff = max(since, top - FURTHEST) if since else top - FIRST
            if when <= cutoff:
                break
            if meta.id in seen:  # the list moved between two requests
                continue
            if len(papers) == limit:
                truncated = True
                break
            seen.add(meta.id)
            papers.append(_paper(meta, published))
        else:
            if len(page) == PAGE:
                continue
        break

    if top is None or (since and top < since):
        top = since
    made = {"date": day, "made": datetime.now(timezone.utc).strftime(_STAMP), "categories": categories,
            "keywords": keywords, "after": (cutoff or since).strftime(_STAMP) if (cutoff or since) else None,
            "newest": top.strftime(_STAMP) if top else None, "truncated": truncated, "papers": papers}
    _folder().mkdir(parents=True, exist_ok=True)
    part = path_of(made).with_name(path_of(made).name + ".part")
    part.write_text(json.dumps(made, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(part, path_of(made))
    return made
