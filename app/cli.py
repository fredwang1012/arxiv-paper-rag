"""Command line: fetch the reading list, add or remove a paper, list what is new on arXiv, build the index, list the
papers and ask a question."""
import argparse
import re
import sys

from app import arxiv, corpus as corpus_mod
from app import digest, library
from app.answer import NO_PAPERS, UNCHECKED, Answer, ask, conversation_full, surname
from app.config import settings
from app.library import FETCH_ERRORS, fetch_failure, reading_list_ids, saved_meta
from app.llm import LLM, AnthropicLLM, LLMError, Turn, error_message

def cmd_fetch(_args) -> int:
    ids = reading_list_ids()
    try:
        bare = [re.sub(r"v\d+$", "", i) for i in ids]
        saved = {b: saved_meta(b) for b in bare}
        # no metadata request at all when every paper is already saved
        new = {m.id: m for m in arxiv.fetch_meta([i for i, b in zip(ids, bare) if saved[b] is None])}
        metas = [saved[b] or new[b] for b in bare]
        for m in metas:
            arxiv.download(m)
            print(f"{m.id}  {m.title}")
    except FETCH_ERRORS as e:
        print(fetch_failure(e), file=sys.stderr)
        return 1
    print(f"Fetched {len(metas)} papers into {arxiv.settings.data_dir / 'papers'}")
    return 0


def cmd_index(_args) -> int:
    c = corpus_mod.build()
    if not c.metas:
        print(NO_PAPERS)
        return 0
    mode = "hybrid" if c.index.embedder else "BM25 only"
    print(f"Indexed {len(c.chunks)} chunks from {len(c.metas)} papers ({mode}).")
    return 0


def cmd_add(args) -> int:
    """Download each paper and index it; stops at the first id that fails, keeping what was added before it."""
    for text in args.ids:
        try:
            meta, added = library.add(text)
        except ValueError as e:
            print(f"{text}: {e}", file=sys.stderr)
            return 1
        except library.UnknownPaper as e:
            print(e, file=sys.stderr)
            return 1
        except FETCH_ERRORS as e:
            print(fetch_failure(e), file=sys.stderr)
            return 1
        print(f"{'Added' if added else 'Already there:'} {meta.id}  {meta.title}")
    return cmd_index(args)


def cmd_search(args) -> int:
    query = " ".join(args.query)
    try:
        found, total = arxiv.search(query, limit=args.n, newest=args.newest)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    except FETCH_ERRORS as e:
        print(fetch_failure(e), file=sys.stderr)
        return 1
    if not found:
        print(f"No papers on arXiv match {query!r}.")
        return 0
    have = library.downloaded()
    print(f"{len(found)} of {total} papers on arXiv:")
    for m in found:
        print(f"{m.id}  {m.year}  {m.title} - {_names(m.authors)}{'  (added)' if m.id in have else ''}")
    print("Add one with: python -m app.cli add ID")
    return 0


def _names(authors: list[str]) -> str:
    return ", ".join(surname(a) for a in authors[:3]) + (" et al." if len(authors) > 3 else "")


def digest_lines(made: dict, have: set[str]) -> list[str]:
    """A digest as the command line prints it."""
    about = " about " + ", ".join(f'"{k}"' for k in made["keywords"]) if made["keywords"] else ""
    chosen = "arXiv in " + ", ".join(made["categories"]) + about
    after, newest = ((made[key] or "")[:16].replace("T", " ") for key in ("after", "newest"))
    papers = made["papers"]
    if not papers:
        return [f"Nothing new on {chosen}" + (f" since {after} UTC." if after else ".")]
    lines = [f"New on {chosen}: {len(papers)} paper{'' if len(papers) == 1 else 's'}, "
             f"submitted after {after} and up to {newest} UTC."]
    if made["truncated"]:
        lines.append(f"More were submitted in that time: the {len(papers)} newest are shown "
                     "(-n raises the limit, --about narrows the choice).")
    for p in papers:
        lines.append(f"{p['id']}  {p.get('category', '')}  {p.get('title', '')} - {_names(p.get('authors', []))}"
                     f"{'  (added)' if p['id'] in have else ''}")
    return lines


def cmd_digest(args) -> int:
    """Make today's digest of new arXiv papers and print it, or print the saved one."""
    if args.saved:
        made = digest.latest()
        if made is None:
            print("No digest has been made yet. Run: python -m app.cli digest", file=sys.stderr)
            return 1
    else:
        try:
            made = digest.make(args.cat, args.about, args.n)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        except FETCH_ERRORS as e:
            print(fetch_failure(e), file=sys.stderr)
            return 1
    for line in digest_lines(made, library.downloaded()):
        print(line)
    if not args.saved:
        print(f"Saved to {digest.path_of(made)}")
    if made["papers"]:
        print("Add one with: python -m app.cli add ID")
    return 0


def cmd_remove(args) -> int:
    try:
        meta = library.remove(args.id)
    except ValueError as e:
        print(f"{args.id}: {e}", file=sys.stderr)
        return 1
    except (library.UnknownPaper, library.OnReadingList) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Removed {meta.id}  {meta.title}".rstrip())
    return 0


def cmd_papers(_args) -> int:
    c = corpus_mod.build()
    if not c.metas:
        print("No papers downloaded yet. Run: python -m app.cli fetch")
        return 0
    counts: dict[str, int] = {}
    for ch in c.chunks:
        counts[ch.paper_id] = counts.get(ch.paper_id, 0) + 1
    for m in c.metas.values():
        print(f"{m.id}  {_authors(m.authors)} {m.year}  {m.title}  ({counts.get(m.id, 0)} chunks)")
    return 0


def _authors(authors: list[str]) -> str:
    surnames = [surname(a) for a in authors if a.split()]
    if not surnames:
        return "Unknown"
    return surnames[0] if len(surnames) == 1 else f"{surnames[0]} & {surnames[1]}" if len(surnames) == 2 \
        else f"{surnames[0]} et al."


def format_answer(a: Answer) -> str:
    lines = [a.text]
    if a.searches:
        lines += ["", "Searches: " + "; ".join(a.searches)]
    refs = a.references()
    if refs:
        lines += ["", "References"]
        for r in refs:
            nums = ", ".join(str(n) for n in r.passages)
            lines.append(f"[{nums}] {_authors(r.authors)} {r.year}, {r.title}, §{r.section}")
            first = next((c for c in a.citations if c.paper_id == r.paper_id and c.section == r.section), None)
            if first and first.quote:
                warn = "" if first.quote_found else " ⚠ quote not found in the passage"
                page = f" (PDF p. {first.pdf_page})" if first.pdf_page else ""
                lines.append(f'    "{first.quote}"{page}{warn}')
    if a.unresolved_markers:
        marks = ", ".join(f"[{n}]" for n in a.unresolved_markers)
        lines += ["", f"Warning: the answer uses {marks} with no matching citation."]
    if a.unmarked_citations:
        marks = ", ".join(f"[{n}]" for n in a.unmarked_citations)
        lines += ["", f"Warning: {marks} cited but never marked in the answer text."]
    lines += support_lines(a)
    return "\n".join(lines)


SUPPORT_MARK = {"supported": "✓", "partial": "~", "unsupported": "✗", UNCHECKED: "?"}


def _short(text: str, width: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1] + "…"


def support_lines(a: Answer) -> list[str]:
    if a.verify_error:
        return ["", f"Claim check failed: {a.verify_error}"]
    if not a.support:
        return []
    ok = sum(s.verdict == "supported" for s in a.support)
    lines = ["", f"Claim check: {ok} of {len(a.support)} cited passages support their sentence"]
    for s in a.support:
        reason = f" ({s.reason})" if s.reason and s.verdict != "supported" else ""
        lines.append(f"  {SUPPORT_MARK.get(s.verdict, '?')} [{s.passage}] {s.verdict}: {_short(s.claim)}{reason}")
    return lines


def cmd_ask(args, llm: LLM | None = None) -> int:
    c = corpus_mod.build()
    try:
        a = ask(args.question, c, llm or AnthropicLLM(), args.k, verify=settings.verify and not args.no_verify,
                agentic=settings.agentic if args.agentic is None else args.agentic)
    except LLMError as e:
        print(error_message(e), file=sys.stderr)
        return 1
    print(format_answer(a))
    return 0


CHAT_INTRO = ("Ask about the papers. A question can follow up on the answers so far.\n"
              "/new starts over, /quit (or the end of the input) ends.")


def _typed(first: str | None):
    """The questions of a chat: the one given on the command line, then each line typed until the input ends."""
    if first:
        yield first
    while True:
        try:
            yield input("\n> ")
        except EOFError:
            return


def cmd_chat(args, llm: LLM | None = None) -> int:
    """Questions in a row, each asked with the answered ones before it as its history."""
    c = corpus_mod.build()
    if not c.chunks:
        print(NO_PAPERS, file=sys.stderr)
        return 1
    llm = llm or AnthropicLLM(cache_answers=settings.prompt_cache)  # a follow-up sends the prompt again
    print(CHAT_INTRO)
    history: list[Turn] = []
    for line in _typed(args.question):
        question = " ".join(line.split())
        if question in ("/quit", "/exit"):
            break
        if question == "/new":
            history = []
            print("Starting over: the next question does not see the earlier ones.")
            continue
        if not question:
            continue
        if conversation_full(history):
            history = []
            print("That conversation was as long as it can get, so this question starts a new one.")
        shown = sum(len(turn.passages) for turn in history)
        try:
            a = ask(question, c, llm, args.k, verify=settings.verify and not args.no_verify,
                    agentic=settings.agentic if args.agentic is None else args.agentic, history=history)
        except LLMError as e:  # say so and go on: the conversation so far is still good
            print(error_message(e), file=sys.stderr)
            continue
        if a.standalone and a.standalone != question:
            print(f"Searched for: {a.standalone}\n")
        print(format_answer(a))
        if a.citations:  # an answer that cites nothing ("I couldn't find...") is not carried forward
            history = history + [Turn(question, a.text, a.passages[shown:])]  # a new list: the old one was handed on
    return 0


def _ask_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-k", type=int, default=8, choices=range(1, 21), metavar="K",
                   help="passages to retrieve, 1 to 20 (default 8)")
    p.add_argument("--agentic", action=argparse.BooleanOptionalAction,
                   help="let the model run follow-up searches before answering, or with --no-agentic answer from one "
                        "search (fewer calls); the default is the AGENTIC setting, which is on")
    p.add_argument("--no-verify", action="store_true",
                   help="skip the claim check (a second model call that grades each citation)")


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the reading list from arXiv (cached)").set_defaults(func=cmd_fetch)
    sub.add_parser("index", help="chunk and index the downloaded papers").set_defaults(func=cmd_index)
    p = sub.add_parser("add", help="download papers from arXiv by id or link and index them")
    p.add_argument("ids", nargs="+", metavar="ID", help="an arXiv id such as 1706.03762, or an arxiv.org link")
    p.set_defaults(func=cmd_add)
    p = sub.add_parser("search", help="search arXiv by title, keywords or its own syntax (ti: au: abs: cat:)")
    p.add_argument("query", nargs="+")
    p.add_argument("-n", type=int, choices=range(1, 51), default=arxiv.SEARCH_LIMIT, metavar="N",
                   help="how many papers to list (1 to 50, default %(default)s)")
    p.add_argument("--newest", action="store_true", help="newest first instead of best match first")
    p.set_defaults(func=cmd_search)
    p = sub.add_parser("digest", help="list the papers newly submitted to chosen arXiv categories")
    p.add_argument("--cat", nargs="+", metavar="CATEGORY",
                   help="arXiv categories such as cs.RO stat.ML (default: DIGEST_CATEGORIES, else the library's)")
    p.add_argument("--about", nargs="+", metavar="PHRASE",
                   help="only papers with one of these words or phrases in the title or abstract")
    p.add_argument("-n", type=int, choices=range(1, digest.MAX_LIMIT + 1), default=digest.LIMIT, metavar="N",
                   help=f"the most papers to list (default {digest.LIMIT})")
    p.add_argument("--saved", action="store_true", help="print the last digest made, without asking arXiv")
    p.set_defaults(func=cmd_digest)
    p = sub.add_parser("remove", help="delete a paper that was added (reading-list papers stay)")
    p.add_argument("id", metavar="ID")
    p.set_defaults(func=cmd_remove)
    sub.add_parser("papers", help="list the downloaded papers").set_defaults(func=cmd_papers)
    p = sub.add_parser("ask", help="ask a question and print the answer with its references")
    p.add_argument("question")
    _ask_options(p)
    p.set_defaults(func=lambda a: cmd_ask(a, llm))
    p = sub.add_parser("chat", help="ask questions in a row; each can follow up on the answers before it")
    p.add_argument("question", nargs="?", help="the first question (the rest are typed at the prompt)")
    _ask_options(p)
    p.set_defaults(func=lambda a: cmd_chat(a, llm))
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
