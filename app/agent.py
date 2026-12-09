"""Agentic retrieval: a first search on the question, then follow-up searches the model chooses, pooled into one
numbered passage list for the answer."""
from app.corpus import Corpus
from app.llm import LLM, Passage, render_results, research_message
from app.retrieval import Hit

PER_SEARCH = 5  # passages returned to the model per search
MAX_PASSAGES = 16  # pooled passages sent to the answer step
MAX_SEARCHES = 8  # tool calls served per question; later ones are told the budget is spent


class Pool:
    """Passages found so far, numbered in the order they were first found, without duplicates."""

    def __init__(self, corpus: Corpus, make_passage, on_search=None, known: list[Passage] = ()):
        """known: passages earlier turns of the conversation showed; they keep their numbers and are not counted."""
        self.corpus, self._make, self._on_search = corpus, make_passage, on_search
        self.passages: list[Passage] = list(known)
        self._seen: set[str] = {p.chunk.id for p in known}
        self._room = len(self.passages) + MAX_PASSAGES
        self.searches: list[str] = []  # queries the model ran, "paper: query" when it named a paper

    def add(self, hits: list[Hit]) -> list[Passage]:
        """Add new hits (up to MAX_PASSAGES in total); returns every hit as a passage, old ones with their number."""
        shown = []
        for hit in hits:
            if hit.chunk.id in self._seen:
                shown.append(next(p for p in self.passages if p.chunk.id == hit.chunk.id))
            elif len(self.passages) < self._room:
                self._seen.add(hit.chunk.id)
                self.passages.append(self._make(len(self.passages) + 1, hit))
                shown.append(self.passages[-1])
        return shown

    def search(self, query: str, paper: str | None) -> str:
        if len(self.searches) >= MAX_SEARCHES:
            return "Search budget spent: answer with the passages found so far."
        if not isinstance(query, str) or not query.strip():
            return "Empty query: give some words to search for."
        if paper is not None and paper not in self.corpus.metas:
            return f"Unknown paper id {paper!r}."
        self.searches.append(f"{paper}: {query}" if paper else query)
        if self._on_search:
            self._on_search(self.searches[-1])
        return render_results(self.add(self.corpus.search(query, PER_SEARCH, paper)))


def gather(question: str, corpus: Corpus, llm: LLM, k: int, rounds: int, make_passage,
           on_search=None, known: list[Passage] = ()) -> tuple[list[Passage], list[str]]:
    """The question's own top k, then whatever the model's searches add; returns the passages and the queries run.

    on_search is called with each follow-up search as it is run, written as it is in the returned list. known are
    the passages of the conversation so far: the returned list starts with them, and new ones are numbered on.
    """
    pool = Pool(corpus, make_passage, on_search, known)
    first = pool.add(corpus.search(question, k))
    papers = {pid: m.title for pid, m in corpus.metas.items()}
    llm.research(research_message(question, papers, render_results(first)), papers, pool.search, rounds)
    return pool.passages, pool.searches
