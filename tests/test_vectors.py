"""Each paper's embeddings are kept apart from the index, so only what changed is embedded again.

Embedding is the slow, memory-heavy step (it loads PyTorch). Before this, adding one paper, or one run with
EMBED=off in between, had every chunk of every paper embedded again.
"""
import numpy as np
import pytest

from app import corpus
from app.arxiv import paper_dir
from app.chunks import search_text
from app.config import settings
from tests.test_corpus import FakeEmbedder, add_paper, meta

CARS = {"Cars": "The automobile stopped.", "Trees": "The oak grew tall."}
CATS = {"Cats": "The feline slept.", "More": "A cat and a vehicle."}


class Counting(FakeEmbedder):
    """Records the texts it is asked to embed, one list per call."""

    def __init__(self):
        self.calls: list[list[str]] = []
        self.broken = False

    def embed_passages(self, texts):
        if self.broken:
            raise RuntimeError("boom")
        self.calls.append(list(texts))
        return super().embed_passages(texts)

    def papers(self) -> list[set[str]]:
        """Per call, the titles of the papers whose chunks were embedded (the title starts each search text)."""
        return [{t.split(" | ")[0] for t in call} for call in self.calls]


@pytest.fixture
def fake(monkeypatch):
    fake = Counting()
    monkeypatch.setattr(corpus, "get_embedder", lambda: fake)
    return fake


def vectors_dir():
    return settings.data_dir / "index" / "vectors"


def all_texts(c):
    return [search_text(ch, c.paper(ch.paper_id).title) for ch in c.chunks]


def test_adding_a_paper_embeds_only_the_new_paper(fake):
    add_paper(meta(), CARS)
    corpus.build()
    assert fake.papers() == [{"Neural Widgets"}]
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    c = corpus.build()
    assert fake.papers() == [{"Neural Widgets"}, {"Feline Gadgets"}]
    # the rows are in the chunks' order, exactly as if everything had been embedded at once
    assert c.index.mode == "hybrid" and len(c.chunks) == 4
    np.testing.assert_array_equal(c.index.embeddings, FakeEmbedder().embed_passages(all_texts(c)))
    assert c.search("feline")[0].chunk.paper_id == "2222.0002"


def test_a_paper_added_before_the_others_keeps_every_row_with_its_chunk(fake):
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    corpus.build()
    add_paper(meta("1111.0001", "Neural Widgets"), CARS)  # sorts first: the old rows all move down
    c = corpus.build()
    assert fake.papers() == [{"Feline Gadgets"}, {"Neural Widgets"}]
    np.testing.assert_array_equal(c.index.embeddings, FakeEmbedder().embed_passages(all_texts(c)))


def test_a_run_without_the_embedder_in_between_loses_nothing(fake, monkeypatch):
    add_paper(meta(), CARS)
    corpus.build()
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    monkeypatch.setattr(corpus, "get_embedder", lambda: None)  # e.g. the keyword-only server after adding a paper
    assert corpus.build().index.mode == "bm25"
    monkeypatch.setattr(corpus, "get_embedder", lambda: fake)
    c = corpus.build()
    assert c.index.mode == "hybrid" and fake.papers() == [{"Neural Widgets"}, {"Feline Gadgets"}]
    np.testing.assert_array_equal(c.index.embeddings, FakeEmbedder().embed_passages(all_texts(c)))


def test_a_paper_whose_text_changed_is_embedded_again_and_the_others_are_not(fake):
    add_paper(meta(), CARS)
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    corpus.build()
    add_paper(meta(), {**CARS, "Trees": "The oak fell on a car."})
    c = corpus.build()
    assert fake.papers()[1:] == [{"Neural Widgets"}]
    np.testing.assert_array_equal(c.index.embeddings, FakeEmbedder().embed_passages(all_texts(c)))


def test_a_changed_title_embeds_the_paper_again(fake):
    """The title is part of what is embedded, so the old rows no longer describe the chunks."""
    add_paper(meta(), CARS)
    corpus.build()
    add_paper(meta(title="Neural Gadgets"), CARS)
    corpus.build()
    assert fake.papers() == [{"Neural Widgets"}, {"Neural Gadgets"}]


def test_nothing_changed_embeds_nothing_even_when_the_index_has_to_be_rebuilt(fake):
    add_paper(meta(), CARS)
    corpus.build()
    (settings.data_dir / "index" / "manifest.json").unlink()  # the index is rebuilt; the papers are as they were
    c = corpus.build()
    assert len(fake.calls) == 1 and c.index.mode == "hybrid"


def test_damaged_or_mismatched_vectors_are_embedded_again(fake):
    add_paper(meta(), CARS)
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    corpus.build()
    files = sorted(vectors_dir().iterdir())
    assert [f.name for f in files] == ["1111.0001.npz", "2222.0002.npz"]
    files[0].write_bytes(b"not an archive")
    with np.load(files[1]) as saved:  # the right text, the wrong number of rows
        np.savez(files[1], digest=saved["digest"], vectors=saved["vectors"][:1])
    (settings.data_dir / "index" / "manifest.json").unlink()
    c = corpus.build()
    assert fake.papers()[1:] == [{"Neural Widgets", "Feline Gadgets"}]  # one call for everything that is missing
    np.testing.assert_array_equal(c.index.embeddings, FakeEmbedder().embed_passages(all_texts(c)))


def test_a_removed_papers_vectors_are_deleted(fake):
    import shutil
    add_paper(meta(), CARS)
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    corpus.build()
    shutil.rmtree(paper_dir("2222.0002"))
    c = corpus.build()
    assert [f.name for f in vectors_dir().iterdir()] == ["1111.0001.npz"]
    assert len(fake.calls) == 1 and len(c.chunks) == 2 and c.index.embeddings.shape[0] == 2


def test_an_index_built_before_vectors_were_kept_apart_fills_them_in(fake):
    """The first run after an upgrade must not cost a full embedding the next time a paper is added."""
    import shutil
    add_paper(meta(), CARS)
    corpus.build()
    shutil.rmtree(vectors_dir())  # an index from an older version: embeddings.npy only
    assert corpus.build().index.mode == "hybrid" and len(fake.calls) == 1  # the cached index is read as before
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    corpus.build()
    assert fake.papers() == [{"Neural Widgets"}, {"Feline Gadgets"}]


def test_a_failed_embedding_keeps_the_vectors_already_stored(fake):
    add_paper(meta(), CARS)
    corpus.build()
    add_paper(meta("2222.0002", "Feline Gadgets"), CATS)
    fake.broken = True
    assert corpus.build().index.mode == "bm25"  # as before: search falls back, and a later run tries again
    assert [f.name for f in vectors_dir().iterdir()] == ["1111.0001.npz"]
    fake.broken = False
    c = corpus.build()
    assert c.index.mode == "hybrid" and fake.papers() == [{"Neural Widgets"}, {"Feline Gadgets"}]
