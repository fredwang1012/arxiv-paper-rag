"""The index cache is three files. The manifest records what the other two hold, so files left by two builds that
overlapped (the server and a command, say) are never read as one index."""
import json

import numpy as np

from app import corpus
from app.config import settings
from tests.test_corpus import FakeEmbedder, add_paper, meta

CARS = {"Cars": "The automobile stopped.", "Trees": "The oak grew tall."}


def index_dir():
    return settings.data_dir / "index"


def counted_parses(monkeypatch) -> list:
    calls = []
    real = corpus.chunk_sections
    monkeypatch.setattr(corpus, "chunk_sections", lambda s: calls.append(1) or real(s))
    return calls


def test_chunks_from_another_build_are_not_trusted(monkeypatch):
    add_paper(meta(), CARS)
    parses = counted_parses(monkeypatch)
    first = corpus.build()
    other = [{**c, "text": "Something else entirely."} for c in json.loads((index_dir() / "chunks.json").read_text())]
    (index_dir() / "chunks.json").write_text(json.dumps(other), encoding="utf-8")  # valid, but not this build's
    again = corpus.build()
    assert len(parses) == 2 and [c.text for c in again.chunks] == [c.text for c in first.chunks]
    corpus.build()
    assert len(parses) == 2  # and the rebuilt cache is trusted again


def test_embeddings_from_another_build_are_not_trusted(monkeypatch):
    add_paper(meta(), CARS)
    fake = FakeEmbedder()
    monkeypatch.setattr(corpus, "get_embedder", lambda: fake)
    first = corpus.build()
    np.save(index_dir() / "embeddings.npy", np.zeros_like(first.index.embeddings))  # the right shape, the wrong rows
    again = corpus.build()
    np.testing.assert_array_equal(again.index.embeddings, first.index.embeddings)
    assert again.search("car")[0].chunk.section_path == ["1 Cars"]


def test_an_index_written_before_the_manifest_recorded_its_files_is_still_read(monkeypatch):
    """Otherwise the first run after an upgrade would embed every paper again."""
    add_paper(meta(), CARS)
    fake = FakeEmbedder()
    monkeypatch.setattr(corpus, "get_embedder", lambda: fake)
    parses = counted_parses(monkeypatch)
    corpus.build()
    manifest = json.loads((index_dir() / "manifest.json").read_text())
    assert set(manifest.pop("sha256")) == {"chunks.json", "embeddings.npy"}
    (index_dir() / "manifest.json").write_text(json.dumps(manifest))
    embedded = []
    monkeypatch.setattr(fake, "embed_passages", lambda texts: embedded.append(1))
    assert corpus.build().index.mode == "hybrid" and len(parses) == 1 and embedded == []


def test_a_keyword_only_index_records_its_one_file_and_leaves_no_temporary_files(monkeypatch):
    add_paper(meta(), CARS)
    corpus.build()
    assert {p.name for p in index_dir().iterdir()} == {"chunks.json", "manifest.json"}
    assert set(json.loads((index_dir() / "manifest.json").read_text())["sha256"]) == {"chunks.json"}


def test_a_damaged_manifest_is_a_rebuild_and_not_an_error(monkeypatch):
    add_paper(meta(), CARS)
    parses = counted_parses(monkeypatch)
    corpus.build()
    for damaged in ('["a list"]', '{"sha256": "not a table"}', "{"):
        (index_dir() / "manifest.json").write_text(damaged)
        assert len(corpus.build().chunks) == 2
    assert len(parses) == 4
