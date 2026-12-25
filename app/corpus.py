"""The searchable reading list: every downloaded paper chunked and indexed, cached under data/index/."""
import hashlib
import io
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.arxiv import PaperMeta
from app.chunks import Chunk, chunk_sections, search_text
from app.config import settings
from app.embedder import MODEL_NAME, get_embedder
from app.reranker import get_reranker
from app.retrieval import DEFAULT_K, Hit, Index
from app.pdftext import pdf_sections
from app.sections import Section, load_sections

log = logging.getLogger(__name__)

SCHEMA = 4  # bump when the parser or chunker output changes, so cached chunks are rebuilt
# 2: an abstract given as a macro (\abstract{...}) is read
# 3: \subfile, \import and brace-less \input are inlined, \chapter is a heading, tables keep their rows, and a
#    LaTeX parse with far less text than the PDF uses the PDF
# 4: accents and symbols are characters, old font switches, colours and box commands are unwrapped, footnotes
#    stand apart from the word before them, pseudocode reads as the PDF prints it, and \iffalse text is left out


class Corpus:
    def __init__(self, metas: dict[str, PaperMeta], index: Index):
        self.metas = metas
        self.index = index

    @property
    def chunks(self) -> list[Chunk]:
        return self.index.chunks

    def search(self, query: str, k: int = DEFAULT_K, paper: str | None = None) -> list[Hit]:
        """Top k chunks (from one paper when given), reranked when RERANK=auto and the reranker loads."""
        reranker = get_reranker()
        if reranker is None:
            return self.index.search(query, k, paper)
        return self.index.reranked(query, k, reranker, settings.rerank_depth, paper)

    def paper(self, paper_id: str) -> PaperMeta:
        return self.metas[paper_id]

    def only(self, paper_ids: set[str]) -> "Corpus":
        """The same corpus with just these papers: what the eval searches, whatever else has been added."""
        keep = [i for i, c in enumerate(self.chunks) if c.paper_id in paper_ids]
        embeddings = self.index.embeddings[keep] if self.index.embeddings is not None else None
        return Corpus({pid: m for pid, m in self.metas.items() if pid in paper_ids},
                      Index([self.chunks[i] for i in keep], [self.index.texts[i] for i in keep], embeddings,
                            self.index.embedder))


def _paper_folders(data_dir: Path) -> list[Path]:
    """Downloaded papers (folders with a meta.json), sorted by folder name."""
    root = data_dir / "papers"
    return sorted(p for p in root.iterdir() if (p / "meta.json").is_file()) if root.is_dir() else []


def _read_meta(folder: Path) -> PaperMeta:
    return PaperMeta(**json.loads((folder / "meta.json").read_text(encoding="utf-8")))


def _fingerprint(folders: list[Path]) -> dict[str, list]:
    """Folder name -> [file name, size, mtime] for each file, so any change to a paper's files shows up."""
    out = {}
    for folder in folders:
        files = sorted(f for f in folder.iterdir() if f.is_file())
        out[folder.name] = [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_cached(index_dir: Path, manifest: dict) -> tuple[list[Chunk], np.ndarray | None] | None:
    """The cached chunks and embeddings when the cache was built from the papers as they are now. The manifest
    records a digest of the other two files: files left by two builds that overlapped are not read as one index.
    (A manifest from before it recorded them is taken at its word.)"""
    try:
        saved = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        digests = saved.pop("sha256", None)
        if saved != manifest:
            return None
        raw = (index_dir / "chunks.json").read_bytes()
        if digests is not None and digests["chunks.json"] != _sha(raw):
            return None
        chunks = [Chunk(**c) for c in json.loads(raw)]
        embeddings = None
        if manifest["embed"] == "e5":
            raw = (index_dir / "embeddings.npy").read_bytes()
            if digests is not None and digests["embeddings.npy"] != _sha(raw):
                return None
            embeddings = np.load(io.BytesIO(raw))
            if len(embeddings) != len(chunks):
                return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):  # missing, unreadable, or an older layout
        return None
    return chunks, embeddings


def _write(path: Path, data: bytes) -> str:
    """Write under a temporary name and rename, so a reader never sees half a file; returns the data's digest."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)
    return _sha(data)


def _save_cache(index_dir: Path, manifest: dict, chunks: list[Chunk], embeddings: np.ndarray | None) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").unlink(missing_ok=True)  # written last, so a half-written cache is never trusted
    digests = {"chunks.json": _write(index_dir / "chunks.json", json.dumps([asdict(c) for c in chunks]).encode())}
    if embeddings is not None:
        buffer = io.BytesIO()
        np.save(buffer, embeddings)
        digests["embeddings.npy"] = _write(index_dir / "embeddings.npy", buffer.getvalue())
    _write(index_dir / "manifest.json", json.dumps({**manifest, "sha256": digests}).encode())


# ---- each paper's embeddings, kept apart from the index ----
#
# Embedding is the slow step, and the one that needs PyTorch in memory. The index's own embeddings.npy is one
# matrix for all papers, thrown away whenever any paper changes or a run without the embedder rewrites the index.
# So every paper's rows are also kept in data/index/vectors/<paper folder>.npz, with a digest of the texts they
# were made from. A paper is embedded again only when its texts (or the model) are no longer the ones stored.

def _digest(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps([MODEL_NAME, texts]).encode("utf-8")).hexdigest()


def _rows_by_paper(chunks: list[Chunk]) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        rows.setdefault(chunk.paper_id, []).append(i)
    return rows


def _load_vectors(path: Path, digest: str, n: int) -> np.ndarray | None:
    try:
        with np.load(path) as saved:
            vectors = np.asarray(saved["vectors"], dtype=np.float32)
            return vectors if str(saved["digest"]) == digest and vectors.ndim == 2 and len(vectors) == n else None
    except Exception:  # missing, cut short, or not an archive: the paper is embedded again
        return None


def _save_vectors(path: Path, digest: str, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.savez(f, digest=np.array(digest), vectors=vectors)
    os.replace(part, path)  # never a half-written file under the real name


def _prune_vectors(folder: Path, names: dict[str, str]) -> None:
    """Delete the vectors of papers that are no longer in the library."""
    keep = {f"{name}.npz" for name in names.values()}
    for f in folder.iterdir() if folder.is_dir() else []:
        if f.name not in keep:
            f.unlink(missing_ok=True)


def _embed(folder: Path, names: dict[str, str], chunks: list[Chunk], texts: list[str], embedder) -> np.ndarray:
    """One row per chunk. Papers whose stored vectors still match their texts are read, the rest are embedded in
    one call and stored. names maps a paper's id to its folder's name."""
    rows = _rows_by_paper(chunks)
    digests = {pid: _digest([texts[i] for i in idx]) for pid, idx in rows.items()}
    have: dict[str, np.ndarray] = {}
    for pid, idx in rows.items():
        saved = _load_vectors(folder / f"{names[pid]}.npz", digests[pid], len(idx)) if pid in names else None
        if saved is not None:
            have[pid] = saved
    missing = [i for pid, idx in rows.items() if pid not in have for i in idx]
    if missing:
        new = np.asarray(embedder.embed_passages([texts[i] for i in missing]), dtype=np.float32)
        at = {i: j for j, i in enumerate(missing)}
        for pid, idx in rows.items():
            if pid not in have:
                have[pid] = new[[at[i] for i in idx]]
                if pid in names:
                    _save_vectors(folder / f"{names[pid]}.npz", digests[pid], have[pid])
        log.info("embedded %d of %d chunks; the rest were already stored", len(missing), len(chunks))
    out = np.empty((len(chunks), next(iter(have.values())).shape[1]), dtype=np.float32)
    for pid, idx in rows.items():
        out[idx] = have[pid]
    _prune_vectors(folder, names)
    return out


def _keep_vectors(folder: Path, names: dict[str, str], chunks: list[Chunk], texts: list[str],
                  embeddings: np.ndarray) -> None:
    """Store the rows of a cached index for any paper that has none stored (an index from an older version)."""
    for pid, idx in _rows_by_paper(chunks).items():
        if pid in names and not (folder / f"{names[pid]}.npz").is_file():
            _save_vectors(folder / f"{names[pid]}.npz", _digest([texts[i] for i in idx]), embeddings[idx])
    _prune_vectors(folder, names)


def _papers(data_dir: Path) -> list[tuple[Path, PaperMeta]]:
    """Each downloaded paper's folder and metadata; a paper whose meta.json cannot be read is skipped."""
    out = []
    for folder in _paper_folders(data_dir):
        try:
            out.append((folder, _read_meta(folder)))
        except (OSError, ValueError, TypeError) as e:  # damaged, not an object, or fields missing
            log.warning("skipping paper %s: unreadable meta.json (%s)", folder.name, type(e).__name__)
    return out


def build_pdf(data_dir: Path | None = None) -> Corpus:
    """The same papers chunked from the page text of their PDFs, whether or not their LaTeX parses.

    For the eval's parsing ablation: BM25 only and never cached, so the app's index is left as it is.
    """
    papers = _papers(data_dir or settings.data_dir)
    metas = {m.id: m for _, m in papers}
    chunks: list[Chunk] = []
    for folder, m in papers:
        try:
            chunks += chunk_sections([Section(m.id, path, text, "pdf") for path, text in pdf_sections(folder)])
        except Exception as e:  # a damaged PDF: skip the paper, keep the rest
            log.warning("skipping the PDF of %s: %s", m.id, type(e).__name__)
    return Corpus(metas, Index(chunks, [search_text(c, metas[c.paper_id].title) for c in chunks]))


def build(data_dir: Path | None = None) -> Corpus:
    """Load the downloaded papers, reusing the cached chunks and embeddings when nothing has changed. When
    something has, only the papers whose text changed are embedded again."""
    data_dir = data_dir or settings.data_dir
    papers = _papers(data_dir)
    folders, metas = [folder for folder, _ in papers], {m.id: m for _, m in papers}
    names = {m.id: folder.name for folder, m in papers}
    embedder = get_embedder()
    manifest = {"schema": SCHEMA, "papers": sorted(metas), "files": _fingerprint(folders), "embed": "e5" if embedder else "off"}
    index_dir = data_dir / "index"

    cached = _load_cached(index_dir, manifest)
    if not cached and embedder is None:
        # no embedder this time (EMBED=off, or the extra is missing): read the chunks of an embedded cache and leave
        # the cache as it is, so the next run with the embedder does not embed every chunk again
        embedded = _load_cached(index_dir, {**manifest, "embed": "e5"})
        cached = (embedded[0], None) if embedded else None
    if cached:
        chunks, embeddings = cached
    else:
        chunks = []
        for folder in folders:
            try:
                chunks += chunk_sections(load_sections(folder))
            except Exception as e:  # skip the paper, keep the rest of the list searchable
                log.warning("skipping paper %s: %s", folder.name, type(e).__name__)
        embeddings = None
    titles = {m.id: m.title for m in metas.values()}
    texts = [search_text(c, titles.get(c.paper_id, "")) for c in chunks]

    if not cached:
        if embedder and chunks:
            try:
                embeddings = _embed(index_dir / "vectors", names, chunks, texts, embedder)
            except Exception as e:  # the cache then records bm25 so a later run tries again
                log.warning("embedding the chunks failed (%s): BM25-only search", e)
                embedder, embeddings, manifest["embed"] = None, None, "off"
        elif embedder:
            manifest["embed"] = "off"
        _save_cache(index_dir, manifest, chunks, embeddings)
    elif embeddings is not None:
        _keep_vectors(index_dir / "vectors", names, chunks, texts, embeddings)
    return Corpus(metas, Index(chunks, texts, embeddings, embedder))
