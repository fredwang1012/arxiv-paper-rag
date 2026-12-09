"""Finding a cited passage in the PDF, highlighting it, and the PDF endpoint. PDFs are made in the test."""
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import answer as answer_mod
from app import arxiv, main, pdflocate
from app.llm import RawAnswer, RawCitation
from tests.test_answer import FakeLLM, make_corpus


def write_pdf(path: Path, pages: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 320, 700), text, fontsize=11)
    doc.save(path)
    return path


PAGES = ["Widgets are small devices. They hum quietly in the dark.",
         "We train the widget with gradient descent on synthetic gadgets over many steps of the program."]
# typeset the way LaTeX does it: fl and fi as single ligature characters, and a word hyphenated at a line end
TYPESET = ("The \ufb02at baselines cannot handle topology and are not \ufb01ne at all in this pre-\n"
           "training setup of the program.")


def write_typeset_pdf(path: Path, text: str) -> Path:
    """One page set in a font that has ligature glyphs (insert_textbox's built-in fonts turn them into "?")."""
    doc = pymupdf.open()
    page = doc.new_page()
    writer = pymupdf.TextWriter(page.rect)
    writer.fill_textbox(pymupdf.Rect(72, 72, 320, 700), text, font=pymupdf.Font("helv"), fontsize=11)
    writer.write_text(page)
    doc.save(path)
    return path


def words_on(pdf: Path, page: int) -> dict[str, pymupdf.Rect]:
    return {w[4]: pymupdf.Rect(w[:4]) for w in pymupdf.open(pdf)[page - 1].get_text("words")}


def test_whole_quote_wins_even_across_line_breaks(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)
    loc = pdflocate.locate(pdf, "train the widget with gradient descent on synthetic gadgets over many", "")
    assert loc.page == 2 and len(loc.needles) == 1


def test_latex_quote_falls_back_to_windows_then_the_passage(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)
    loc = pdflocate.locate(pdf, r"we \emph{train} the widget with gradient descent on synthetic gadgets", "")
    assert loc.page == 2 and all("\\" not in n for n in loc.needles)
    loc = pdflocate.locate(pdf, "$x^2$", r"Widgets are small devices. They hum quietly in the \textbf{dark}.")
    assert loc.page == 1


def test_ligatures_and_hyphenation_are_normalised():
    assert pdflocate._norm("ﬁne-\ntuning   the  Model") == "finetuning the model"


def test_nothing_found_or_no_pdf(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)
    assert pdflocate.locate(pdf, "completely unrelated words that are nowhere", "also absent from every page here") is None
    assert pdflocate.locate(tmp_path / "missing.pdf", "x", "y") is None


def test_windows_skip_latex_and_are_capped():
    words = " ".join(f"w{i}" for i in range(200))
    assert len(pdflocate._windows(words)) == pdflocate.MAX_WINDOWS
    assert pdflocate._windows(r"a b \cite{x} c d e f g h") == ["c d e f g h"]
    assert pdflocate._windows(r"a b \State d e f g h i") == ["d e f g h i"]  # a bare command breaks a run too


def test_windows_reach_the_end_of_a_run():
    assert pdflocate._windows("a b c d e f g h") == ["a b c d e f", "c d e f g h"]


def test_unresolved_reference_marks_do_not_hide_the_rest_of_the_quote(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)  # the LaTeX parser leaves "?" where a \ref was
    loc = pdflocate.locate(pdf, "Figures ? and ? train the widget with gradient descent", "")
    assert loc.page == 2 and loc.needles == ["train the widget with gradient descent"]


def test_location_gives_one_rectangle_per_line_around_the_matched_words(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)
    loc = pdflocate.locate(pdf, "gradient descent on synthetic gadgets over many", "")
    rects, words = [pymupdf.Rect(r) for r in loc.rects], words_on(pdf, 2)
    assert len(rects) == len({round(words[w].y0) for w in "gradient descent on synthetic gadgets over many".split()})
    for inside in ("gradient", "synthetic", "many"):
        assert any(r.contains(words[inside]) for r in rects)
    for outside in ("widget", "steps", "program."):
        assert not any(r.intersects(words[outside]) for r in rects)
    assert loc.size == (595, 842)


def test_match_is_found_and_boxed_across_ligatures(tmp_path):
    pdf = write_typeset_pdf(tmp_path / "p.pdf", TYPESET)
    loc = pdflocate.locate(pdf, "the flat baselines cannot handle topology and are not fine at all", "")
    words = words_on(pdf, 1)
    assert loc.page == 1 and any(pymupdf.Rect(r).contains(words["\ufb02at"]) for r in loc.rects)
    assert any(pymupdf.Rect(r).contains(words["\ufb01ne"]) for r in loc.rects)


def test_word_hyphenated_at_a_line_end_is_boxed_on_both_lines(tmp_path):
    pdf = write_typeset_pdf(tmp_path / "p.pdf", TYPESET)
    loc = pdflocate.locate(pdf, "pretraining setup of the program", "")
    words = words_on(pdf, 1)
    for part in ("pre-", "training", "setup"):
        assert any(pymupdf.Rect(r).contains(words[part]) for r in loc.rects)
    before = (words["this"].tl + words["this"].br) / 2  # the word before the match, on the line above "training"
    assert not any(pymupdf.Rect(r).contains(before) for r in loc.rects)


def test_typographic_quotes_and_dashes_match_their_plain_forms(tmp_path):
    # the PDF has a curly apostrophe, curly quotes and an en dash; the LaTeX-derived quote has ', `` '' and --
    pdf = write_typeset_pdf(tmp_path / "p.pdf", "Each time the caller\u2019s unit is \u201cpushed\u201d to the "
                                                 "stack \u2013 it stays there until the program returns.")
    loc = pdflocate.locate(pdf, "the caller's unit is ``pushed'' to the stack -- it stays there until", "")
    assert loc.needles == ["the caller's unit is \"pushed\" to the stack - it stays there until"]
    assert any(pymupdf.Rect(r).contains(words_on(pdf, 1)["caller\u2019s"]) for r in loc.rects)


def test_dash_at_a_line_end_is_not_taken_for_a_hyphenated_word(tmp_path):
    pdf = write_typeset_pdf(tmp_path / "p.pdf", "We sort the widgets in a warehouse setting \u2013\n"
                                                 "it needs retrieval from storage and packing.")
    loc = pdflocate.locate(pdf, "a warehouse setting -- it needs retrieval from storage", "")
    assert loc.needles == ["a warehouse setting - it needs retrieval from storage"]


def test_highlighted_marks_the_located_rectangles(tmp_path):
    pdf = write_pdf(tmp_path / "p.pdf", PAGES)
    loc = pdflocate.locate(pdf, "gradient descent on synthetic", "")
    doc = pymupdf.open(stream=pdflocate.highlighted(pdf, loc))
    page = doc[1]  # kept: an annotation must not outlive its page
    (annot,) = page.annots()
    assert annot.type[1] == "Highlight" and list(doc[0].annots()) == []
    assert annot.rect.contains(words_on(pdf, 2)["gradient"])


def test_highlight_lands_on_text_set_with_ligatures(tmp_path):
    pdf = write_typeset_pdf(tmp_path / "p.pdf", TYPESET)
    loc = pdflocate.locate(pdf, "the flat baselines cannot handle topology and are not fine at all", "")
    page = pymupdf.open(stream=pdflocate.highlighted(pdf, loc))[0]  # kept, as above
    (annot,) = page.annots()
    assert annot.rect.contains(words_on(pdf, 1)["\ufb02at"])


def test_citations_carry_the_pdf_page():
    c = make_corpus()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    llm = FakeLLM(RawAnswer(answer="Trained by gradient descent [1].",
                            citations=[RawCitation(passage=1, quote="gradient descent on synthetic gadgets")]))
    a = answer_mod.ask("gradient descent", c, llm)
    assert a.citations[0].pdf_page == 2


def test_damaged_pdf_leaves_the_page_empty():
    c = make_corpus()
    path = arxiv.paper_dir("1111.0001") / "paper.pdf"
    path.write_bytes(b"%PDF-1.4 not really")
    llm = FakeLLM(RawAnswer(answer="x [1].", citations=[RawCitation(passage=1, quote="hum")]))
    assert answer_mod.ask("widgets hum", c, llm).citations[0].pdf_page is None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_corpus", None)
    return TestClient(main.app, base_url="http://localhost")


def test_pdf_endpoint_highlights_the_quote(client):
    make_corpus()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    r = client.get("/api/papers/1111.0001/pdf", params={"quote": "hum quietly in the dark"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert "inline" in r.headers["content-disposition"]
    doc = pymupdf.open(stream=r.content)
    assert [a.type[1] for a in doc[0].annots()] == ["Highlight"]


def test_pdf_endpoint_uses_the_chunk_when_the_quote_is_missing(client):
    c = make_corpus()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    chunk = next(ch for ch in c.chunks if "gradient" in ch.text)
    r = client.get("/api/papers/1111.0001/pdf", params={"chunk": chunk.id})
    assert len(list(pymupdf.open(stream=r.content)[1].annots())) >= 1
    plain = client.get("/api/papers/1111.0001/pdf")  # nothing to find: the PDF as it is
    assert plain.content == (arxiv.paper_dir("1111.0001") / "paper.pdf").read_bytes()


@pytest.mark.parametrize("paper", ["9999.9999", "..", "1111.0001%2F..%2F..", "%2Fetc%2Fpasswd"])
def test_pdf_endpoint_refuses_unlisted_ids(client, paper):
    make_corpus()
    assert client.get(f"/api/papers/{paper}/pdf").status_code == 404
    assert client.get(f"/api/papers/{paper}/locate", params={"quote": "hum quietly"}).status_code == 404


def test_locate_endpoint_returns_the_page_and_rectangles(client):
    make_corpus()
    pdf = write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    r = client.get("/api/papers/1111.0001/locate", params={"quote": "They hum quietly in the dark"})
    body = r.json()
    assert r.status_code == 200 and body["page"] == 1 and body["matched"] == ["they hum quietly in the dark"]
    assert (body["page_width"], body["page_height"]) == (595, 842)
    word = words_on(pdf, 1)["quietly"]  # the rectangles are rounded, so look for the middle of the word
    assert any(pymupdf.Rect(rect).contains((word.tl + word.br) / 2) for rect in body["rects"])
    assert all(round(v, 2) == v for rect in body["rects"] for v in rect)


def test_locate_endpoint_uses_the_chunk_when_the_quote_is_missing(client):
    c = make_corpus()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    chunk = next(ch for ch in c.chunks if "gradient" in ch.text)
    body = client.get("/api/papers/1111.0001/locate", params={"chunk": chunk.id}).json()
    assert body["page"] == 2 and body["rects"]


def test_locate_endpoint_says_when_nothing_is_found(client):
    make_corpus()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)
    empty = {"page": None, "page_width": None, "page_height": None, "rects": [], "matched": []}
    assert client.get("/api/papers/1111.0001/locate", params={"quote": "nowhere in this paper at all"}).json() == empty
    assert client.get("/api/papers/1111.0001/locate").json() == empty


def test_pdf_endpoint_without_a_downloaded_pdf(client):
    make_corpus()
    r = client.get("/api/papers/1111.0001/pdf")
    assert r.status_code == 404 and "not been downloaded" in r.json()["detail"]


def test_page_links_citations_to_the_pdf():
    html = (main.STATIC / "index.html").read_text(encoding="utf-8")
    assert "function pdfLink" in html and 'a.rel = "noopener"' in html and "paperPath(cit.paper_id)" in html
    assert 'encodeURIComponent(id.replace("/", "_"))' in html  # an id never goes into a path unencoded
