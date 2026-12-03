"""The jump-to-passage measurement, run on a paper made in the test."""
import json

import pymupdf

from app import arxiv, locate_eval, pdflocate
from tests.test_corpus import add_paper, meta
from tests.test_pdflocate import write_pdf, write_typeset_pdf

INTRO = ("Widgets are small devices that hum quietly in the dark. They were first built by gear makers in the north "
         "of the country. Nobody knows why they hum.")
METHOD = ("We train the widget with gradient descent on synthetic gadgets over many steps of the program. The gadgets "
          "are drawn at random from a fixed set of shapes.")


def paper(pages: list[str]):
    add_paper(meta("1111.0001", "Neural Widgets"), {"Intro": INTRO, "Method": METHOD})
    return write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", pages)


def test_sentence_lookup_takes_a_middle_sentence_of_usable_length():
    assert locate_eval.sentence_of(INTRO) == "They were first built by gear makers in the north of the country."
    assert locate_eval.sentence_of("Too short. Also short.") == ""


def test_confirmed_pages_are_those_holding_most_of_the_text():
    pages = [pdflocate._norm(INTRO), pdflocate._norm(METHOD), pdflocate._norm(METHOD[:60] + " and nothing else here")]
    assert locate_eval.confirmed_pages(pages, METHOD) == {2}
    assert locate_eval.confirmed_pages(pages, "words that appear on no page at all") == set()


def test_highlight_reads_back_only_when_the_rectangles_are_on_the_match():
    pdf = paper([INTRO, METHOD])
    loc = pdflocate.locate(pdf, "gradient descent on synthetic gadgets over many", "")
    page = pymupdf.open(pdf)[loc.page - 1]
    assert locate_eval.reads_back(page, loc)
    loc.rects = [(x0, y0 + 200, x1, y1 + 200) for x0, y0, x1, y1 in loc.rects]
    assert not locate_eval.reads_back(page, loc)
    loc.rects = []
    assert not locate_eval.reads_back(page, loc)


def test_highlight_reads_back_through_typographic_quotes(tmp_path):
    pdf = write_typeset_pdf(tmp_path / "p.pdf",
                            "Each time the caller\u2019s unit is pushed to the stack it stays there.")
    loc = pdflocate.locate(pdf, "the caller's unit is pushed to the stack", "")
    assert locate_eval.reads_back(pymupdf.open(pdf)[0], loc)


def test_run_reports_rates_for_each_paper_and_lookup(tmp_path, capsys):
    paper([INTRO, METHOD])
    out = tmp_path / "out.json"
    assert locate_eval.main(["--json", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert "| Paper | Lookup | Lookups | Page found | Page confirmed | Highlight found | Whole quote |" in stdout
    assert "| 1111.0001 | passage | 2 | 1.00 | 1.00 | 1.00 | n/a |" in stdout
    assert "| all | sentence | 2 | 1.00 | 1.00 | 1.00 | 1.00 |" in stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["papers"]["1111.0001"]["sentence"] == {
        "lookups": 2, "page_found": 2, "page_confirmed": 2, "highlight_found": 2, "whole_quote": 2}
    rows = {(r["chunk"], r["lookup"]): r for r in report["lookups"]}
    assert rows[("1111.0001#c1", "passage")] == {"chunk": "1111.0001#c1", "lookup": "passage", "page": 2,
                                                  "confirmed": True, "highlight": True, "whole_quote": False}


def test_run_counts_a_passage_the_pdf_does_not_hold(tmp_path, capsys):
    paper([INTRO, "A page about something else entirely, with none of the method on it."])
    out = tmp_path / "out.json"
    assert locate_eval.main(["--json", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert "| 1111.0001 | passage | 2 | 0.50 | 0.50 | 0.50 | n/a |" in stdout
    assert "passage: no page for 1111.0001#c1" in stdout
    rows = {(r["chunk"], r["lookup"]): r for r in json.loads(out.read_text(encoding="utf-8"))["lookups"]}
    assert rows[("1111.0001#c1", "sentence")]["page"] is None


def test_run_skips_a_paper_without_its_pdf_and_fails_when_none_is_left(capsys):
    add_paper(meta("1111.0001", "Neural Widgets"), {"Intro": INTRO})
    assert locate_eval.main([]) == 1
    captured = capsys.readouterr()
    assert "1111.0001: skipped, no PDF" in captured.out and "No papers" in captured.err


def test_model_quotes_from_an_answers_report_are_looked_up_in_their_papers(tmp_path, capsys):
    paper([INTRO, METHOD])
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"answers": {"plain": {"questions": [
        {"id": "q1", "citations": [
            {"paper_id": "1111.0001", "section": "Method", "quote_found": True,
             "quote": "gradient descent on synthetic gadgets over many steps"},
            {"paper_id": "1111.0001", "section": "Intro", "quote": "", "quote_found": False}]},  # no quote: left out
        {"id": "q2", "error": "LLMTransient: the service was busy"},
        {"id": "q3", "citations": [
            {"paper_id": "1111.0001", "section": "Intro", "quote_found": False,
             "quote": "nine words that are nowhere in this short paper"},
            {"paper_id": "9999.0009", "section": "Intro", "quote": "a paper that was never downloaded here",
             "quote_found": True}]},  # no PDF: left out
    ]}, "paperqa2": {"questions": [{"id": "q1", "citations": [
        {"paper_id": "1111.0001", "section": "Intro", "quote": "", "quote_found": False}]}]}}}), encoding="utf-8")
    out = tmp_path / "out.json"

    assert locate_eval.main(["--quotes", str(answers), "--json", str(out)]) == 0

    stdout = capsys.readouterr().out
    assert "| System | Lookup | Lookups | Page found | Page confirmed | Highlight found | Whole quote |" in stdout
    assert "| plain | quote | 2 | 0.50 | 0.50 | 0.50 | 0.50 |" in stdout
    assert "| paperqa2 |" not in stdout  # a system that does not quote has no row
    assert "plain: no page for q3" in stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["quotes"]["plain"] == {
        "lookups": 2, "page_found": 1, "page_confirmed": 1, "highlight_found": 1, "whole_quote": 1}
    assert [(r["system"], r["question"], r["page"]) for r in report["quote_lookups"]] == [
        ("plain", "q1", 2), ("plain", "q3", None)]
    assert "papers" in report  # the chunk lookups are still measured and written


def test_run_without_an_answers_report_has_no_quote_rows(tmp_path, capsys):
    paper([INTRO, METHOD])
    out = tmp_path / "out.json"
    assert locate_eval.main(["--json", str(out)]) == 0
    assert "| System |" not in capsys.readouterr().out
    assert "quotes" not in json.loads(out.read_text(encoding="utf-8"))
