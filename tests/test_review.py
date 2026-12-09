"""The label review sheet: one page that puts each question beside its gold sections and reference answer."""
import json
import re

from app import review
from app.evaluate import Question
from app.sections import Section
from tests.test_corpus import add_paper, meta

WIDGETS, GEARS = "1111.0001", "2222.0002"
METAS = {WIDGETS: meta(WIDGETS, "Neural Widgets"), GEARS: meta(GEARS, "Deep Gears")}
SECTIONS = {
    WIDGETS: [Section(WIDGETS, ["1 Intro"], "Widgets are small devices. They hum quietly.", "latex"),
              Section(WIDGETS, ["2 Method"], "We train the widget with gradient descent.", "latex")],
    GEARS: [Section(GEARS, ["1 Intro"], "Gears turn and mesh.", "latex"),
            Section(GEARS, ["2 Training"], "Gears are trained with evolutionary search.", "latex")],
}
HUM = Question("q-hum", "What sound do widgets make?", [WIDGETS], ["Intro"], ["hum"], "factual", "A quiet hum.")
TRAIN = Question("q-train", "How are widgets and gears trained?", [WIDGETS, GEARS],
                 {WIDGETS: ["Method"], GEARS: ["Training"]}, ["gradient descent", "evolutionary search"], "cross",
                 "Widgets by gradient descent, gears by evolutionary search.")


def page(questions=(HUM, TRAIN), sections=SECTIONS, grades=None) -> str:
    return review.page(list(questions), sections, METAS, grades or {})


def test_each_question_is_shown_with_its_reference_answer_and_gold_section_text():
    html = page()
    for q in (HUM, TRAIN):
        assert q.question in html and q.answer in html and q.id in html
    assert "They <mark>hum</mark> quietly." in html  # the keyword is marked in the gold text
    assert "with <mark>gradient descent</mark>." in html and "with <mark>evolutionary search</mark>." in html
    assert "Neural Widgets" in html and "Deep Gears" in html and "1 Intro" in html and "2 Training" in html


def test_sections_that_are_not_gold_are_named_without_their_text():
    html = page([TRAIN])
    assert "Gears turn and mesh." not in html and "They hum quietly." not in html
    assert html.count("1 Intro") == 2  # once per paper, in the list of its other sections


def test_text_from_the_papers_and_the_questions_is_escaped():
    text = "if a < b & c then <script>alert(1)</script> hum"
    sections = {WIDGETS: [Section(WIDGETS, ["1 Intro <b>"], text, "latex")]}
    q = Question("q-x", 'Is a < b & "c"?', [WIDGETS], ["Intro"], ["hum"], "term", "<img src=x onerror=alert(1)>")
    html = page([q], sections)
    assert "&lt;script&gt;alert(1)&lt;/script&gt; <mark>hum</mark>" in html and "<script>alert(1)" not in html
    assert "Is a &lt; b &amp; &quot;c&quot;?" in html and "<img src=x" not in html and "1 Intro &lt;b&gt;" in html


def test_a_keyword_is_marked_whatever_its_case_or_spacing():
    text = "Trained by Gradient\n  Descent, then gradient descent."
    sections = {WIDGETS: [Section(WIDGETS, ["1 Intro"], text, "latex")]}
    q = Question("q-x", "How?", [WIDGETS], ["Intro"], ["gradient descent"], "method", "By gradient descent.")
    html = page([q], sections)
    assert "by <mark>Gradient\n  Descent</mark>, then <mark>gradient descent</mark>." in html


def test_labels_and_keywords_that_match_nothing_are_flagged():
    q = Question("q-bad", "What?", [WIDGETS, "9999.0009"], {WIDGETS: ["Intro", "Appendix"], "9999.0009": ["Method"]},
                 ["hum", "zeppelin"], "cross", "Nothing.")
    assert review.problems(q, SECTIONS) == [
        'the label "Appendix" matches no section of 1111.0001',
        "9999.0009 is not downloaded",
        'the keyword "zeppelin" is not in the gold sections',
    ]
    assert review.problems(HUM, SECTIONS) == [] and review.problems(TRAIN, SECTIONS) == []
    html = page([HUM, q])
    assert "the label &quot;Appendix&quot; matches no section of 1111.0001" in html
    assert "1 question has a problem found by script" in html
    assert "No problems found by script" in page()


def test_a_gold_paper_without_labels_counts_whole_and_says_so():
    q = Question("q-any", "What is in the widgets paper?", [WIDGETS], [], ["hum"], "factual", "Widgets.")
    html = page([q])
    assert review.problems(q, SECTIONS) == []
    assert "no section labels: any section of this paper counts" in html
    assert "They <mark>hum</mark> quietly." not in html and "They hum quietly." not in html  # nothing to check against


def report(**verdicts):
    return {"systems": {name: {"questions": [{"id": "q-hum",
                                              "correctness": {"verdict": v, "reason": f"{name} reason"}}]}
                        for name, v in verdicts.items()}}


def test_grades_come_from_judge_reports_and_only_a_miss_shows_its_reason():
    grades = review.grades({"judge.json": report(plain="partial", agentic="correct"),
                            "judge-cost.json": report(plain="incorrect")})
    assert grades == {"q-hum": [("plain", "judge.json", "partial", "plain reason"),
                                ("agentic", "judge.json", "correct", "agentic reason"),
                                ("plain", "judge-cost.json", "incorrect", "plain reason")]}
    html = page(grades=grades)
    assert "plain reason" in html and "agentic reason" not in html
    assert "Fully correct in 1 of 3 gradings" in html and "plain, run 2" in html and "plain, run 3" in html
    assert '<article id="q-hum" data-missed="1">' in html
    assert '<article id="q-train" data-missed="0">' in html  # no grades, so nothing was missed
    assert "No grades for this question" in html


def test_a_question_every_grading_got_right_says_so_in_one_line():
    html = page(grades=review.grades({"judge.json": report(plain="correct"), "mine.json": report(plain="correct")}))
    assert "Fully correct in 2 of 2 gradings" in html and "plain reason" not in html and "mine.json" not in html
    assert "plain, mine.json" in page(grades=review.grades({"mine.json": report(plain="partial")}))


def test_a_report_without_correctness_grades_is_ignored():
    assert review.grades({"judge.json": {"systems": {"plain": {"questions": [{"id": "q-hum", "claims": []}]}}},
                          "other.json": {"date": "x"}}) == {}


def test_each_question_has_its_own_verdict_and_note_and_the_page_is_self_contained():
    html = page()
    for q in (HUM, TRAIN):
        assert html.count(f'name="verdict-{q.id}"') == 3 and f'id="note-{q.id}"' in html
    assert "localStorage" in html and "Download my review" in html
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", html, re.IGNORECASE)
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=|https?://", html, re.IGNORECASE)
    assert "prefers-color-scheme: dark" in html


def questions_file(tmp_path, *questions):
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(q.__dict__) for q in questions), encoding="utf-8")
    return path


def test_command_writes_the_page_from_the_downloaded_papers(tmp_path, capsys):
    add_paper(METAS[WIDGETS], {"Intro": "Widgets are small devices. They hum quietly.", "Method": "Gradient descent."})
    judge = tmp_path / "judge.json"
    judge.write_text(json.dumps(report(plain="partial")), encoding="utf-8")
    out = tmp_path / "sheet" / "review.html"
    code = review.main(["--questions", str(questions_file(tmp_path, HUM)), "--judge", str(judge),
                        str(tmp_path / "missing.json"), "--out", str(out)])
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert "They <mark>hum</mark> quietly." in html and "plain reason" in html and "Gradient descent." not in html
    printed = capsys.readouterr().out
    assert str(out) in printed and "1 question" in printed and "No problems found by script" in printed


def test_command_reports_problems_and_still_writes_the_page(tmp_path, capsys):
    add_paper(METAS[WIDGETS], {"Intro": "Widgets are small devices."})
    out = tmp_path / "review.html"
    assert review.main(["--questions", str(questions_file(tmp_path, HUM)), "--judge", "--out", str(out)]) == 0
    assert 'q-hum: the keyword "hum" is not in the gold sections' in capsys.readouterr().out
    assert out.is_file()


def test_command_needs_downloaded_papers(tmp_path, capsys):
    out = tmp_path / "review.html"
    assert review.main(["--questions", str(questions_file(tmp_path, HUM)), "--out", str(out)]) == 1
    assert "download the reading list first" in capsys.readouterr().err and not out.exists()
