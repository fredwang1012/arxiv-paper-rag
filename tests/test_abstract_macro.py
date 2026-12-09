"""Papers that give their abstract as \\abstract{...} (Springer, MDPI, A&A and other journal classes) instead of
\\begin{abstract}...\\end{abstract}. Before, the abstract of such a paper was not indexed at all."""
import time

from app.latex import latex_sections
from tests.test_latex import by_path, doc, make_tar


def sections(tmp_path, body: str, pre: str = ""):
    return latex_sections(make_tar(tmp_path, {"a.tex": doc(body, pre)}))


def test_an_abstract_macro_in_the_body_is_the_abstract_and_is_not_repeated(tmp_path):
    s = sections(tmp_path, "\\abstract{We study \\emph{things}.}\n\\maketitle\nPreface words.\n\\section{Next}\nbody")
    assert s[0] == (["Abstract"], "We study things.")
    assert s[1] == (["Introduction"], "Preface words.")
    assert s[2][0] == ["1 Next"]
    assert sum("We study" in text for _, text in s) == 1


def test_an_abstract_macro_in_the_preamble_is_found(tmp_path):
    s = sections(tmp_path, "\\maketitle\n\\section{Intro}\nbody", pre="\\title{T}\n\\abstract{We study gears.}\n")
    assert s[0] == (["Abstract"], "We study gears.")
    assert [p for p, _ in s][1] == ["1 Intro"]


def test_nested_and_escaped_braces_stay_inside_the_abstract(tmp_path):
    s = sections(tmp_path, "\\abstract{Sets \\{a, b\\} and \\textbf{bold {nested}} text. End.}\n\\section{Next}\nbody")
    text = by_path(s)["Abstract"]
    assert text.startswith("Sets") and text.endswith("text. End.") and "nested" in text


def test_the_groups_of_a_structured_abstract_are_all_kept(tmp_path):
    """Astronomy & Astrophysics: \\abstract{context}{aims}{methods}{results}{conclusions}."""
    body = ("\\abstract{Context here.}{Aims here.}\n{Methods here.}{Results here.}{Conclusions here.}\n"
            "\\section{Next}\nbody")
    text = by_path(sections(tmp_path, body))["Abstract"]
    for part in ("Context here.", "Aims here.", "Methods here.", "Results here.", "Conclusions here."):
        assert part in text
    assert "body" not in text


def test_the_environment_wins_when_a_paper_has_both(tmp_path):
    body = "\\begin{abstract}\nThe real one.\n\\end{abstract}\n\\section{Next}\nbody"
    s = sections(tmp_path, body, pre="\\renewcommand\\abstract{\\section*{Summary}}\n")
    assert s[0] == (["Abstract"], "The real one.")


def test_a_definition_of_the_macro_is_not_an_abstract(tmp_path):
    for pre in ("\\renewcommand\\abstract{\\section*{Summary}}\n", "\\def\\abstract{\\textbf{Summary.}}\n",
                "\\newcommand{\\abstract}[1]{\\textbf{#1}}\n", "\\renewcommand{\\abstractname}{Summary}\n",
                "\\providecommand\\abstract{Nothing #1}\n"):
        s = sections(tmp_path, "\\section{Next}\nbody", pre=pre)
        assert "Abstract" not in by_path(s), pre


def test_macros_that_only_start_with_the_word_are_not_the_abstract(tmp_path):
    s = sections(tmp_path, "\\abstracttext{Not this.}\n\\abstractname\n\\section{Next}\nbody")
    assert "Abstract" not in by_path(s)


def test_an_abstract_that_never_closes_is_left_alone_and_the_paper_still_parses(tmp_path):
    s = sections(tmp_path, "\\abstract{It never ends.\n\\section{Next}\nbody words")
    assert "Abstract" not in by_path(s) and by_path(s)["1 Next"] == "body words"


def test_an_empty_abstract_is_no_section(tmp_path):
    assert "Abstract" not in by_path(sections(tmp_path, "\\abstract{}\n\\section{Next}\nbody"))


def test_many_unclosed_openers_do_not_make_parsing_slow(tmp_path):
    body = "\\abstract{ " * 20000 + "\n\\section{Next}\nbody"
    start = time.perf_counter()
    s = sections(tmp_path, body)
    assert time.perf_counter() - start < 3 and "Abstract" not in by_path(s)
