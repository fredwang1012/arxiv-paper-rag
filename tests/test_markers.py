"""The [n] of an answer are links on the page, each to the quote it cites in the references.

The page has no build step and no test runner of its own. The cutting of an answer into text and links is one
function with no page in it, so it is run here with Node, straight out of the served file.
"""
import json
import re
import shutil
import subprocess

import pytest

from app import answer, main

PAGE = (main.STATIC / "index.html").read_text(encoding="utf-8")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node runs the page's own function")


def parts(text: str, cited: list[int]) -> list:
    """What the page's markerParts returns: a string for text, {n, text} for a number that becomes a link."""
    source = re.search(r"// markerParts:start\n(.*?)// markerParts:end", PAGE, re.S).group(1)
    script = (f"{source}\nprocess.stdout.write(JSON.stringify("
              f"markerParts({json.dumps(text)}, new Set({json.dumps(cited)}))));")
    done = subprocess.run(["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def link(n: int, text: str) -> dict:
    return {"n": n, "text": text}


def test_the_page_reads_markers_with_the_servers_own_pattern():
    assert f"const MARKER = /{answer._MARKER.pattern}/g;" in PAGE


@needs_node
def test_a_cited_number_becomes_a_link_with_its_brackets():
    assert parts("It hums [1].", [1]) == ["It hums ", link(1, "[1]"), "."]
    assert parts("[9][12] say so", [9, 12]) == [link(9, "[9]"), link(12, "[12]"), " say so"]


@needs_node
def test_each_number_of_a_list_or_a_range_is_its_own_link():
    assert parts("Both [1, 2] agree.", [1, 2]) == ["Both ", link(1, "[1"), ", ", link(2, "2]"), " agree."]
    assert parts("See [3-5].", [3, 4, 5]) == ["See ", link(3, "[3"), "-", link(5, "5]"), "."]
    assert parts("See [3–5].", [3, 5]) == ["See ", link(3, "[3"), "–", link(5, "5]"), "."]


@needs_node
def test_a_number_with_no_citation_stays_text():
    assert parts("Unknown [4] here.", [1]) == ["Unknown [4] here."]
    assert parts("Mixed [1, 7].", [1]) == ["Mixed ", link(1, "[1"), ", 7]."]
    assert parts("Mixed [7, 1].", [1]) == ["Mixed [7, ", link(1, "1]"), "."]


@needs_node
def test_brackets_that_are_not_markers_are_left_alone():
    for text in ("f[x] and [a]", "a list [1.5] of [one]", "no markers at all", "", "an open [3 bracket"):
        assert parts(text, [1, 3, 5]) == ([text] if text else [])


@needs_node
@pytest.mark.parametrize("text", [
    "The core emits r_t [9][12]. If it exceeds 0.5 [9, 1], control returns [10].\n\nSecond paragraph [ 2 ].",
    "Ranges [1-3] and [4–6], lists [7,8, 9] and a stray [x] or [12",
    "Unicode stays whole: naïve café [1] — 日本語 [2] 😀 [3].",
])
def test_the_pieces_give_the_answer_back_and_agree_with_the_server_on_what_is_a_marker(text):
    cited = sorted(answer.marker_numbers(text))
    got = parts(text, cited)
    assert "".join(p if isinstance(p, str) else p["text"] for p in got) == text
    assert {p["n"] for p in got if not isinstance(p, str)} <= set(cited)
    # every number written in a marker is linked; the inside of a range is only pointed at by its ends
    written = {int(n) for body in answer._MARKER.findall(text) for n in re.findall(r"\d+", body)}
    assert {p["n"] for p in got if not isinstance(p, str)} == written


def test_the_answer_is_drawn_with_links_to_the_quote_of_each_passage():
    assert '$("answer").replaceChildren(linkedAnswer(data))' in PAGE
    assert 'box.id = "cite-" + n' in PAGE and 'a.href = "#cite-" + part.n' in PAGE
    # the text of an answer, a quote or a title is still only ever put on the page as text
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", PAGE, re.IGNORECASE)
