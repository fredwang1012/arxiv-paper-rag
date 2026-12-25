"""Adding and removing papers by arXiv id: the library functions, the command line, the API and the eval's view."""
import gzip
import json
import urllib.error
import urllib.parse

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import arxiv, cli, evaluate, library, main, serve
from app import corpus as corpus_mod
from app.config import settings
from tests.test_corpus import add_paper, meta

NEW = "1706.03762"
ENTRY = """<entry><id>http://arxiv.org/abs/{id}v5</id><published>2017-06-12T17:57:34Z</published>
<title>{title}</title><summary>We propose the Transformer.</summary>
<author><name>Ashish Vaswani</name></author><author><name>Noam Shazeer</name></author>
<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.CL"/></entry>"""
SOURCE = gzip.compress(rb"\documentclass{article}\begin{document}\section{Model}"
                       rb"The Transformer relies entirely on attention.\end{document}")
TITLES = {NEW: "Attention Is All You Need", "2104.04692": "Not All Attention Is All You Need",
          "2303.04137": "Diffusion Policy"}


def feed(*ids, total=None):
    entries = "".join(ENTRY.format(id=i, title=TITLES[i]) for i in ids)
    return (f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" '
            f'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
            f'<opensearch:totalResults>{len(ids) if total is None else total}</opensearch:totalResults>'
            f'{entries}</feed>').encode()


def asked(url: str) -> dict[str, str]:
    """The query part of a requested URL, decoded."""
    return {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()}


@pytest.fixture
def net(monkeypatch):
    """A pretend arXiv; returns the list of URLs asked for.

    It knows the paper NEW by id. A title search finds NEW, a keyword search finds two papers of 40.
    """
    calls: list[str] = []

    def get(url: str) -> bytes:
        calls.append(url)
        if "/api/query" in url:
            q = asked(url)
            if "id_list" in q:
                return feed(NEW) if q["id_list"] == NEW else feed()
            if q["search_query"].startswith('ti:"'):
                return feed(NEW) if "attention" in q["search_query"].lower() else feed()
            return feed("2104.04692", NEW, total=40) if "attention" in q["search_query"] else feed()
        return SOURCE if "/e-print/" in url else b"%PDF-1.5 fake"

    monkeypatch.setattr(arxiv, "_http_get", get)
    return calls


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(main, "_corpus", None)
    monkeypatch.setattr(main, "_llm", None)
    monkeypatch.setattr(library, "reading_list_ids", lambda: ["1111.0001"])


def widgets():
    """A reading-list paper, complete on disk."""
    folder = add_paper(meta("1111.0001", "Neural Widgets"), {"Intro": "Widgets are small devices. They hum quietly."})
    (folder / "paper.pdf").write_bytes(b"%PDF-1.5 fake")
    return folder


# ---------- ids ----------

@pytest.mark.parametrize("text, paper_id", [
    ("1706.03762", "1706.03762"), ("  1706.03762v5 ", "1706.03762"), ("arXiv:1706.03762", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762v2", "1706.03762"), ("http://arxiv.org/pdf/1706.03762", "1706.03762"),
    ("arxiv.org/pdf/1706.03762v1.pdf", "1706.03762"), ("2206.11795", "2206.11795"),
    ("cs/0112017", "cs/0112017"), ("https://arxiv.org/abs/math.GT/0309136v1", "math.GT/0309136"),
])
def test_an_id_is_read_out_of_what_a_person_pastes(text, paper_id):
    assert library.normalize_id(text) == paper_id


@pytest.mark.parametrize("text", [
    "", "attention is all you need", "1706.0376", "../../etc/passwd", "1706.03762/../x", "1706.03762?x=1",
    "https://example.org/abs/1706.03762", "https://arxiv.org.evil.example/abs/1706.03762", "1706.03762 1511.06279",
    "x" * 300])
def test_anything_else_is_not_an_id(text):
    with pytest.raises(ValueError, match="arXiv id"):
        library.normalize_id(text)


# ---------- add and remove ----------

def test_adding_a_paper_downloads_its_metadata_source_and_pdf(net):
    m, added = library.add("https://arxiv.org/abs/1706.03762v5")
    assert added and (m.id, m.title, m.year) == (NEW, "Attention Is All You Need", 2017)
    folder = arxiv.paper_dir(NEW)
    assert {f.name for f in folder.iterdir()} == {"meta.json", "source.gz", "paper.pdf"}
    assert len(net) == 3 and f"id_list={NEW}" in net[0]


def test_adding_a_paper_that_is_already_there_asks_arxiv_nothing(net):
    library.add(NEW)
    net.clear()
    m, added = library.add(NEW + "v2")
    assert not added and m.id == NEW and net == []


def test_adding_a_half_downloaded_paper_fetches_only_what_is_missing(net):
    library.add(NEW)
    (arxiv.paper_dir(NEW) / "paper.pdf").unlink()
    net.clear()
    m, added = library.add(NEW)
    assert added and len(net) == 1 and "/pdf/" in net[0]


def test_an_id_arxiv_does_not_know_is_reported_and_leaves_nothing_behind(net):
    with pytest.raises(library.UnknownPaper, match="2401.00001"):
        library.add("2401.00001")
    assert not arxiv.paper_dir("2401.00001").exists()


def test_a_bad_id_never_reaches_the_network(net):
    with pytest.raises(ValueError):
        library.add("../../secrets")
    assert net == []


def test_removing_a_paper_deletes_its_folder(net):
    library.add(NEW)
    assert library.remove("arXiv:" + NEW).id == NEW
    assert not arxiv.paper_dir(NEW).exists()


def test_removing_refuses_reading_list_papers_unknown_papers_and_bad_ids(net):
    widgets()
    with pytest.raises(library.OnReadingList, match="1111.0001"):
        library.remove("1111.0001")
    assert arxiv.paper_dir("1111.0001").is_dir()
    with pytest.raises(library.UnknownPaper):
        library.remove("2401.00001")
    with pytest.raises(ValueError):
        library.remove("..")


# ---------- the command line ----------

def test_cli_add_downloads_and_indexes(net, capsys):
    widgets()
    assert cli.main(["add", NEW, "1111.0001"]) == 0
    out = capsys.readouterr().out
    assert f"Added {NEW}  Attention Is All You Need" in out and "Already there: 1111.0001  Neural Widgets" in out
    assert "from 2 papers" in out
    assert cli.main(["papers"]) == 0 and NEW in capsys.readouterr().out


@pytest.mark.parametrize("arg, says", [
    ("not-an-id", "not an arXiv id"), ("2401.00001", "arXiv has no paper with the id 2401.00001")])
def test_cli_add_says_what_is_wrong_with_an_id(net, capsys, arg, says):
    assert cli.main(["add", arg]) == 1
    err = capsys.readouterr().err
    assert says in err and len(err.strip().splitlines()) == 1


def test_cli_add_reports_a_throttled_arxiv(monkeypatch, capsys):
    def throttled(url):
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", None, None)

    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    monkeypatch.setattr(arxiv, "_http_get", throttled)
    assert cli.main(["add", NEW]) == 1
    assert "arXiv is throttling requests (HTTP 429)" in capsys.readouterr().err


def test_a_paper_whose_download_failed_is_not_in_the_library_and_can_be_added_again(net, api, monkeypatch):
    widgets()
    working = arxiv._http_get
    monkeypatch.setattr(arxiv, "_http_get", lambda url: b"<html>slow down</html>" if "/pdf/" in url else working(url))
    assert api.post("/api/papers", json={"id": NEW}).status_code == 503
    assert [p["id"] for p in api.get("/api/papers").json()] == ["1111.0001"]
    assert NEW not in library.downloaded()  # so a search still offers to add it
    monkeypatch.setattr(arxiv, "_http_get", working)
    assert api.post("/api/papers", json={"id": NEW}).status_code == 201


def test_cli_remove(net, capsys):
    widgets()
    library.add(NEW)
    assert cli.main(["remove", NEW]) == 0
    assert f"Removed {NEW}  Attention Is All You Need" in capsys.readouterr().out
    assert cli.main(["remove", "1111.0001"]) == 1
    assert "reading list" in capsys.readouterr().err
    assert cli.main(["remove", NEW]) == 1
    assert "is not downloaded" in capsys.readouterr().err


# ---------- the API ----------

@pytest.fixture
def api():
    return TestClient(main.app, base_url="http://localhost")


def test_api_adds_a_paper_and_serves_it_at_once(net, api):
    widgets()
    before = api.get("/api/papers").json()
    assert [(p["id"], p["listed"]) for p in before] == [("1111.0001", True)]
    r = api.post("/api/papers", json={"id": "arxiv.org/abs/" + NEW})
    assert r.status_code == 201
    assert r.json() == {"id": NEW, "title": "Attention Is All You Need", "authors": ["Ashish Vaswani", "Noam Shazeer"],
                        "year": 2017, "chunks": 1, "listed": False, "added": True}
    assert [(p["id"], p["listed"]) for p in api.get("/api/papers").json()] == [("1111.0001", True), (NEW, False)]
    again = api.post("/api/papers", json={"id": NEW})
    assert again.status_code == 200 and again.json()["added"] is False


def test_api_add_says_what_went_wrong(net, api, monkeypatch):
    assert api.post("/api/papers", json={"id": "nonsense"}).status_code == 422
    assert "arXiv id" in api.post("/api/papers", json={"id": "nonsense"}).json()["detail"]
    r = api.post("/api/papers", json={"id": "2401.00001"})
    assert r.status_code == 404 and "2401.00001" in r.json()["detail"]
    assert api.post("/api/papers", json={}).status_code == 422

    def throttled(url):
        raise urllib.error.HTTPError("u", 503, "Unavailable", None, None)

    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    monkeypatch.setattr(arxiv, "_http_get", throttled)
    r = api.post("/api/papers", json={"id": NEW})
    assert r.status_code == 503 and "throttling" in r.json()["detail"]


def test_api_add_is_guarded(net, api, monkeypatch):
    post = lambda **headers: api.post("/api/papers", json={"id": NEW}, headers=headers).status_code
    assert post(Origin="http://evil.example") == 403
    monkeypatch.setattr(settings, "api_token", SecretStr("s3cret-token"))
    assert post() == 401 and net == []
    assert post(**{"X-API-Token": "s3cret-token"}) == 201
    monkeypatch.setattr(settings, "add_papers", False)
    r = api.post("/api/papers", json={"id": "2206.11795"}, headers={"X-API-Token": "s3cret-token"})
    assert r.status_code == 403 and "ADD_PAPERS" in r.json()["detail"]
    assert api.delete(f"/api/papers/{NEW}", headers={"X-API-Token": "s3cret-token"}).status_code == 403


def test_api_add_does_not_count_as_a_question(net, api, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 1)
    assert api.post("/api/papers", json={"id": NEW}).status_code == 201
    assert api.post("/api/papers", json={"id": NEW}).status_code == 200


def test_api_refuses_more_papers_than_the_limit(net, api, monkeypatch):
    widgets()
    monkeypatch.setattr(settings, "max_papers", 1)
    r = api.post("/api/papers", json={"id": NEW})
    assert r.status_code == 409 and "MAX_PAPERS" in r.json()["detail"] and net == []


def test_api_removes_an_added_paper_and_keeps_the_reading_list(net, api):
    widgets()
    api.post("/api/papers", json={"id": NEW})
    r = api.delete(f"/api/papers/{NEW}")
    assert r.status_code == 200 and r.json() == {"removed": NEW}
    assert [p["id"] for p in api.get("/api/papers").json()] == ["1111.0001"]
    assert api.delete(f"/api/papers/{NEW}").status_code == 404
    r = api.delete("/api/papers/1111.0001")
    assert r.status_code == 409 and "reading list" in r.json()["detail"]
    assert api.delete("/api/papers/1111.0001", headers={"Origin": "http://evil.example"}).status_code == 403


def test_an_old_style_id_is_written_with_an_underscore_in_a_path(api):
    """cs/0112017 cannot be one path segment, so the page asks for cs_0112017 (no arXiv id has an underscore)."""
    folder = add_paper(meta("cs/0112017", "An Old Paper"), {"Intro": "Old papers have ids with a slash in them."})
    (folder / "paper.pdf").write_bytes(b"%PDF-1.5 fake")
    assert api.get("/api/papers/cs_0112017/pdf").status_code == 200
    assert api.get("/api/papers/cs_0112017/locate").json()["page"] is None
    assert api.delete("/api/papers/cs_0112017").json() == {"removed": "cs/0112017"}
    assert not folder.exists()


def test_the_page_has_the_add_form_only_when_adding_is_on(api, monkeypatch):
    assert '<form id="add">' in api.get("/").text
    monkeypatch.setattr(settings, "add_papers", False)
    page = api.get("/").text
    assert '<form id="add" hidden>' in page and '<form id="add">' not in page


def test_a_public_server_needs_a_token_before_strangers_can_add_papers(monkeypatch):
    monkeypatch.setattr(settings, "allowed_hosts", ["rag.example.org"])
    monkeypatch.setattr(settings, "ask_limit_per_hour", 10)
    monkeypatch.setattr(settings, "ask_limit_per_day", 200)
    (problem,) = serve.problems()
    assert "ADD_PAPERS=false" in problem and "API_TOKEN" in problem
    monkeypatch.setattr(settings, "add_papers", False)
    assert serve.problems() == []
    monkeypatch.setattr(settings, "add_papers", True)
    monkeypatch.setattr(settings, "api_token", SecretStr("t"))
    assert serve.problems() == []


# ---------- the eval ----------

def test_a_corpus_can_be_narrowed_to_some_papers():
    widgets()
    add_paper(meta("2222.0002", "Deep Gears"), {"Intro": "Gears turn and mesh."})
    whole = corpus_mod.build()
    part = whole.only({"2222.0002"})
    assert set(part.metas) == {"2222.0002"} and {c.paper_id for c in part.chunks} == {"2222.0002"}
    assert part.search("widgets hum", 5) == [] and whole.search("widgets hum", 5)
    assert len(whole.chunks) > len(part.chunks) and whole.only(set(whole.metas)).chunks == whole.chunks


def test_the_eval_searches_only_the_papers_its_questions_are_about(tmp_path, capsys):
    widgets()
    question = {"id": "q1", "question": "What sound do widgets make?", "papers": ["1111.0001"],
                "sections": ["Intro"], "keywords": ["hum"], "type": "factual", "answer": "A quiet hum."}
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(question) + "\n", encoding="utf-8")
    out = tmp_path / "out.json"
    assert evaluate.main(["--questions", str(questions), "--json", str(out)]) == 0
    alone, before = capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))
    # a paper added later that matches the question better than the gold one
    add_paper(meta("2222.0002", "What Sound Do Widgets Make"),
              {"Sound": "What sound do widgets make? Widgets make sound."})
    assert evaluate.main(["--questions", str(questions), "--json", str(out)]) == 0
    with_extra = capsys.readouterr().out
    note = "Leaving out 1 paper the questions do not use: 2222.0002" + chr(10)
    assert note in with_extra and with_extra.replace(note, "") == alone
    assert json.loads(out.read_text(encoding="utf-8"))["retrieval"] == before["retrieval"]


# ---------- searching arXiv ----------

@pytest.mark.parametrize("text, queries", [
    ("Attention is all you need",
     ['ti:"Attention is all you need"', "all:Attention AND all:all AND all:you AND all:need"]),
    ("  diffusion   policy ", ['ti:"diffusion policy"', "all:diffusion AND all:policy"]),
    ("transformers", ["all:transformers"]),
    ("meta-learning for robots", ['ti:"meta-learning for robots"', "all:meta-learning AND all:robots"]),
    ("to be or not to be", ['ti:"to be or not to be"']),
    ('au:"Chelsea Finn" AND cat:cs.RO', ['au:"Chelsea Finn" AND cat:cs.RO']),
    # a title with a colon in it is not a query in arXiv's syntax, which has no space after the field
    ("Learning for all: a study", ['ti:"Learning for all a study"', "all:Learning AND all:all AND all:study"]),
    ('what is "imitation learning"?',
     ['ti:"what is imitation learning"', "all:what AND all:imitation AND all:learning"]),
])
def test_what_a_person_types_becomes_arxiv_queries(text, queries):
    assert arxiv.search_queries(text) == queries


@pytest.mark.parametrize("text", ["", "   ", "?!", '""'])
def test_a_search_needs_words(text):
    with pytest.raises(ValueError, match="search"):
        arxiv.search_queries(text)


def test_search_puts_the_paper_with_that_title_first(net):
    found, total = arxiv.search("attention is all you need")
    assert [p.id for p in found] == [NEW, "2104.04692"] and total == 40  # no paper twice
    title, words = (asked(u) for u in net)
    assert title["search_query"] == 'ti:"attention is all you need"'
    assert words["search_query"] == "all:attention AND all:all AND all:you AND all:need"
    assert (words["start"], words["max_results"], words["sortBy"]) == ("0", "10", "relevance")


def test_search_pages_and_sorts_by_date_with_one_request(net):
    arxiv.search("attention is all you need", start=10, limit=5)
    arxiv.search("attention is all you need", newest=True)
    later, newest = (asked(u) for u in net)
    assert (later["start"], later["max_results"]) == ("10", "5") and later["search_query"].startswith("all:")
    assert (newest["sortBy"], newest["sortOrder"]) == ("submittedDate", "descending")


def test_search_reports_a_query_arxiv_cannot_read(monkeypatch):
    error = (b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/api/errors#x</id>'
             b"<title>Error</title><summary>incorrect id format</summary></entry></feed>")
    monkeypatch.setattr(arxiv, "_http_get", lambda url: error)
    with pytest.raises(ValueError, match="arXiv returned an error"):
        arxiv.search("ti:(((")
    monkeypatch.setattr(arxiv, "_http_get", lambda url: b"<html>Rate exceeded.</html><p>")
    with pytest.raises(arxiv.FetchError, match="throttled"):
        arxiv.search("transformers")


def test_cli_search_lists_papers_and_marks_the_ones_already_added(net, capsys):
    library.add(NEW)
    net.clear()
    assert cli.main(["search", "attention", "is", "all", "you", "need"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "2 of 40 papers on arXiv:"
    assert out[1].startswith(f"{NEW}  2017  Attention Is All You Need") and out[1].endswith("(added)")
    assert out[2].startswith("2104.04692  2017  Not All Attention") and "(added)" not in out[2]
    assert "python -m app.cli add" in out[-1]


def test_cli_search_with_nothing_found_or_arxiv_down(net, monkeypatch, capsys):
    assert cli.main(["search", "zebrafish"]) == 0
    assert "No papers on arXiv match" in capsys.readouterr().out

    def down(url):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(arxiv, "_http_get", down)
    assert cli.main(["search", "zebrafish"]) == 1
    assert "arXiv could not be reached" in capsys.readouterr().err


def test_api_search_returns_papers_and_says_which_are_added(net, api):
    api.post("/api/papers", json={"id": NEW})
    r = api.get("/api/arxiv/search", params={"q": "attention is all you need"})
    assert r.status_code == 200
    body = r.json()
    assert (body["total"], body["start"], body["next"]) == (40, 0, 10)
    assert [(p["id"], p["added"]) for p in body["results"]] == [(NEW, True), ("2104.04692", False)]
    assert body["results"][0] == {"id": NEW, "title": "Attention Is All You Need", "year": 2017, "category": "cs.CL",
                                  "authors": ["Ashish Vaswani", "Noam Shazeer"],
                                  "abstract": "We propose the Transformer.", "added": True}
    assert api.get("/api/arxiv/search", params={"q": "zebrafish"}).json() == {
        "total": 0, "start": 0, "next": None, "results": []}


def test_api_search_takes_an_id_or_a_link_as_that_one_paper(net, api):
    body = api.get("/api/arxiv/search", params={"q": f"https://arxiv.org/abs/{NEW}v5"}).json()
    assert [p["id"] for p in body["results"]] == [NEW] and body["total"] == 1 and body["next"] is None
    assert asked(net[-1])["id_list"] == NEW
    assert api.get("/api/arxiv/search", params={"q": "2401.00001"}).json()["results"] == []


def test_api_search_is_guarded_and_says_what_went_wrong(net, api, monkeypatch):
    get = lambda q="attention", **headers: api.get("/api/arxiv/search", params={"q": q}, headers=headers)
    assert get(Origin="http://evil.example").status_code == 403
    assert get(q="").status_code == 422 and get(q="x" * 301).status_code == 422
    r = get(q="?!")
    assert r.status_code == 422 and "search" in r.json()["detail"]
    monkeypatch.setattr(settings, "api_token", SecretStr("s3cret-token"))
    net.clear()
    assert get().status_code == 401 and net == []
    monkeypatch.setattr(settings, "api_token", None)
    monkeypatch.setattr(settings, "add_papers", False)
    assert get().status_code == 403

    def throttled(url):
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", None, None)

    monkeypatch.setattr(settings, "add_papers", True)
    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    monkeypatch.setattr(arxiv, "_http_get", throttled)
    r = get()
    assert r.status_code == 503 and "throttling" in r.json()["detail"]
