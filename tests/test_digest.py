"""The daily digest: papers newly submitted to chosen arXiv categories, one saved file a day."""
import json
import urllib.error
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app import arxiv, cli, digest, library, main
from app.config import settings
from tests.test_corpus import add_paper, meta
from tests.test_library import asked

NEWEST = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)
DAY = date(2026, 12, 9)
ENTRY = """<entry><id>http://arxiv.org/abs/{id}v1</id><published>{published}</published>
<title>Paper {id}</title><summary>We study gears. They turn.</summary>
<author><name>Ada Smith</name></author><author><name>Bo Lee</name></author>
<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.RO"/></entry>"""


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


class Arxiv:
    """A pretend arXiv holding papers submitted one hour apart, the newest at NEWEST; answers newest first."""

    def __init__(self, monkeypatch, count: int = 40, newest: datetime = NEWEST):
        self.calls: list[dict[str, str]] = []
        self.papers = [(f"2612.{i:05d}", newest - timedelta(hours=i)) for i in range(count)]
        monkeypatch.setattr(arxiv, "_http_get", self.get)

    def get(self, url: str) -> bytes:
        q = asked(url)
        self.calls.append(q)
        assert q["sortBy"] == "submittedDate" and q["sortOrder"] == "descending"
        start = int(q.get("start", 0))
        page = self.papers[start:start + int(q["max_results"])]
        entries = "".join(ENTRY.format(id=i, published=stamp(when)) for i, when in page)
        return ('<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom" '
                'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
                f"<opensearch:totalResults>{len(self.papers)}</opensearch:totalResults>{entries}</feed>").encode()

    def add_newer(self, hours: list[int], newest: datetime, month: str = "2613") -> None:
        """Papers submitted the given numbers of hours before a new newest time."""
        fresh = [(f"{month}.{h:05d}", newest - timedelta(hours=h)) for h in hours]
        self.papers = sorted(fresh + self.papers, key=lambda p: p[1], reverse=True)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(main, "_corpus", None)
    monkeypatch.setattr(library, "reading_list_ids", lambda: ["1111.0001"])
    monkeypatch.setattr(settings, "digest_categories", [])
    monkeypatch.setattr(settings, "digest_keywords", [])
    monkeypatch.setattr(settings, "add_papers", True)
    monkeypatch.setattr(digest, "today", lambda: DAY)


def ids(made: dict) -> list[str]:
    return [p["id"] for p in made["papers"]]


# ---------- what is asked of arXiv ----------

def test_the_query_names_the_categories_and_the_keywords():
    assert digest.query(["cs.RO"], []) == "cat:cs.RO"
    assert digest.query(["cs.RO", "cs.LG"], []) == "(cat:cs.RO OR cat:cs.LG)"
    assert digest.query(["cs.RO", "cs.LG"], ["imitation learning", "grasp"]) == (
        '(cat:cs.RO OR cat:cs.LG) AND '
        '(ti:"imitation learning" OR abs:"imitation learning" OR ti:"grasp" OR abs:"grasp")')


@pytest.mark.parametrize("categories, keywords", [
    (["cs.RO OR all:x"], []), (["cs.RO)"], []), ([""], []), (["CS.RO"], []), (["cs.RO"] * 11, []),
    (["cs.RO"], ['a"b']), (["cs.RO"], ["a) OR all:x"]), (["cs.RO"], ["x" * 61]), (["cs.RO"], ["robot"] * 11),
    (["cs.RO"], [""]),
])
def test_a_category_or_keyword_that_is_not_one_never_reaches_arxiv(monkeypatch, categories, keywords):
    net = Arxiv(monkeypatch)
    with pytest.raises(ValueError):
        digest.make(categories, keywords)
    assert net.calls == []


def test_the_choice_is_what_was_passed_then_the_settings_then_the_library(monkeypatch):
    with pytest.raises(ValueError, match="DIGEST_CATEGORIES"):
        digest.chosen()
    add_paper(meta("1111.0001"), {"Intro": "text"})  # cs.LG
    add_paper(meta("1111.0002"), {"Intro": "text"})
    other = meta("1111.0003")
    other.primary_category = "cs.RO"
    add_paper(other, {"Intro": "text"})
    assert digest.chosen() == (["cs.LG", "cs.RO"], [])  # the most common first
    monkeypatch.setattr(settings, "digest_categories", ["stat.ML"])
    monkeypatch.setattr(settings, "digest_keywords", ["gears"])
    assert digest.chosen() == (["stat.ML"], ["gears"])
    assert digest.chosen([" cs.CV ", "cs.CV"], []) == (["cs.CV"], [])  # trimmed, repeats dropped, no keywords
    assert digest.chosen(None, ["Robot  Arms"]) == (["stat.ML"], ["Robot Arms"])


# ---------- which papers are new ----------

def test_the_first_digest_holds_the_last_day_of_submissions_and_is_saved(monkeypatch):
    net = Arxiv(monkeypatch)
    made = digest.make(["cs.RO"], [])
    assert ids(made) == [f"2612.{i:05d}" for i in range(24)]  # 24 hourly papers: within a day of the newest
    assert made["date"] == "2026-12-09" and made["categories"] == ["cs.RO"] and made["keywords"] == []
    assert made["newest"] == stamp(NEWEST) and made["after"] == stamp(NEWEST - timedelta(days=1))
    assert made["truncated"] is False and len(net.calls) == 1
    assert net.calls[0]["search_query"] == "cat:cs.RO"
    first = made["papers"][0]
    assert first == {"id": "2612.00000", "title": "Paper 2612.00000", "authors": ["Ada Smith", "Bo Lee"], "year": 2026,
                     "category": "cs.RO", "abstract": "We study gears. They turn.", "published": stamp(NEWEST)}
    saved = settings.data_dir / "digests" / "2026-12-09.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == made == digest.latest()
    assert [p.name for p in saved.parent.iterdir()] == ["2026-12-09.json"]  # no temporary file left


def test_the_next_digest_starts_where_the_last_one_ended_even_after_a_weekend(monkeypatch):
    net = Arxiv(monkeypatch)
    digest.make(["cs.RO"], [])
    monday = NEWEST + timedelta(days=3)
    net.add_newer([0, 30, 60], monday)  # submitted over three days, none of them in the last digest
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=3))
    made = digest.make(["cs.RO"], [])
    assert ids(made) == ["2613.00000", "2613.00030", "2613.00060"]
    assert made["after"] == stamp(NEWEST) and made["newest"] == stamp(monday)


def test_making_the_digest_again_on_the_same_day_covers_the_same_papers(monkeypatch):
    net = Arxiv(monkeypatch)
    digest.make(["cs.RO"], [])
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=1))
    net.add_newer([0, 5], NEWEST + timedelta(days=1))
    first = digest.make(["cs.RO"], [])
    net.add_newer([0], NEWEST + timedelta(days=1, hours=2), month="2614")
    again = digest.make(["cs.RO"], [])
    assert ids(first) == ["2613.00000", "2613.00005"]
    assert ids(again) == ["2614.00000"] + ids(first) and again["after"] == stamp(NEWEST)
    assert len(list((settings.data_dir / "digests").iterdir())) == 2


def test_a_different_choice_starts_over_with_the_last_day(monkeypatch):
    net = Arxiv(monkeypatch)
    digest.make(["cs.RO"], [])
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=1))
    net.add_newer([0], NEWEST + timedelta(hours=1))
    assert len(digest.make(["cs.RO"], ["gears"])["papers"]) == 24  # a day's papers, not only the one since yesterday
    assert len(digest.make(["cs.LG"], [])["papers"]) == 24


def test_the_same_choice_in_another_order_carries_on(monkeypatch):
    fake = Arxiv(monkeypatch)
    digest.make(["cs.RO", "cs.LG"], ["robot arm", "gears"])
    fake.add_newer([0, 5, 60], NEWEST + timedelta(days=3))
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=3))
    # without a choice the categories come from the library, most papers first: adding a paper can reorder them
    made = digest.make(["cs.LG", "cs.RO"], ["gears", "Robot arm"])
    assert made["after"] == stamp(NEWEST) and len(ids(made)) == 3


def test_a_digest_goes_back_a_week_at_most(monkeypatch):
    net = Arxiv(monkeypatch, count=30)
    digest.make(["cs.RO"], [])
    later = NEWEST + timedelta(days=30)
    net.add_newer([0, 24 * 6, 24 * 8], later)
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=30))
    made = digest.make(["cs.RO"], [])
    assert ids(made) == ["2613.00000", "2613.00144"] and made["after"] == stamp(later - timedelta(days=7))


def test_a_day_with_nothing_new_is_an_empty_digest_that_keeps_its_place(monkeypatch):
    net = Arxiv(monkeypatch)
    digest.make(["cs.RO"], [])
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=1))
    empty = digest.make(["cs.RO"], [])
    assert empty["papers"] == [] and empty["newest"] == stamp(NEWEST) and empty["after"] == stamp(NEWEST)
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=2))
    net.add_newer([0], NEWEST + timedelta(days=2))
    assert ids(digest.make(["cs.RO"], [])) == ["2613.00000"]


def test_categories_with_no_papers_at_all_give_an_empty_digest(monkeypatch):
    Arxiv(monkeypatch, count=0)
    made = digest.make(["cs.RO"], [])
    assert made["papers"] == [] and made["newest"] is None and made["after"] is None


def test_a_long_day_is_read_page_by_page_up_to_the_limit(monkeypatch):
    net = Arxiv(monkeypatch, count=400, newest=NEWEST)
    net.papers = [(pid, NEWEST - timedelta(minutes=i)) for i, (pid, _) in enumerate(net.papers)]  # 400 in 7 hours
    made = digest.make(["cs.RO"], [], limit=250)
    assert len(made["papers"]) == 250 and len(set(ids(made))) == 250 and made["truncated"] is True
    assert [(c["start"], c["max_results"]) for c in net.calls] == [("0", "100"), ("100", "100"), ("200", "100")]
    net.calls.clear()
    whole = digest.make(["cs.RO"], [], limit=500)
    assert len(whole["papers"]) == 400 and whole["truncated"] is False and len(net.calls) == 5


def test_the_latest_digest_is_the_newest_readable_file(monkeypatch):
    assert digest.latest() is None
    Arxiv(monkeypatch)
    made = digest.make(["cs.RO"], [])
    folder = settings.data_dir / "digests"
    (folder / "2026-12-10.json").write_text("{ not json")
    (folder / "2026-12-11.json").write_text('["a list"]')
    (folder / "notes.txt").write_text("not a digest")
    assert digest.latest() == made


# ---------- the command line ----------

def test_cli_prints_the_digest_and_marks_papers_already_added(monkeypatch, capsys):
    Arxiv(monkeypatch, count=3)
    add_paper(meta("2612.00001"), {"Intro": "text"})
    assert cli.main(["digest", "--cat", "cs.RO", "--about", "gear trains"]) == 0
    out = capsys.readouterr().out
    assert 'New on arXiv in cs.RO about "gear trains": 3 papers' in out
    assert "2612.00000  cs.RO  Paper 2612.00000 - Smith, Lee\n" in out
    assert "2612.00001  cs.RO  Paper 2612.00001 - Smith, Lee  (added)\n" in out
    assert "2026-12-09.json" in out and "python -m app.cli add ID" in out


def test_cli_shows_the_saved_digest_without_asking_arxiv(monkeypatch, capsys):
    assert cli.main(["digest", "--saved"]) == 1
    assert "No digest has been made yet" in capsys.readouterr().err
    net = Arxiv(monkeypatch, count=2)
    cli.main(["digest", "--cat", "cs.RO"])
    net.calls.clear()
    capsys.readouterr()
    assert cli.main(["digest", "--saved"]) == 0
    assert "New on arXiv in cs.RO: 2 papers" in capsys.readouterr().out and net.calls == []


def test_cli_says_when_nothing_is_new_and_when_the_limit_cut_the_list(monkeypatch, capsys):
    net = Arxiv(monkeypatch, count=5)
    assert cli.main(["digest", "--cat", "cs.RO", "-n", "2"]) == 0
    assert "the 2 newest are shown" in capsys.readouterr().out
    net.papers = []
    monkeypatch.setattr(digest, "today", lambda: DAY + timedelta(days=1))
    assert cli.main(["digest", "--cat", "cs.RO"]) == 0
    assert "Nothing new on arXiv in cs.RO" in capsys.readouterr().out


def test_cli_reports_a_missing_choice_and_a_throttled_arxiv(monkeypatch, capsys):
    assert cli.main(["digest"]) == 1
    assert "DIGEST_CATEGORIES" in capsys.readouterr().err

    def throttled(url):
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", None, None)

    monkeypatch.setattr(arxiv, "_http_get", throttled)
    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    assert cli.main(["digest", "--cat", "cs.RO"]) == 1
    assert "throttling" in capsys.readouterr().err
    assert digest.latest() is None


# ---------- the API and the page ----------

@pytest.fixture
def api():
    return TestClient(main.app, base_url="http://localhost")


def test_api_makes_a_digest_and_serves_the_saved_one(monkeypatch, api):
    net = Arxiv(monkeypatch, count=3)
    add_paper(meta("2612.00002"), {"Intro": "text"})
    assert api.get("/api/digest").json() == {"digest": None, "categories": ["cs.LG"], "keywords": []}
    made = api.post("/api/digest", json={"categories": ["cs.RO"], "keywords": ["gears"]})
    assert made.status_code == 200
    body = made.json()["digest"]
    assert [(p["id"], p["added"]) for p in body["papers"]] == [
        ("2612.00000", False), ("2612.00001", False), ("2612.00002", True)]
    assert body["categories"] == ["cs.RO"] and body["keywords"] == ["gears"]
    net.calls.clear()
    assert api.get("/api/digest").json()["digest"] == body and net.calls == []


def test_api_uses_the_server_choice_when_none_is_sent(monkeypatch, api):
    net = Arxiv(monkeypatch, count=1)
    monkeypatch.setattr(settings, "digest_categories", ["stat.ML"])
    assert api.post("/api/digest", json={}).json()["digest"]["categories"] == ["stat.ML"]
    assert net.calls[0]["search_query"] == "cat:stat.ML"


def test_api_says_what_is_wrong(monkeypatch, api):
    net = Arxiv(monkeypatch)
    bad = api.post("/api/digest", json={"categories": ["cs.RO OR all:x"]})
    assert bad.status_code == 422 and "category" in bad.json()["detail"] and net.calls == []
    assert api.post("/api/digest", json={"categories": ["cs.RO"] * 11}).status_code == 422

    def throttled(url):
        raise urllib.error.HTTPError(url, 503, "Unavailable", None, None)

    monkeypatch.setattr(arxiv, "_http_get", throttled)
    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    down = api.post("/api/digest", json={"categories": ["cs.RO"]})
    assert down.status_code == 503 and "throttling" in down.json()["detail"]


def test_api_making_a_digest_is_guarded_like_adding_a_paper(monkeypatch, api):
    net = Arxiv(monkeypatch)
    cross = api.post("/api/digest", json={"categories": ["cs.RO"]}, headers={"Origin": "http://evil.example"})
    assert cross.status_code == 403
    monkeypatch.setattr(settings, "api_token", SecretStr("s3cret"))
    assert api.post("/api/digest", json={"categories": ["cs.RO"]}).status_code == 401
    monkeypatch.setattr(settings, "api_token", None)
    monkeypatch.setattr(settings, "add_papers", False)
    assert api.post("/api/digest", json={"categories": ["cs.RO"]}).status_code == 403
    assert net.calls == []


def test_the_page_has_the_digest_only_when_adding_is_on(api, monkeypatch):
    assert '<div id="digest">' in api.get("/").text
    monkeypatch.setattr(settings, "add_papers", False)
    assert '<div id="digest" hidden>' in api.get("/").text
