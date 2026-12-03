"""The PaperQA2 adapter's conversions and staging, with sessions shaped like paper-qa's; paper-qa is not needed."""
import csv
import logging
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app import answer as answer_mod
from app import arxiv, paperqa2
from app.config import settings
from app.llm import LLMError
from tests.test_agent import two_papers
from tests.test_answer import FakeLLM
from tests.test_pdflocate import PAGES, write_pdf
from app.llm import RawAnswer, RawVerdict, RawVerification


def ctx(cid, docname, name, text, score=7):
    doc = SimpleNamespace(docname=docname, file_location=None, dockey="k", citation="c")
    return SimpleNamespace(id=cid, score=score, text=SimpleNamespace(name=name, text=text, doc=doc))


def session(raw, contexts, ok=True, answer=None):
    return SimpleNamespace(raw_answer=raw, answer=answer or raw, contexts=contexts, has_successful_answer=ok)


def test_to_answer_numbers_used_contexts_in_citation_order():
    c = two_papers()
    s = session("Gears evolve (pqac-2). Widgets hum (pqac-1, pqac-2). See (Fig. 3).", [
        ctx("pqac-1", "1111.0001", "widgets pages 1-2", "Widgets hum quietly."),
        ctx("pqac-2", "2222.0002", "gears pages 3", "Gears are trained with evolutionary search."),
        ctx("pqac-9", "1111.0001", "unused", "never cited"),
    ])
    a = paperqa2.to_answer(s, c)
    assert a.text == "Gears evolve [1]. Widgets hum [1, 2]. See (Fig. 3)."
    assert [(p.number, p.chunk.paper_id, p.section) for p in a.passages] == [(1, "2222.0002", "gears pages 3"),
                                                                             (2, "1111.0001", "widgets pages 1-2")]
    assert [x.paper_id for x in a.citations] == ["2222.0002", "1111.0001"]
    assert all(x.quote == "" for x in a.citations) and a.unresolved_markers == [] and a.unmarked_citations == []


def test_unknown_documents_are_dropped_and_failed_answers_cite_nothing():
    c = two_papers()
    s = session("Claim (pqac-1). Other (pqac-x).", [ctx("pqac-1", "1111.0001", "w", "t"),
                                                    ctx("pqac-x", "somebook2020", "b", "t")])
    a = paperqa2.to_answer(s, c)
    assert a.text == "Claim [1]. Other (pqac-x)." and len(a.passages) == 1
    a = paperqa2.to_answer(session("", [], ok=False, answer="I cannot answer."), c)
    assert (a.text, a.citations, a.passages) == ("I cannot answer.", [], [])


def test_an_answer_paperqa2_is_unsure_of_keeps_its_citations():
    # its agent sets has_successful_answer=False when the answer leaves part of the question open; the answer it
    # wrote still cites its sources, and those are scored like any other
    c = two_papers()
    s = session("Widgets hum (pqac-1). Which paper borrows this is not stated.",
                [ctx("pqac-1", "1111.0001", "widgets pages 1-2", "Widgets hum quietly.")], ok=False)
    a = paperqa2.to_answer(s, c)
    assert a.text == "Widgets hum [1]. Which paper borrows this is not stated."
    assert [x.paper_id for x in a.citations] == ["1111.0001"]


def test_source_text_comes_from_the_docs_when_the_session_has_dropped_it():
    # paper-qa blanks each context's source text in the response it returns; the Docs it filled still have it
    c = two_papers()
    blank = ctx("pqac-1", "1111.0001", "1111.0001 pages 1-2", "")
    blank.context = "A summary PaperQA2 wrote of the page."
    a = paperqa2.to_answer(session("Widgets hum (pqac-1).", [blank]), c,
                           {"1111.0001 pages 1-2": "Widgets hum quietly in the dark."})
    assert a.passages[0].chunk.text == "Widgets hum quietly in the dark."
    a = paperqa2.to_answer(session("Widgets hum (pqac-1).", [blank]), c)  # no source text at all: its summary
    assert a.passages[0].chunk.text == "A summary PaperQA2 wrote of the page."


def test_ask_hands_paperqa2_a_docs_and_reads_the_source_texts_from_it():
    pqa = object.__new__(paperqa2.PaperQA2)
    blank = ctx("pqac-1", "1111.0001", "1111.0001 pages 1-2", "")

    async def query(question, settings, docs):
        docs.texts.append(SimpleNamespace(name="1111.0001 pages 1-2", text="Widgets hum quietly in the dark."))
        return SimpleNamespace(session=session("Widgets hum (pqac-1).", [blank]), status="success")

    pqa._query, pqa.settings, pqa.corpus = query, None, two_papers()
    pqa._docs = lambda: SimpleNamespace(texts=[])
    a = pqa.ask("q")
    assert a.text == "Widgets hum [1]." and a.passages[0].chunk.text == "Widgets hum quietly in the dark."


def test_paper_id_of_looks_in_every_field():
    known = {"1511.06279", "2003.06085"}
    assert paperqa2.paper_id_of(SimpleNamespace(docname="reed2015", file_location="/x/1511.06279.pdf"), known) == \
        "1511.06279"
    assert paperqa2.paper_id_of(SimpleNamespace(docname="x", citation="… arXiv:2003.06085"), known) == "2003.06085"
    assert paperqa2.paper_id_of(SimpleNamespace(docname="x"), known) is None


def test_claim_check_runs_on_converted_answers():
    c = two_papers()
    a = paperqa2.to_answer(session("Gears evolve (pqac-2).", [ctx("pqac-2", "2222.0002", "g", "Gears evolve.")]), c)
    llm = FakeLLM(RawAnswer(answer="", citations=[]),
                  RawVerification(verdicts=[RawVerdict(claim=1, passage=1, verdict="supported", reason="")]))
    answer_mod.check_support(a, llm)
    assert [(s.claim, s.verdict) for s in a.support] == [("Gears evolve [1].", "supported")]
    (claims, passages), = llm.verify_calls
    assert passages[0].chunk.text == "Gears evolve."


def test_stage_copies_pdfs_and_writes_a_manifest(tmp_path):
    c = two_papers()
    write_pdf(arxiv.paper_dir("1111.0001") / "paper.pdf", PAGES)  # 2222.0002 has no PDF: left out
    papers = paperqa2.stage(c, tmp_path / "pqa")
    assert (papers / "1111.0001.pdf").read_bytes() == (arxiv.paper_dir("1111.0001") / "paper.pdf").read_bytes()
    with (papers / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # paper-qa rebuilds docname and citation from these fields: the key becomes the docname, and the arXiv id in
    # "journal" lands in the citation, so a context can be traced back to its paper either way
    assert rows == [{"file_location": "1111.0001.pdf", "title": "Neural Widgets", "key": "1111.0001",
                     "authors": '["A. Author"]', "year": "2020", "journal": "arXiv:1111.0001"}]


def test_llm_config_sends_no_sampling_parameters():
    cfg = paperqa2._llm_config("anthropic/claude-opus-5-5")
    assert cfg["model_list"][0]["litellm_params"] == {"model": "anthropic/claude-opus-5-5"}


def test_key_from_the_env_file_is_exported_for_litellm(monkeypatch):
    # LiteLLM reads the key from the environment; a key in .env is only in the settings
    monkeypatch.setattr(settings, "anthropic_api_key", SecretStr("test-key-not-real"))
    env: dict[str, str] = {}
    paperqa2.export_key(env)
    assert env == {"ANTHROPIC_API_KEY": "test-key-not-real"}
    env = {"ANTHROPIC_API_KEY": "from-the-shell"}
    paperqa2.export_key(env)
    assert env == {"ANTHROPIC_API_KEY": "from-the-shell"}  # a key already in the environment wins
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    env = {}
    paperqa2.export_key(env)
    assert env == {}


def test_missing_package_and_failures_are_clear(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_paperqa(name, *args, **kwargs):
        if name == "paperqa":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_paperqa)
    with pytest.raises(RuntimeError) as missing:
        paperqa2.PaperQA2(two_papers())
    # paper-qa alone is not enough: its newest release calls a method that later releases of fhlmi removed
    assert "uv run --with paper-qa==" in str(missing.value) and "--with fhlmi==" in str(missing.value)

    pqa = object.__new__(paperqa2.PaperQA2)

    async def boom(question, settings, docs):
        raise ValueError("secret payload")

    pqa._query, pqa.settings, pqa.corpus, pqa._docs = boom, None, None, lambda: SimpleNamespace(texts=[])
    with pytest.raises(LLMError) as info:
        pqa.ask("q")
    assert "ValueError" in str(info.value) and "secret" not in str(info.value)


def test_a_failed_agent_run_is_an_error_and_not_an_answer():
    # PaperQA2 catches a crash in its agent and returns "I cannot answer": that must not be scored as declining
    pqa = object.__new__(paperqa2.PaperQA2)
    failed = session("I cannot answer this question due to having no papers.", [], ok=False)

    async def crashed(question, settings, docs):
        return SimpleNamespace(session=failed, status="fail")

    pqa._query, pqa.settings, pqa.corpus = crashed, None, two_papers()
    pqa._docs = lambda: SimpleNamespace(texts=[])
    with pytest.raises(LLMError, match="agent run failed"):
        pqa.ask("q")

    async def unsure(question, settings, docs):  # the agent ran and found nothing to answer with: that is an answer
        return SimpleNamespace(session=failed, status="unsure")

    pqa._query = unsure
    assert pqa.ask("q").citations == []

    async def crashed_then_unsure(question, settings, docs):
        # what paper-qa does: it logs the exception, answers anyway, and reports "unsure" when that answer is empty
        try:
            raise KeyError("secret payload")
        except KeyError:
            logging.getLogger("paperqa.agents.main").exception("Trajectory failed.")
        return SimpleNamespace(session=failed, status="unsure")

    pqa._query = crashed_then_unsure
    with pytest.raises(LLMError) as info:
        pqa.ask("q")
    assert "KeyError" in str(info.value) and "secret" not in str(info.value)
    assert logging.getLogger("paperqa.agents.main").handlers == []  # the watcher is taken off again


def test_the_agent_llm_is_not_asked_to_force_a_tool_call():
    # PaperQA2's agent sends tool_choice="required" on every turn, which current Claude models reject
    cfg = paperqa2._agent_llm_config("anthropic/claude-opus-5-5")
    assert cfg["model_list"][0]["litellm_params"] == {"model": "anthropic/claude-opus-5-5",
                                                      "additional_drop_params": ["tool_choice"]}


def test_settings_ask_for_text_only_and_name_no_model_but_the_configured_one(monkeypatch, tmp_path):
    # PaperQA2's defaults parse images and describe them with an OpenAI model, which this run has no key for
    import sys
    from types import ModuleType

    seen: dict = {}
    fake = ModuleType("paperqa")
    fake.Settings = lambda **kwargs: seen.update(kwargs) or kwargs
    fake.agent_query = fake.Docs = None
    fake.settings = SimpleNamespace(embedding_model_factory=lambda embedding, **kwargs: object())
    monkeypatch.setitem(sys.modules, "paperqa", fake)
    monkeypatch.setattr(settings, "llm_model", "claude-test-model")

    paperqa2.PaperQA2(two_papers(), root=tmp_path / "pqa")

    assert seen["parsing"] == {"use_doc_details": False, "multimodal": False}
    named = [seen["llm"], seen["summary_llm"], seen["agent"]["agent_llm"]]
    assert named == ["anthropic/claude-test-model"] * 3
    assert seen["agent"]["agent_llm_config"] == paperqa2._agent_llm_config("anthropic/claude-test-model")
    assert seen["llm_config"] == seen["summary_llm_config"] == paperqa2._llm_config("anthropic/claude-test-model")
    # one PDF is indexed at a time, in small batches, to fit in memory
    assert seen["agent"]["index"]["concurrency"] == 1
    assert seen["embedding_config"] == {"batch_size": 8}


def test_the_embedder_is_built_once_and_shared():
    # PaperQA2's settings build a new embedder, a new copy of the model in memory, for every PDF and every query
    built = []

    def factory(embedding, **kwargs):
        built.append((embedding, kwargs))
        return object()

    module = SimpleNamespace(embedding_model_factory=factory)
    paperqa2.share_embedder(module)
    first = module.embedding_model_factory("st-e5", batch_size=8)
    assert module.embedding_model_factory("st-e5", batch_size=8) is first
    assert module.embedding_model_factory("st-other", batch_size=8) is not first
    assert module.embedding_model_factory("st-e5", batch_size=4) is not first  # other options, another embedder
    assert built == [("st-e5", {"batch_size": 8}), ("st-other", {"batch_size": 8}), ("st-e5", {"batch_size": 4})]

    paperqa2.share_embedder(module)  # a second adapter does not wrap the factory again, or forget what was built
    assert module.embedding_model_factory("st-e5", batch_size=8) is first
    assert len(built) == 3


def test_the_adapter_shares_the_embedder_of_the_installed_package(monkeypatch, tmp_path):
    import sys
    from types import ModuleType

    fake = ModuleType("paperqa")
    fake.Settings = lambda **kwargs: kwargs
    fake.agent_query = fake.Docs = None
    fake.settings = SimpleNamespace(embedding_model_factory=lambda embedding, **kwargs: object())
    monkeypatch.setitem(sys.modules, "paperqa", fake)

    paperqa2.PaperQA2(two_papers(), root=tmp_path / "pqa")

    make = fake.settings.embedding_model_factory
    assert make("st-e5") is make("st-e5")
