"""Shared fixtures: every test gets its own data folder and no real delays."""
import pytest

from app import evaluate, reranker
from app.config import settings


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "embed", "off")
    monkeypatch.setattr(settings, "rerank", "off")
    # the shipped default, whatever a local .env says
    monkeypatch.setattr(settings, "agentic", type(settings).model_fields["agentic"].default)
    # the eval forces the reranker on; never let a test load (or download) a real model
    monkeypatch.setattr(evaluate, "get_reranker", lambda force=False: None)
    monkeypatch.setattr(reranker, "_loaded", None)
    monkeypatch.setattr(reranker, "_failed", False)
    monkeypatch.setattr(settings, "arxiv_delay_s", 0.0)
    # TestClient talks to the host "testserver"
    monkeypatch.setattr(settings, "allowed_hosts", ["testserver", "localhost", "127.0.0.1", "[::1]"])
    monkeypatch.setattr(settings, "api_token", None)
    monkeypatch.setattr(settings, "anthropic_api_key", None)  # a real key in .env must never reach a test
    monkeypatch.setattr(settings, "ask_limit_per_hour", 0)
    monkeypatch.setattr(settings, "ask_limit_per_day", 0)
    monkeypatch.setattr(settings, "pdf_limit_per_hour", 0)
