"""Settings read from the environment or the repo-root .env file; a relative DATA_DIR is resolved against the repo root."""
from pathlib import Path
from typing import Annotated, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # arxiv-paper-rag/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    # auto: multilingual-e5 embeddings when the "embed" extra is installed, else BM25 only. off: always BM25 only.
    embed: Literal["auto", "off"] = "auto"
    # auto: rerank the first RERANK_DEPTH candidates with a cross-encoder (needs the "embed" extra). Off by default:
    # it helps one-search answers but adds about 6 s a search on CPU, and agentic search gains nothing from it
    # (eval/README.md, "Reranking and the answers").
    rerank: Literal["auto", "off"] = "off"
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # multilingual, like the embedder
    rerank_depth: int = 30
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"
    # claim-support check: a second call that grades each cited sentence against its passage
    verify: bool = True
    verify_model: str = ""  # empty: the same model as the answers
    verify_effort: str = "low"
    # agentic retrieval: the model runs follow-up searches before answering. On by default: 29 and 31 of the 32 eval
    # answers fully correct against 23 for one search, for about 3 cents and 3.5 s more a question (eval/README.md).
    agentic: bool = True
    agent_rounds: int = 3  # model turns that may call the search tool
    # declared so a key in .env reaches the SDK: pydantic-settings drops .env entries it has no field for
    anthropic_api_key: SecretStr | None = None
    # arXiv asks for at most one request every 3 seconds.
    arxiv_delay_s: float = 3.0

    # Host headers the web app answers to (DNS-rebinding defence); ALLOWED_HOSTS is comma-separated.
    allowed_hosts: Annotated[list[str], NoDecode] = ["localhost", "127.0.0.1", "[::1]"]
    # when set, POST /api/ask needs this value in the X-API-Token header
    api_token: SecretStr | None = None
    # spend limits for POST /api/ask (0 = no limit): questions per client address per hour, and per day in total
    ask_limit_per_hour: int = 0
    ask_limit_per_day: int = 0
    # load limit for GET /api/papers/{id}/pdf (0 = no limit): PDF requests per client address per hour
    pdf_limit_per_hour: int = 120
    # mark prompts that repeat for Anthropic's cache: the search loop's rounds, and the web app's answers, which a
    # follow-up question sends again (a stored prompt costs 1.25 times its input once and 0.05 times when read back)
    prompt_cache: bool = True
    rewrite_model: str | None = None  # rewrites a follow-up question to stand alone; default: LLM_MODEL, effort low
    # whether the web app may add papers from arXiv and remove them again (the command line always may)
    add_papers: bool = True
    max_papers: int = 100  # the web app adds no paper beyond this many
    # the daily digest of new arXiv papers: categories such as cs.RO,cs.LG (empty: the categories of the papers in
    # the library), and optionally words or phrases a paper's title or abstract must hold one of (comma-separated)
    digest_categories: Annotated[list[str], NoDecode] = []
    digest_keywords: Annotated[list[str], NoDecode] = []

    @field_validator("allowed_hosts", "digest_categories", "digest_keywords", mode="before")
    @classmethod
    def _split_commas(cls, v):
        return [h.strip() for h in v.split(",") if h.strip()] if isinstance(v, str) else v

    @field_validator("api_token", mode="before")
    @classmethod
    def _empty_token_is_none(cls, v):
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("data_dir")
    @classmethod
    def _anchor_to_root(cls, v: Path) -> Path:
        # the server may be started from another directory, so a relative path must not depend on the working directory
        return v if v.is_absolute() else ROOT / v


settings = Settings()
