"""Configuration models (config.yaml) and environment settings (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ConfigError(Exception):
    """Raised for missing or invalid configuration."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ZoteroSettings(_Strict):
    inbox_collection: str = "Inbox"


class EmbeddingSettings(_Strict):
    model: str = "BAAI/bge-small-en-v1.5"
    recency_half_life_days: float = Field(365, gt=0)
    batch_size: int = Field(32, gt=0)


class RankingSettings(_Strict):
    top_k: int = Field(5, ge=1)
    keyword_boost: float = Field(0.05, ge=0)
    keyword_boost_cap: float = Field(0.15, ge=0)
    threshold: float = Field(0.55, ge=-1, le=2)
    max_per_area_per_run: int = Field(25, ge=1)


class LLMSettings(_Strict):
    enabled: bool = False
    model: str = "claude-sonnet-5-5"
    max_tokens: int = Field(1024, gt=0)


class SourceSettings(_Strict):
    enabled: bool = True
    max_results: int = Field(500, ge=1)


class SourcesSettings(_Strict):
    arxiv: SourceSettings = SourceSettings()
    openalex: SourceSettings = SourceSettings()


class Area(_Strict):
    name: str = Field(min_length=1)
    collection: str = Field(min_length=1)
    description: str = ""
    arxiv_categories: list[str] = []
    keywords: list[str] = []
    must_have_any: list[str] = []
    seed_dois: list[str] = []
    lookback_days: int = Field(7, ge=1)
    openalex_lookback_days: int = Field(30, ge=1)

    @field_validator("name")
    @classmethod
    def _no_slash(cls, v: str) -> str:
        if "/" in v:
            raise ValueError("area name must not contain '/' (it becomes a Zotero subcollection name)")
        return v.strip()

    @model_validator(mode="after")
    def _needs_query(self) -> "Area":
        if not (self.keywords or self.arxiv_categories or self.seed_dois):
            raise ValueError(f"area {self.name!r} needs at least one of keywords, arxiv_categories, seed_dois")
        return self


class Config(_Strict):
    zotero: ZoteroSettings = ZoteroSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    ranking: RankingSettings = RankingSettings()
    llm: LLMSettings = LLMSettings()
    sources: SourcesSettings = SourcesSettings()
    state_path: str = "state.db"
    digest_dir: str = "digests"
    areas: list[Area] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_areas(self) -> "Config":
        names = [a.name for a in self.areas]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate area names: {sorted(dupes)}")
        return self

    def area(self, name: str) -> Area:
        for a in self.areas:
            if a.name.lower() == name.lower():
                return a
        raise ConfigError(f"unknown area {name!r}; known: {[a.name for a in self.areas]}")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path} (run `litpipe init`)")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid config {path}:\n{e}") from e


@dataclass(frozen=True)
class Env:
    zotero_library_id: str
    zotero_api_key: str
    zotero_library_type: Literal["user", "group"]
    openalex_mailto: str | None
    openalex_api_key: str | None
    anthropic_api_key: str | None


def load_env(env_file: str | Path | None = ".env", require_zotero: bool = True) -> Env:
    if env_file and Path(env_file).exists():
        # Real environment variables win, but empty ones do not mask .env values.
        for k, v in dotenv_values(env_file).items():
            if v is not None and not os.environ.get(k):
                os.environ[k] = v
    lib_id = os.getenv("ZOTERO_LIBRARY_ID", "").strip()
    key = os.getenv("ZOTERO_API_KEY", "").strip()
    lib_type = os.getenv("ZOTERO_LIBRARY_TYPE", "user").strip() or "user"
    if lib_type not in ("user", "group"):
        raise ConfigError(f"ZOTERO_LIBRARY_TYPE must be 'user' or 'group', got {lib_type!r}")
    if require_zotero and not (lib_id and key):
        raise ConfigError("ZOTERO_LIBRARY_ID and ZOTERO_API_KEY must be set (in .env or the environment)")
    return Env(
        zotero_library_id=lib_id,
        zotero_api_key=key,
        zotero_library_type=lib_type,  # type: ignore[arg-type]
        openalex_mailto=os.getenv("OPENALEX_MAILTO", "").strip() or None,
        openalex_api_key=os.getenv("OPENALEX_API_KEY", "").strip() or None,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip() or None,
    )
