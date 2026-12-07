"""Optional one-sentence relevance note via the Anthropic API (off by default)."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from litpipe.config import Area, LLMSettings
from litpipe.models import Candidate

log = logging.getLogger(__name__)

SYSTEM = (
    "You help a researcher triage new papers. Given a research area and a paper's title and abstract, "
    "reply with exactly one sentence (max 35 words) saying concretely why the paper is or is not relevant "
    "to the area. No preamble."
)


class Noter(Protocol):
    def note(self, area: Area, cand: Candidate) -> str | None: ...


def area_description(area: Area) -> str:
    parts = [area.description or area.name]
    if area.keywords:
        parts.append("Keywords: " + ", ".join(area.keywords))
    return "\n".join(parts)


class AnthropicNoter:
    def __init__(self, settings: LLMSettings, api_key: str | None = None, client: Any = None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.client = client
        self.settings = settings

    def note(self, area: Area, cand: Candidate) -> str | None:
        prompt = (
            f"<area>\n{area_description(area)}\n</area>\n"
            f"<paper>\nTitle: {cand.title}\nVenue: {cand.venue or 'unknown'}\n"
            f"Abstract: {cand.abstract or '(no abstract)'}\n</paper>"
        )
        try:
            resp = self.client.beta.messages.create(
                model=self.settings.model,
                max_tokens=self.settings.max_tokens,
                system=SYSTEM,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # re-run on a fallback model if the request is declined
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:  # noqa: BLE001 - a note is optional; never fail the run over it
            log.warning("LLM note failed for %r: %s: %s", cand.title[:60], type(e).__name__, e)
            return None
        if resp.stop_reason == "refusal":
            return None
        text = " ".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        return " ".join(text.split()) or None
