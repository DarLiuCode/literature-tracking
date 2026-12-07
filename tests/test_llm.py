from types import SimpleNamespace

from litpipe.config import Area, LLMSettings
from litpipe.llm import AnthropicNoter
from litpipe.models import Candidate

AREA = Area(name="INDI control", collection="x", keywords=["INDI"])
CAND = Candidate(title="INDI for VTOL", authors=[], abstract="We do INDI.", year=2026, venue="RA-L", doi=None,
                 arxiv_id=None, openalex_id=None, url=None, source="openalex")


class FakeMessages:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.kwargs = resp, exc, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        return self.resp


def client(messages):
    return SimpleNamespace(beta=SimpleNamespace(messages=messages))


def test_note_ok():
    msgs = FakeMessages(SimpleNamespace(stop_reason="end_turn", content=[
        SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=" Uses INDI\n on VTOLs. ")]))
    note = AnthropicNoter(LLMSettings(enabled=True), client=client(msgs)).note(AREA, CAND)
    assert note == "Uses INDI on VTOLs."
    assert msgs.kwargs["model"] == "claude-sonnet-5-5" and "INDI for VTOL" in msgs.kwargs["messages"][0]["content"]


def test_note_refusal_and_error_return_none():
    refused = FakeMessages(SimpleNamespace(stop_reason="refusal", content=[]))
    assert AnthropicNoter(LLMSettings(), client=client(refused)).note(AREA, CAND) is None
    broken = FakeMessages(exc=RuntimeError("network down"))
    assert AnthropicNoter(LLMSettings(), client=client(broken)).note(AREA, CAND) is None
