from __future__ import annotations

from types import SimpleNamespace

from portfolio_agent.models import PresentationSpec
from portfolio_agent.openai_planner import OpenAIPlanner
from portfolio_agent.providers import create_planner


class FakeResponses:
    def __init__(self):
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_parsed=PresentationSpec(
                display="table",
                rationale="Structured OpenAI response.",
            ),
            output_text="",
        )


def test_openai_uses_responses_api_structured_parse(monkeypatch) -> None:
    monkeypatch.setattr("portfolio_agent.openai_planner.OpenAI", object())
    planner = OpenAIPlanner(
        api_key="test-openai-key",
        model="gpt-5.4-mini",
        reasoning_effort="low",
    )
    responses = FakeResponses()
    planner._client = SimpleNamespace(responses=responses)

    result = planner._structured("Choose a presentation.", PresentationSpec)

    assert result.display == "table"
    call = responses.calls[0]
    assert call["model"] == "gpt-5.4-mini"
    assert call["text_format"] is PresentationSpec
    assert call["reasoning"] == {"effort": "low"}
    assert call["input"][0]["role"] == "developer"


def test_provider_factory_selects_openai(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini")

    planner = create_planner()

    assert isinstance(planner, OpenAIPlanner)
    assert planner.provider_name == "OpenAI"
    assert planner.model == "gpt-5.4-mini"


def test_openai_status_without_key_is_explicit() -> None:
    planner = OpenAIPlanner(api_key="", model="gpt-5.4-mini")
    assert not planner.available
    assert planner.status_label == "OpenAI not configured"
