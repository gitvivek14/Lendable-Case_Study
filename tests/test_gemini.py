from __future__ import annotations

from types import SimpleNamespace

from portfolio_agent.gemini import METRIC_CONTRACT, GeminiPlanner, _gemini_json_schema
from portfolio_agent.models import AnalysisPlan, KPIValue, PresentationSpec, QueryProposal
from portfolio_agent.response.models import VerbalizedResponse


class _FakeModels:
    def __init__(self):
        self.prompts: list[str] = []
        self.configs: list[object] = []

    def generate_content(self, *, model, contents, config):
        self.prompts.append(contents)
        self.configs.append(config)
        if len(self.prompts) == 1:
            return SimpleNamespace(parsed=None, text='{"display":"pie"}')
        return SimpleNamespace(
            parsed=None,
            text='{"display":"table","rationale":"Use the evidence table."}',
        )


class _TransientModels:
    def __init__(self):
        self.calls = 0

    def generate_content(self, *, model, contents, config):
        self.calls += 1
        if self.calls == 1:
            error = RuntimeError("temporary high demand")
            error.code = 503
            raise error
        return SimpleNamespace(
            parsed=None,
            text='{"display":"table","rationale":"Use the evidence table."}',
        )


def test_structured_output_gets_one_bounded_schema_repair() -> None:
    planner = GeminiPlanner(api_key="test-key", model="test-model")
    models = _FakeModels()
    planner._client = SimpleNamespace(models=models)

    result = planner._structured("Choose a presentation.", PresentationSpec)

    assert result.display == "table"
    assert len(models.prompts) == 2
    assert "failed the required structured-output contract" in models.prompts[1]
    assert models.configs[0].response_schema is None
    assert models.configs[0].response_json_schema is not None


def test_gemini_json_schema_preserves_strict_objects_and_removes_unsupported_annotations() -> None:
    pydantic_schema = VerbalizedResponse.model_json_schema()
    gemini_schema = _gemini_json_schema(VerbalizedResponse)

    assert pydantic_schema["additionalProperties"] is False
    assert gemini_schema["additionalProperties"] is False
    assert gemini_schema["$defs"]["SupportedStatement"]["additionalProperties"] is False
    assert "default" in pydantic_schema["properties"]["presentation_recommendation"]
    assert "default" not in gemini_schema["properties"]["presentation_recommendation"]


def test_transient_api_error_gets_one_bounded_retry(monkeypatch) -> None:
    monkeypatch.setattr("portfolio_agent.gemini.time.sleep", lambda _: None)
    planner = GeminiPlanner(api_key="test-key", model="test-model")
    models = _TransientModels()
    planner._client = SimpleNamespace(models=models)

    result = planner._structured("Choose a presentation.", PresentationSpec)

    assert result.display == "table"
    assert models.calls == 2


def test_broad_par_contract_requires_all_thresholds_and_bases() -> None:
    assert "PAR0+, PAR30+, and PAR60+" in METRIC_CONTRACT
    assert "both loan-count and exposure bases" in METRIC_CONTRACT
    assert "12 months earlier" in METRIC_CONTRACT


def test_common_structured_output_variants_are_normalized_locally() -> None:
    plan = AnalysisPlan.model_validate(
        {
            "interpretation": "Show the trend.",
            "metrics": "PAR30",
            "dimensions": "record_date",
            "filters": None,
            "time_window": "all history",
            "grain": "monthly",
            "expected_shape": "trend",
        }
    )
    proposal = QueryProposal.model_validate({"plan": plan, "sql": "SELECT * FROM history"})
    presentation = PresentationSpec.model_validate(
        {"display": "stacked", "x_column": "group", "y_columns": "share_pct"}
    )
    kpi = KPIValue.model_validate({"label": "Late loans", "value": 39})

    assert plan.expected_shape == "time_series"
    assert plan.metrics == ["PAR30"]
    assert proposal.sql is not None and proposal.sql.sql == "SELECT * FROM history"
    assert presentation.display == "chart"
    assert presentation.chart_type == "stacked_bar"
    assert presentation.y_columns == ["share_pct"]
    assert kpi.value == "39"
