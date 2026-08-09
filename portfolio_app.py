"""Model-backed portfolio workspace page."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from portfolio_agent import PortfolioAgent  # noqa: E402
from portfolio_agent.models import AnalysisResult, ResultSection  # noqa: E402
from portfolio_agent.policy import POLICY  # noqa: E402
from portfolio_agent.providers import create_planner  # noqa: E402
from portfolio_agent.visuals import build_figure  # noqa: E402


load_dotenv(PROJECT_ROOT / ".env")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700&display=swap');

:root { --ink:#162b3a; --muted:#647786; --teal:#0f766e; --navy:#12324a; --panel:#ffffff; --line:#dbe4e9; }
.stApp { background:
  radial-gradient(circle at 82% -10%, rgba(15,118,110,.09), transparent 31rem),
  linear-gradient(180deg, #f8fafb 0%, #f2f6f8 100%); }
html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
h1, h2, h3 { font-family: 'Manrope', 'Segoe UI', sans-serif !important; letter-spacing:-.025em; }
[data-testid="stSidebar"] { background:#f8fafb; border-right:1px solid var(--line); }
.hero { padding:1.15rem 0 .65rem; }
.eyebrow { color:var(--teal); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero h1 { font-size:2.45rem; line-height:1.05; margin:.35rem 0 .45rem; color:var(--navy); }
.hero p { max-width:760px; color:var(--muted); font-size:1.02rem; }
.status-row { display:flex; gap:.55rem; flex-wrap:wrap; margin:.35rem 0 1.1rem; }
.status-pill { padding:.34rem .62rem; border-radius:999px; background:#e9f7f5; border:1px solid #b8ddd8; color:#0b625c; font-size:.78rem; font-weight:600; }
.status-pill.neutral { background:#ffffff; border-color:var(--line); color:#5d7180; }
.route { color:#6a7d89; font-size:.76rem; text-transform:uppercase; letter-spacing:.08em; margin-top:.15rem; }
.section-note { color:#6a7d89; font-size:.82rem; margin-top:-.35rem; margin-bottom:.5rem; }
[data-testid="stMetric"] { background:#ffffff; border:1px solid var(--line); border-radius:12px; padding:.8rem .9rem; min-height:94px; box-shadow:0 4px 14px rgba(18,50,74,.045); }
[data-testid="stMetricLabel"] { color:#647786; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div { color:var(--navy); font-family:'Manrope',sans-serif; font-size:1.16rem !important; white-space:nowrap; }
[data-testid="stChatMessage"] { background:#ffffff; border:1px solid var(--line); border-radius:14px; margin:.65rem 0; padding:.2rem .4rem .55rem; box-shadow:0 4px 16px rgba(18,50,74,.035); overflow:hidden; }
[data-testid="stChatMessageContent"] { min-width:0; padding:.15rem .7rem .35rem .2rem; }
[data-testid="stChatMessageContent"] [data-testid="stHorizontalBlock"] { gap:.75rem; padding-right:.12rem; }
[data-testid="stChatMessageContent"] [data-testid="stDataFrame"],
[data-testid="stChatMessageContent"] [data-testid="stPlotlyChart"] { max-width:100%; box-sizing:border-box; }
[data-testid="stAlert"] { border-radius:12px; border-color:#b8ddd8; background:#effaf8; color:#17384a; }
.empty-card { border:1px dashed #c7d4db; border-radius:16px; padding:1.3rem; color:#647786; background:#ffffff; }
.footer { color:#71828d; font-size:.76rem; padding:2rem 0 1rem; }
.stButton > button { border-radius:10px; border:1px solid #cbd9df; background:#ffffff; color:#17384a; min-height:46px; box-shadow:0 2px 7px rgba(18,50,74,.035); }
.stButton > button:hover { border-color:var(--teal); color:#0b625c; background:#f1fbf9; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
code { font-size:.82rem !important; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_agent(provider: str) -> PortfolioAgent:
    return PortfolioAgent(
        project_root=PROJECT_ROOT,
        planner=create_planner(provider),
    )


def render_metrics(result: AnalysisResult) -> None:
    for start in range(0, len(result.metrics), 4):
        batch = result.metrics[start : start + 4]
        columns = st.columns(len(batch))
        for column, metric in zip(columns, batch):
            column.metric(metric.label, metric.value, help=metric.help)


def dataframe_config(data: pd.DataFrame) -> dict[str, object]:
    config: dict[str, object] = {}
    for column in data.columns:
        name = str(column).lower()
        if "pct" in name or "rate" in name:
            config[str(column)] = st.column_config.NumberColumn(format="%.1f%%")
        elif "exposure" in name or name in {"principal", "amount_due", "amount_paid"}:
            config[str(column)] = st.column_config.NumberColumn(format="KES %,.0f")
    return config


def render_section(section: ResultSection, key: str) -> None:
    st.subheader(section.title)
    if section.note:
        st.markdown(f'<div class="section-note">{section.note}</div>', unsafe_allow_html=True)
    if section.display == "table" or section.data.empty:
        st.dataframe(
            section.data,
            width="stretch",
            hide_index=True,
            column_config=dataframe_config(section.data),
        )
    else:
        st.plotly_chart(build_figure(section), width="stretch", key=f"chart-{key}")

    csv = section.data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        csv,
        file_name=f"{section.title.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key=f"download-{key}",
    )


def render_result(result: AnalysisResult, message_index: int, *, allow_retry: bool = False) -> None:
    st.markdown(f"### {result.title}")
    st.markdown(f'<div class="route">{result.route} · data through {result.data_cutoff}</div>', unsafe_allow_html=True)

    if result.error:
        st.error(result.takeaway, icon=":material/error:")
        if allow_retry and result.metadata.get("retryable"):
            provider = result.metadata.get("provider", "AI provider")
            if st.button(f"Retry with {provider}", key=f"retry-{message_index}", type="primary"):
                st.session_state.retry_question = result.question
                st.rerun()
        technical_error = result.metadata.get("pipeline_error")
        if technical_error:
            with st.expander("Technical error details", expanded=True):
                st.code(str(technical_error), language="text")
                st.caption(
                    "This diagnostic is generated by the failed pipeline stage. API-key-like values are redacted."
                )
        return

    st.info(result.takeaway, icon=":material/insights:")

    render_metrics(result)
    for section_index, section in enumerate(result.sections):
        render_section(section, f"{message_index}-{section_index}")

    with st.expander("Methodology, assumptions & executed SQL", expanded=False):
        st.markdown(f"**Interpretation:** {result.interpretation}")
        if result.metadata.get("request_id"):
            st.markdown("**Execution audit**")
            st.caption(
                " · ".join([
                    f"Request {result.metadata['request_id']}",
                    f"Policy {result.metadata.get('policy_version', 'unknown')}",
                    f"Model {result.metadata.get('model', 'unknown')}",
                    f"Rows {result.metadata.get('row_count', 0)}",
                    f"SQL {result.metadata.get('query_latency_ms', 0):.2f} ms",
                    f"Retries {result.metadata.get('retry_count', result.metadata.get('sql_attempts', 0))}",
                ])
            )
        semantic_plan = result.metadata.get("semantic_plan")
        if semantic_plan:
            st.markdown("**Semantic decision**")
            route = semantic_plan.get("route", result.metadata.get("selected_route", "unknown"))
            analysis = semantic_plan.get("analysis", result.metadata.get("selected_analysis", "unknown"))
            st.caption(f"Route: {route} · Analysis: {analysis}")
            defaults = semantic_plan.get("defaults_applied", [])
            if defaults:
                st.caption("Defaults applied: " + " | ".join(defaults))
            st.json(semantic_plan, expanded=False)
        claims = result.metadata.get("answerability_claims", [])
        if claims:
            st.markdown("**Evidence provenance**")
            primary_key = result.metadata.get("primary_claim_key")
            supporting_keys = set(result.metadata.get("supporting_claim_keys", []))
            ordered_claims = sorted(
                claims,
                key=lambda claim: 0 if claim["key"] == primary_key else 1,
            )
            for claim in ordered_claims:
                role = (
                    "PRIMARY"
                    if claim["key"] == primary_key
                    else "SUPPORTING"
                    if claim["key"] in supporting_keys
                    else "AVAILABLE"
                )
                st.markdown(
                    f"- `{role}` `{claim['level']}` `{claim['key']}` — {claim['claim']}"
                )
        grounded_plan = result.metadata.get("grounded_answer_plan")
        if grounded_plan:
            st.markdown("**Grounded response contract**")
            st.json(grounded_plan, expanded=False)
        response_mode = result.metadata.get("explanation_mode")
        if response_mode:
            st.markdown("**Response provenance**")
            st.caption(
                f"Mode: {response_mode} · Cached: {bool(result.metadata.get('composition_cache_hit'))}"
            )
            composition_warning = result.metadata.get("explanation_warning")
            if composition_warning:
                with st.expander("Response grounding details", expanded=False):
                    st.code(str(composition_warning), language="text")
                    st.caption(
                        "The analytical evidence remains validated. This sanitized diagnostic "
                        "explains why model wording was repaired or rendered directly from validated evidence."
                    )
        request_budget = result.metadata.get("request_budget")
        if request_budget:
            st.caption(
                "Request budget: "
                f"{request_budget['model_calls']}/{request_budget['max_model_calls']} model calls · "
                f"{request_budget['tool_calls']}/{request_budget['max_tool_calls']} tool calls"
            )
        investigation = result.metadata.get("investigation_state")
        if investigation:
            st.markdown("**Investigation state**")
            st.json(investigation, expanded=False)
        pipeline_trace = result.metadata.get("pipeline_trace", [])
        if pipeline_trace:
            st.markdown("**Agent pipeline**")
            for index, item in enumerate(pipeline_trace, start=1):
                st.markdown(f"{index}. **{item['stage']}** — {item['detail']}")
        st.markdown("**Assumptions**")
        for assumption in result.assumptions:
            st.markdown(f"- {assumption}")
        for index, sql in enumerate(result.sql, start=1):
            st.markdown(f"**SQL {index}**")
            st.code(sql.strip(), language="sql")


SUGGESTIONS = [
    "Is PAR going up?",
    "What is driving PAR up?",
    "Does PAR include the lateness from rescheduled loans?",
    "How much of PAR is driven by rescheduled loans?",
    "Do rescheduled loans perform differently?",
]

provider_options = ["gemini", "openai"]
configured_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
default_provider_index = (
    provider_options.index(configured_provider)
    if configured_provider in provider_options
    else 0
)
st.sidebar.markdown("### ◈ Portfolio Intelligence")
st.sidebar.caption("SQL-backed risk investigation")
selected_provider = st.sidebar.selectbox(
    "AI provider",
    provider_options,
    index=default_provider_index,
    format_func=lambda value: "Gemini" if value == "gemini" else "OpenAI",
)
agent = get_agent(selected_provider)
dataset = agent.dataset

with st.sidebar:
    st.divider()
    st.markdown("**Data health**")
    st.metric("Loans", f"{int(dataset['loan_count']):,}")
    st.metric("Monthly snapshots", f"{int(dataset['snapshot_count']):,}")
    st.caption(f"Latest snapshot · {dataset['data_cutoff']}")
    st.caption(f"Loans without history · {int(dataset['loans_without_history'])}")
    passed_checks = int((agent.integrity["status"] == "pass").sum())
    st.caption(f"Integrity checks · {passed_checks}/{len(agent.integrity)} passed")
    st.divider()
    st.markdown("**Metric glossary**")
    for term, definition in POLICY.glossary.items():
        st.caption(f"**{term}** — {definition}")
    st.caption(f"Policy · `{POLICY.version}`")
    st.divider()
    st.markdown("**Agent status**")
    st.caption(agent.status_label)
    if not agent.planner.available:
        st.warning(
            f"AI investigations require a configured {agent.provider_name} API key. "
            "No alternate analytical route will run automatically."
        )
    else:
        st.success(
            f"{agent.provider_name} semantic planning and grounded response composition are enabled."
        )
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    """
<div class="hero">
  <div class="eyebrow">Risk officer workspace</div>
  <h1>Ask the portfolio. See the evidence.</h1>
  <p>Investigate delinquency, rescheduling and repayment behavior in plain language. Every answer is retrieved from SQLite and keeps its SQL visible.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
<div class="status-row">
  <span class="status-pill">● SQL read-only</span>
  <span class="status-pill neutral">Data through {dataset['data_cutoff']}</span>
  <span class="status-pill neutral">{agent.status_label}</span>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("#### Suggested investigations")
suggestion_columns = st.columns(3)
selected_question: str | None = None
for index, suggestion in enumerate(SUGGESTIONS):
    if suggestion_columns[index % 3].button(suggestion, key=f"suggestion-{index}", width="stretch"):
        selected_question = suggestion

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
<div class="empty-card">
Start with a suggested investigation or ask a new question below. Trend questions become charts; point-in-time and audit questions become tables or contribution views.
</div>
""",
        unsafe_allow_html=True,
    )

for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(message["question"])
    with st.chat_message("assistant", avatar=":material/analytics:"):
        render_result(message["result"], message_index, allow_retry=True)

typed_question = st.chat_input("Ask about PAR, originators, products, repayment or rescheduling…")
retry_question = st.session_state.pop("retry_question", None)
question = typed_question or selected_question or retry_question
if question:
    display_question = question if len(question) <= 120 else f"{question[:117]}…"
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/analytics:"):
        with st.status(f'Analyzing: "{display_question}"', expanded=True) as pipeline_status:
            def update_stage(name: str, detail: str) -> None:
                pipeline_status.update(label=f'{name} · "{display_question}"')
                st.caption(detail)

            answer = agent.answer(question, on_stage=update_stage)
            if answer.error:
                pipeline_status.update(
                    label=f'Analysis stopped safely · "{display_question}"',
                    state="error",
                    expanded=False,
                )
            else:
                pipeline_status.update(
                    label=f'Analysis complete · "{display_question}"',
                    state="complete",
                    expanded=False,
                )
    st.session_state.messages.append({"question": question, "result": answer})
    st.rerun()

st.markdown(
    '<div class="footer">Portfolio analytics · KES · Read-only execution · Governed metric definitions</div>',
    unsafe_allow_html=True,
)
