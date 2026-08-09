from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from portfolio_agent.database import PortfolioDatabase, locate_database  # noqa: E402
from portfolio_agent.integrity import run_integrity_checks  # noqa: E402
from portfolio_agent.models import AnalysisResult, ResultSection  # noqa: E402
from portfolio_agent.policy import POLICY  # noqa: E402
from portfolio_agent.queries import TOOL_REGISTRY  # noqa: E402
from portfolio_agent.visuals import build_figure  # noqa: E402


load_dotenv(PROJECT_ROOT / ".env")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700&display=swap');
:root { --ink:#162b3a; --muted:#647786; --teal:#0f766e; --navy:#12324a; --line:#dbe4e9; }
.stApp { background: radial-gradient(circle at 82% -10%, rgba(15,118,110,.09), transparent 31rem), linear-gradient(180deg, #f8fafb 0%, #f2f6f8 100%); }
html, body, [class*="css"] { font-family:'DM Sans','Segoe UI',sans-serif; }
h1, h2, h3 { font-family:'Manrope','Segoe UI',sans-serif !important; letter-spacing:-.025em; }
[data-testid="stSidebar"] { background:#f8fafb; border-right:1px solid var(--line); }
.hero { padding:1.15rem 0 .65rem; }
.eyebrow { color:var(--teal); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero h1 { font-size:2.45rem; line-height:1.05; margin:.35rem 0 .45rem; color:var(--navy); }
.hero p { max-width:760px; color:var(--muted); font-size:1.02rem; }
.status-row { display:flex; gap:.55rem; flex-wrap:wrap; margin:.35rem 0 1.1rem; }
.status-pill { padding:.34rem .62rem; border-radius:999px; background:#e9f7f5; border:1px solid #b8ddd8; color:#0b625c; font-size:.78rem; font-weight:600; }
.status-pill.neutral { background:#fff; border-color:var(--line); color:#5d7180; }
.route { color:#6a7d89; font-size:.76rem; text-transform:uppercase; letter-spacing:.08em; margin-top:.15rem; }
.section-note { color:#6a7d89; font-size:.82rem; margin-top:-.35rem; margin-bottom:.5rem; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:12px; padding:.8rem .9rem; min-height:94px; box-shadow:0 4px 14px rgba(18,50,74,.045); }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div { color:var(--navy); font-family:'Manrope',sans-serif; font-size:1.16rem !important; white-space:nowrap; }
[data-testid="stAlert"] { border-radius:12px; border-color:#b8ddd8; background:#effaf8; color:#17384a; }
.empty-card { border:1px dashed #c7d4db; border-radius:16px; padding:1.3rem; color:#647786; background:#fff; }
.footer { color:#71828d; font-size:.76rem; padding:2rem 0 1rem; }
.stButton > button { border-radius:10px; border:1px solid #cbd9df; background:#fff; color:#17384a; min-height:46px; }
.stButton > button:hover { border-color:var(--teal); color:#0b625c; background:#f1fbf9; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
</style>
""",
    unsafe_allow_html=True,
)


REPORTS = [
    ("Is PAR going up?", "par_trend"),
    ("What is driving PAR up?", "par_drivers"),
    ("Does PAR include the lateness from rescheduled loans?", "schedule_validation"),
    ("How much of PAR is driven by rescheduled loans?", "rescheduled_par_share"),
    ("Do rescheduled loans perform differently?", "lifetime_performance"),
]


@st.cache_resource
def get_database() -> PortfolioDatabase:
    return PortfolioDatabase(locate_database(PROJECT_ROOT))


@st.cache_data
def get_integrity() -> pd.DataFrame:
    return run_integrity_checks(get_database())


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
        st.plotly_chart(build_figure(section), width="stretch", key=f"verified-chart-{key}")

    st.download_button(
        "Download CSV",
        section.data.to_csv(index=False).encode("utf-8"),
        file_name=f"{section.title.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key=f"verified-download-{key}",
    )


def render_result(result: AnalysisResult) -> None:
    st.markdown(f"### {result.title}")
    st.markdown(
        f'<div class="route">{result.route} · data through {result.data_cutoff}</div>',
        unsafe_allow_html=True,
    )
    st.info(result.takeaway, icon=":material/verified:")

    for start in range(0, len(result.metrics), 4):
        batch = result.metrics[start : start + 4]
        columns = st.columns(len(batch))
        for column, metric in zip(columns, batch):
            column.metric(metric.label, metric.value, help=metric.help)

    for section_index, section in enumerate(result.sections):
        render_section(section, str(section_index))

    with st.expander("Methodology, assumptions & executed SQL", expanded=False):
        st.markdown(f"**Interpretation:** {result.interpretation}")
        st.markdown("**Assumptions**")
        for assumption in result.assumptions:
            st.markdown(f"- {assumption}")
        for index, sql in enumerate(result.sql, start=1):
            st.markdown(f"**SQL {index}**")
            st.code(sql.strip(), language="sql")


database = get_database()
dataset = database.metadata()
integrity = get_integrity()

st.sidebar.markdown("### ◈ Portfolio Intelligence")
st.sidebar.caption("Audited verification workspace")
with st.sidebar:
    st.divider()
    st.markdown("**Data health**")
    st.metric("Loans", f"{int(dataset['loan_count']):,}")
    st.metric("Monthly snapshots", f"{int(dataset['snapshot_count']):,}")
    st.caption(f"Latest snapshot · {dataset['data_cutoff']}")
    st.caption(f"Loans without history · {int(dataset['loans_without_history'])}")
    passed_checks = int((integrity["status"] == "pass").sum())
    st.caption(f"Integrity checks · {passed_checks}/{len(integrity)} passed")
    st.divider()
    st.markdown("**Metric glossary**")
    for term, definition in POLICY.glossary.items():
        st.caption(f"**{term}** — {definition}")
    st.caption(f"Policy · `{POLICY.version}`")
    st.divider()
    st.info("Audited SQL reports. No model provider or API key is used on this page.")

st.markdown(
    """
<div class="hero">
  <div class="eyebrow">Independent verification</div>
  <h1>Verified portfolio reports</h1>
  <p>Run the five audited portfolio analyses directly against the read-only database. Results retain the same metrics, charts, tables, assumptions and SQL trail.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
<div class="status-row">
  <span class="status-pill">● Audited SQL</span>
  <span class="status-pill neutral">No model/API usage</span>
  <span class="status-pill neutral">Data through {dataset['data_cutoff']}</span>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("#### Select a verified report")
report_columns = st.columns(2)
selected_report: tuple[str, str] | None = None
for index, report in enumerate(REPORTS):
    label, tool_name = report
    if report_columns[index % 2].button(label, key=f"verified-report-{index}", width="stretch"):
        selected_report = report

if selected_report:
    question, tool_name = selected_report
    result = TOOL_REGISTRY[tool_name](database, question)
    result.route = "Verified report · audited SQL · no model provider"
    result.metadata["verified_report"] = True
    result.metadata["policy_version"] = POLICY.version
    st.session_state.verified_report_result = result

report_result = st.session_state.get("verified_report_result")
if report_result:
    render_result(report_result)
else:
    st.markdown(
        '<div class="empty-card">Choose a report above to run its audited analysis.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer">Independent verification · Read-only SQLite · Audited analytical contracts</div>',
    unsafe_allow_html=True,
)
