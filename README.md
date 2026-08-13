# Lendable Portfolio Intelligence

Lendable Portfolio Intelligence is a governed, SQL-backed analytics agent for loan portfolio risk. Users ask questions in natural language; the system converts each request into a typed semantic plan, selects an appropriate execution route, runs approved SQL against read-only SQLite, validates the returned evidence, and produces an auditable answer with a chart or table and the executed SQL.

Link : https://9a7tbiouqpzzgxwjb5ghiz.streamlit.app/

The language model provides interpretation and explanation. Versioned policies, route-owned contracts, read-only execution, and grounding validation control the financial calculations and claims.

## Product capabilities

- Natural-language investigation of PAR, delinquency, rescheduling, originator, product, vintage, and repayment behavior.
- Provider support for Google Gemini and OpenAI through one provider-neutral orchestration contract.
- Three execution routes: governed metrics, trusted domain analyses, and guarded ad-hoc SQL.
- Versioned definitions for active loans, PAR thresholds, exposure, comparison windows, and cumulative payment fields.
- Static SQL safety checks plus SQLite `mode=ro`, `query_only`, extension blocking, timeouts, and row limits.
- Typed evidence levels: `PROVEN_FROM_DATA`, `INFERRED_FROM_DATA`, and `NOT_ANSWERABLE_FROM_AVAILABLE_DATA`.
- Semantic-claim-grounded model composition with backend-owned evidence levels, one wording repair, and a validated-evidence renderer if composition remains invalid.
- Deterministic chart selection, KPI formatting, CSV export, semantic provenance, assumptions, and executed SQL.
- Automated regression, routing, safety, grounding, provider-failure, and Streamlit startup tests.

## Architecture

```mermaid
flowchart TD
    Q["Natural-language question"] --> P["LLM semantic planner"]
    P --> SP["Typed SemanticPlan"]
    SP --> R{"Semantic router<br/>and capability validation"}
    R -->|"Governed metric"| C["Semantic compiler"]
    R -->|"Trusted analysis"| T["Bounded domain workflow"]
    R -->|"Ad-hoc"| A["LLM-generated SQL"]
    C --> S["SQL safety boundary"]
    T --> S
    A --> S
    S --> DB[("Read-only SQLite")]
    DB --> V["Result and evidence validation"]
    V --> E["Evidence claims and TrendFacts"]
    E --> GAP["GroundedAnswerPlan"]
    GAP --> M["Selected model composes answer"]
    M --> G{"Grounding validator"}
    G -->|"Valid"| UI["Answer + chart/table + SQL"]
    G -->|"Invalid"| RP["One wording repair"]
    RP --> G
    G -->|"Still invalid"| F["Validated-evidence renderer"]
    F --> UI
```

### Execution routes

| Route | Intended use | SQL ownership |
|---|---|---|
| Governed metric | Repeatable metrics such as PAR trends, threshold comparisons, and rescheduled PAR contribution | The semantic compiler composes canonical SQL from the versioned registry |
| Trusted analysis | Questions requiring multiple coordinated queries, domain limitations, or typed claim levels | A bounded, audited workflow owns the query set and evidence contract |
| Ad-hoc SQL | Legitimate portfolio questions outside registered capabilities | The model proposes one query; global safety, planned-shape, execution, and result validation control it |

Routing is semantic rather than exact-string matching. The planner returns `analysis`, `sub_intent`, `answer_target`, filters, thresholds, bases, time scope, and presentation intent. The router validates that combination against the capability registry before any query executes.

## Repository structure

```text
.
├── app.py                              Streamlit router and hidden page registration
├── portfolio_app.py                    Model-backed portfolio workspace
├── verified_reports_app.py             Unlinked audited verification workspace
├── src/portfolio_agent/
│   ├── service.py                     Multi-stage orchestration
│   ├── providers.py                   Provider selection
│   ├── gemini.py                      Gemini planner and composer
│   ├── openai_planner.py              OpenAI planner and composer
│   ├── semantic/                      Registry, router and compiler
│   ├── analyses/trusted.py            Bounded domain workflows
│   ├── response/                      Answer plans, rendering and validation
│   ├── evidence/                      Typed claims and resolution
│   ├── analytics/trends.py            Deterministic trend facts
│   ├── safety.py                      SQLGlot safety boundary
│   ├── database.py                    Read-only SQLite adapter
│   └── policies/portfolio_metrics.v1.json
├── scripts/run_verified_report.py     Explicit no-model verification utility
├── tests/                              Accuracy, safety and behavior tests
├── Dockerfile                          Reproducible application image
└── render.yaml                         Render web-service Blueprint
```

## Local setup

### Requirements

- Python 3.12
- A Gemini or OpenAI API key
- The included SQLite portfolio file, or another compatible database configured with `PORTFOLIO_DB_PATH`

### Install

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Configure one provider in `.env`:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-3.5-flash
```

Or use OpenAI:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-5.4-mini
OPENAI_REASONING_EFFORT=low
```

Never commit `.env`, Streamlit secrets, or provider credentials.

### Run

```powershell
streamlit run app.py
```

Open `http://localhost:8501`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | Active planner and response provider: `gemini` or `openai` |
| `GEMINI_API_KEY` | — | Gemini credential |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Gemini model identifier |
| `OPENAI_API_KEY` | — | OpenAI credential |
| `OPENAI_MODEL` | `gpt-5.4-mini` | OpenAI model identifier |
| `OPENAI_REASONING_EFFORT` | `low` | OpenAI reasoning effort |
| `PORTFOLIO_DB_PATH` | auto-discovered | Absolute path to a compatible SQLite database |
| `AGENT_RESPONSE_COMPOSITION` | `model` | Set to `model` for provider composition or `fallback` for the validated-evidence renderer |
| `AGENT_MAX_MODEL_CALLS` | `3` | Per-request model-call budget |
| `AGENT_MAX_TOOL_CALLS` | `6` | Per-request analytical tool budget |

The main application requires an available model provider for semantic planning. It does not silently switch to keyword-based or preselected analysis when planning fails. If evidence has already been executed and validated but final wording fails grounding checks, the same evidence is rendered directly so a composition failure does not discard a valid analytical result.

## Metric governance

The active policy is stored in `src/portfolio_agent/policies/portfolio_metrics.v1.json`.

| Metric | Governed definition |
|---|---|
| Reporting date | Latest available `history.record_date` |
| Active portfolio | Select the applicable snapshot, then exclude `Paid-off` and `Write-off` |
| PAR0+ | `days_late > 0` |
| PAR30+ | `days_late >= 30` |
| PAR60+ | `days_late >= 60` |
| Outstanding exposure | `MAX(principal - amount_paid, 0)` |
| Driver contribution | Segment risky exposure divided by total active portfolio exposure at the same date |
| Resolved loan | Latest status is `Paid-off` or `Write-off` |

`amount_due` and `amount_paid` are cumulative snapshots. Period flows are derived with `LAG`; cumulative values are never summed across history rows as independent monthly payments.

## Data and model boundary

The provider receives the user question, a compact schema and policy contract, the typed analytical plan, and bounded semantic claims built from validated aggregate evidence. Each claim carries backend-owned values, direction, units, precision, time scope, evidence level, assertion guidance, and atomic provenance. The response model returns natural language plus claim IDs; it does not decide certainty or recalculate financial values. The SQLite file is not uploaded to the model provider. Raw portfolio rows are not sent unless a supported result explicitly requires them, and result size remains bounded.

The grounding validator expands only the dependencies of claims cited by each statement. It normalizes signed changes such as `-0.77` against equivalent wording such as “decreased by 0.77 percentage points,” keeps percent distinct from percentage points, validates comparison windows, and checks that inferred or unavailable evidence is described with appropriate language.

Every completed request records:

- Request and policy identifiers
- Selected route, analysis, sub-intent, and answer target
- Compiled or generated SQL and parameters
- Validation status, latency, row count, and repair count
- Semantic claim IDs, expanded dependencies, backend-owned evidence levels and assertion modes
- Response mode and grounding diagnostics

## Explicit no-model verification

Audited reports remain available through a separate, unlinked browser route for regression checks, development, and incident analysis:

```text
http://localhost:8501/verified-reports
```

On Render, append `/verified-reports` to the service URL. The page is registered with Streamlit so direct navigation works, but it is hidden from the root workspace and navigation menu.

The same reports can also be invoked from the command line:

```powershell
python scripts/run_verified_report.py par-trend
python scripts/run_verified_report.py par-drivers --show-sql
python scripts/run_verified_report.py schedule-validation
python scripts/run_verified_report.py rescheduled-par-share
python scripts/run_verified_report.py lifetime-performance
```

Both verification entry points are deliberately explicit. Neither acts as an automatic replacement for semantic planning in the primary workspace.

## Tests

```powershell
$env:PYTHONPATH='src'
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite verifies exact portfolio figures, snapshot semantics, cumulative-field handling, route normalization, route isolation, evidence contracts, trend classification, response focus, numeric grounding, provider failures, SQL attacks, bounded repair behavior, and Streamlit startup.

## Docker

Build and run the same image used for deployment:

```powershell
docker build -t lendable-portfolio-intelligence .
docker run --rm -p 8501:10000 --env-file .env -e PORT=10000 lendable-portfolio-intelligence
```

The container starts `app.py`, binds Streamlit to `0.0.0.0`, reads Render's `PORT`, exposes `/_stcore/health`, excludes local credentials from the build context, and packages the portfolio database as read-only application data.


