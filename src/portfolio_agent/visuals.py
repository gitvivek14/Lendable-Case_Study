from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from .models import ResultSection


COLORS = ["#0f766e", "#2f5d7c", "#d89b36", "#b85c5c", "#6b7fb8"]


def build_figure(section: ResultSection) -> go.Figure:
    data = section.data.copy()
    labels = {str(column): _label(str(column)) for column in data.columns}
    data = data.rename(columns=labels)
    x = labels.get(str(section.x), section.x) if section.x else None
    y = [labels.get(str(column), str(column)) for column in section.y]
    color = labels.get(str(section.color), section.color) if section.color else None
    if section.display == "stacked":
        figure = px.bar(
            data,
            x=x,
            y=y[0],
            color=color,
            barmode="stack",
            text_auto=".1f",
            color_discrete_sequence=COLORS,
        )
        figure.update_yaxes(range=[0, 100], ticksuffix="%")
    elif section.display == "bar":
        figure = px.bar(
            data,
            x=x,
            y=y[0] if len(y) == 1 else y,
            color=color,
            barmode="group",
            color_discrete_sequence=COLORS,
        )
        if any("pct" in column for column in section.y):
            figure.update_yaxes(ticksuffix="%")
    else:
        figure = px.line(
            data,
            x=x,
            y=y[0] if len(y) == 1 else y,
            color=color,
            markers=True,
            color_discrete_sequence=COLORS,
        )
        if any("pct" in column for column in section.y):
            figure.update_yaxes(ticksuffix="%")

    figure.update_layout(
        height=390,
        margin=dict(l=16, r=16, t=24, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        hovermode="x unified" if section.display == "line" else "closest",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#274052"),
        yaxis_title="",
        xaxis_title="",
        xaxis=dict(gridcolor="rgba(39,64,82,.06)", linecolor="rgba(39,64,82,.16)"),
        yaxis=dict(gridcolor="rgba(39,64,82,.09)", linecolor="rgba(39,64,82,.16)"),
    )
    return figure


def _label(value: str) -> str:
    replacements = {
        "par0": "PAR0+",
        "par30": "PAR30+",
        "par60": "PAR60+",
        "pct": "%",
        "mob": "month on book",
    }
    label = value.replace("_", " ")
    for old, new in replacements.items():
        label = label.replace(old, new)
    return label.title().replace("Par", "PAR")
