"""Enterprise AI Portfolio & Value Management Hub.

A single Streamlit view of a synthetic industrial AI portfolio:
what is in the book, why it exists, and what value it has booked.
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Enterprise AI Portfolio & Value Management Hub",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#FF6B35"
SLATE = "#1F2933"
INK = "#1C2833"
MUTED = "#5C6B73"
LINE = "#E6E2DC"
POSITIVE = "#1F7A4D"
NEGATIVE = "#9B2C2C"

BU_ORDER = [
    "Aggregates",
    "Minerals",
    "Metals",
    "Supply Chain",
    "Finance",
    "Corporate IT",
]
STAGE_ORDER = ["Intake", "Discovery", "Pilot", "Production", "Retired"]
CATEGORY_ORDER = ["Enterprise-wide", "Business-led", "Everyday AI"]
RISK_ORDER = ["Minimal", "Limited", "High"]

CATEGORY_COLORS = {
    "Enterprise-wide": "#1F2933",
    "Business-led": "#FF6B35",
    "Everyday AI": "#8D99AE",
}
RISK_COLORS = {
    "Minimal": "#5C6B73",
    "Limited": "#E09F3E",
    "High": "#FF6B35",
}
# ML chart only. Restrained executive palette: navy, amber, muted crimson.
ML_ACT_COLORS = {
    "Minimal": "#1F2933",
    "Limited": "#D97706",
    "High": "#9F3A3A",
}
VALUE_COLORS = {
    "Expected value": "#1F2933",
    "Realized value": "#FF6B35",
}

DATA_PATH = Path(__file__).resolve().parent / "data" / "ai_portfolio_mock.csv"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: "Source Sans 3", "Segoe UI", sans-serif;
    }
    .stApp { background: #F7F8FA; }
    [data-testid="stMainBlockContainer"],
    .block-container {
        max-width: 100%;
        padding-top: 4.6rem !important;
        padding-bottom: 1.6rem !important;
        padding-left: 1.35rem !important;
        padding-right: 1.35rem !important;
    }
    [data-testid="stHorizontalBlock"] { align-items: stretch; }
    [data-testid="stColumn"] {
        display: flex;
        flex-direction: column;
    }
    [data-testid="stColumn"] > div {
        flex: 1;
        display: flex;
        flex-direction: column;
    }
    section[data-testid="stSidebar"] {
        background: #1F2933;
        border-right: 1px solid #1F2933;
    }
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #F4F1EC !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #C5CDD6 !important;
    }
    .brand { display: flex; gap: 12px; align-items: center; margin: 0 0 8px; }
    .brand-mark {
        width: 14px; height: 28px; border-radius: 2px;
        background: #FF6B35; display: inline-block;
    }
    .brand-kicker {
        color: #FF6B35; font-size: 11px; font-weight: 700;
        letter-spacing: 0.14em; text-transform: uppercase;
    }
    .brand-name { color: #F7F8FA; font-size: 20px; font-weight: 700; line-height: 1.2; }
    .eyebrow {
        color: #FF6B35; font-weight: 700; letter-spacing: 0.14em;
        font-size: 12px; text-transform: uppercase; margin: 0;
    }
    .hero h1 {
        color: #1F2933; font-size: 32px; line-height: 1.15;
        font-weight: 700; letter-spacing: -0.03em; margin: 6px 0 8px;
    }
    .hero p {
        color: #3D4C57; font-size: 16px; line-height: 1.4;
        max-width: 920px; margin: 0 0 2px;
    }
    .kpi {
        background: #FFFFFF;
        border: 1px solid #E6E2DC;
        border-top: 3px solid #FF6B35;
        border-radius: 12px;
        padding: 12px 14px 11px;
        min-height: 118px;
        height: 100%;
        box-sizing: border-box;
        box-shadow: 0 1px 2px rgba(31, 41, 51, 0.04);
    }
    .kpi-label {
        font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase;
        color: #3E4C59; font-weight: 700; margin: 0;
    }
    .kpi-value {
        font-size: 30px; font-weight: 700; color: #1F2933;
        letter-spacing: -0.03em; margin: 6px 0 4px; line-height: 1.05;
    }
    .kpi-value.pos { color: #1F7A4D; }
    .kpi-value.neg { color: #9B2C2C; }
    .kpi-hint { font-size: 14.5px; color: #3E4C59; line-height: 1.4; margin: 0; }
    .insight {
        background: #FFF6F2;
        border: 1px solid #F3D2C6;
        border-radius: 10px;
        padding: 12px 14px;
        color: #1C2833;
        font-size: 15.5px;
        line-height: 1.45;
        margin: 10px 0 4px;
    }
    .tier-legend { display: flex; flex-wrap: wrap; gap: 16px; margin: 2px 0 8px; }
    .tier-legend span { color: #24303A; font-size: 14px; font-weight: 600; display: inline-flex; align-items: center; gap: 6px; }
    .tier-legend i { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
    .factor-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 8px 0 10px; }
    .factor {
        background: #FFFFFF;
        border: 1px solid #E6E2DC;
        border-top: 3px solid #FF6B35;
        border-radius: 10px;
        padding: 10px 12px 11px;
    }
    .factor-k {
        font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
        color: #3E4C59; font-weight: 700; margin: 0;
    }
    .factor-v { font-size: 18px; font-weight: 700; color: #1F2933; margin: 4px 0 0; line-height: 1.25; }
    .scenario {
        background: #FFFFFF;
        border: 1px solid #E6E2DC;
        border-top: 3px solid #FF6B35;
        border-radius: 12px;
        padding: 14px 14px 12px;
        height: 100%;
        box-sizing: border-box;
    }
    .scenario.recommended { border-top-color: #1F2933; }
    .scenario.critical { border-top-color: #DC2626; }
    .insight.critical { background: #FEF2F2; border-color: #FECACA; }
    .gate-row {
        display: flex;
        flex-wrap: wrap;
        align-items: stretch;
        gap: 10px 0;
        width: 100%;
        margin: 4px 0 2px;
    }
    .gate-card {
        flex: 1 1 200px;
        min-width: 0;
        background: #FFFFFF;
        border: 1px solid #E6E2DC;
        border-top: 4px solid #475569;
        border-radius: 12px;
        padding: 12px 12px 13px;
        box-sizing: border-box;
    }
    .gate-card.amber { border-top-color: #D97706; }
    .gate-card.terracotta { border-top-color: #FF6B35; }
    .gate-card.teal { border-top-color: #0F766E; }
    .gate-pill {
        display: inline-block;
        margin: 0 0 8px;
        padding: 3px 8px;
        border-radius: 999px;
        background: #475569;
        color: #FFFFFF;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.04em;
        line-height: 1.3;
    }
    .gate-card.amber .gate-pill { background: #D97706; }
    .gate-card.terracotta .gate-pill { background: #FF6B35; }
    .gate-card.teal .gate-pill { background: #0F766E; }
    .gate-rule {
        margin: 0;
        color: #24303A;
        font-size: 14.5px;
        line-height: 1.4;
    }
    .gate-dots {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 4px;
        margin: 10px 0 0;
    }
    .gate-dots i {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #E2E8F0;
        display: inline-block;
    }
    .gate-card.amber .gate-dots i.on { background: #D97706; }
    .gate-card.terracotta .gate-dots i.on { background: #FF6B35; }
    .gate-dots span {
        margin-left: 4px;
        color: #1F2933;
        font-size: 12.5px;
        font-weight: 700;
        line-height: 1.3;
    }
    .gate-join {
        flex: 0 0 34px;
        align-self: center;
        text-align: center;
        color: #64748B;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.02em;
        line-height: 1;
        border-bottom: 2px dashed #94A3B8;
        padding-bottom: 3px;
        margin: 0 2px 6px;
    }
    .scenario-kicker {
        font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
        color: #FF6B35; font-weight: 700; margin: 0;
    }
    .scenario h5 { color: #1F2933; font-size: 18px; line-height: 1.25; margin: 4px 0 8px; font-weight: 700; }
    .scenario p { color: #24303A; font-size: 14.5px; line-height: 1.45; margin: 0 0 8px; }
    .scenario-amount { color: #1F2933; font-size: 26px; font-weight: 700; letter-spacing: -0.03em; margin: 0; }
    .scenario-note { color: #3E4C59; font-size: 13px; line-height: 1.4; margin: 4px 0 0; }
    .playbook { margin: 6px 0 0; padding-left: 18px; color: #1C2833; }
    .playbook li { margin: 0 0 6px; font-size: 15px; line-height: 1.4; }
    .callout {
        background: #FFFFFF;
        border: 1px solid #E6E2DC;
        border-left: 4px solid #FF6B35;
        border-radius: 10px;
        padding: 14px 16px 12px;
        min-height: 132px;
    }
    .callout.slate { border-left-color: #1F2933; }
    .callout-kicker {
        font-size: 11.5px; letter-spacing: 0.08em; text-transform: uppercase;
        color: #5C6B73; font-weight: 700; margin: 0;
    }
    .callout-num {
        font-size: 32px; font-weight: 700; color: #1F2933;
        letter-spacing: -0.03em; margin: 4px 0 2px; line-height: 1;
    }
    .callout p { color: #24303A; font-size: 15.5px; line-height: 1.45; margin: 0; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E6E2DC; }
    .stTabs [data-baseweb="tab"] {
        height: 44px; background: transparent; border-radius: 0;
        color: #5C6B73; font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #FF6B35 !important;
        border-bottom: 2px solid #FF6B35 !important;
    }
    h4 {
        color: #1F2933 !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        margin-top: 0.45rem !important;
        margin-bottom: 0.15rem !important;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: #2C3A45 !important;
        font-size: 15.5px !important;
        line-height: 1.45 !important;
    }
    [data-testid="stPlotlyChart"] { overflow: visible; }
    header[data-testid="stHeader"] {
        background: #F7F8FA !important;
        border-bottom: 1px solid #E6E2DC;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "id",
        "name",
        "business_unit",
        "category",
        "stage",
        "strategic_goal",
        "sponsor",
        "cost_eur",
        "expected_value_eur",
        "realized_value_eur",
        "data_readiness",
        "eu_ai_act_risk",
        "reusable_component",
        "short_description",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Portfolio file is missing columns: {sorted(missing)}")
    df["roi_pct"] = (df["realized_value_eur"] - df["cost_eur"]) / df["cost_eur"] * 100
    return df


def eur(value: float) -> str:
    sign = "-" if value < 0 else ""
    amount = abs(value)
    if amount >= 1_000_000:
        return f"{sign}€{amount / 1_000_000:.2f}m"
    if amount >= 1_000:
        return f"{sign}€{amount / 1_000:.0f}k"
    return f"{sign}€{amount:,.0f}"


def compact_million_ticks(max_value: float) -> tuple[list[int], list[str]]:
    """Even million steps, labeled €0, €2M, €4M, and so on."""
    if max_value <= 0:
        return [0], ["€0"]
    step = 2_000_000 if max_value > 4_000_000 else 1_000_000
    top = int(((int(max_value) // step) + 1) * step)
    ticks = list(range(0, top + 1, step))
    labels = ["€0" if tick == 0 else f"€{tick // 1_000_000}M" for tick in ticks]
    return ticks, labels


def ordered(series: pd.Series, preference: list[str]) -> list[str]:
    present = set(series.unique())
    return [item for item in preference if item in present]


def apply_chart(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Source Sans 3, Segoe UI, sans-serif", "color": INK, "size": 14},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.14,
            "xanchor": "center",
            "x": 0.5,
            "title": "",
            "font": {"size": 14, "color": INK},
            "itemsizing": "constant",
            "itemwidth": 30,
            "entrywidthmode": "pixels",
            "entrywidth": 190,
            "traceorder": "normal",
        },
        margin={"l": 64, "r": 28, "t": 72, "b": 64},
        height=height,
        hoverlabel={"font_size": 14, "font_family": "Source Sans 3, Segoe UI, sans-serif"},
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=LINE,
        tickfont={"color": "#24303A", "size": 13},
        title_font={"color": INK, "size": 14},
    )
    fig.update_yaxes(
        gridcolor="#E4E8ED",
        zeroline=False,
        tickfont={"color": "#24303A", "size": 13},
        title_font={"color": INK, "size": 14},
    )
    return fig


def kpi_card(label: str, value: str, hint: str, tone: str = "") -> None:
    tone_class = f" {tone}" if tone else ""
    st.markdown(
        f"""
        <div class="kpi">
            <p class="kpi-label">{label}</p>
            <div class="kpi-value{tone_class}">{value}</div>
            <p class="kpi-hint">{hint}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def count_phrase(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def portfolio_insight(df: pd.DataFrame) -> str:
    below = df[df["roi_pct"] < 0]
    early = below[below["stage"].isin(["Intake", "Discovery"])]
    decision = below[below["stage"].isin(["Pilot", "Retired"])]
    production_below = below[below["stage"] == "Production"]
    sentences = []
    if len(decision):
        verb = "belongs" if len(decision) == 1 else "belong"
        sentences.append(
            f"{count_phrase(len(decision), 'pilot or retired initiative', 'pilot or retired initiatives')} "
            f"{verb} in a continue-or-stop review because realized value is still below investment."
        )
    if len(early):
        verb = "has" if len(early) == 1 else "have"
        sentences.append(
            f"{count_phrase(len(early), 'intake or discovery case', 'intake and discovery cases')} "
            f"{verb} no realized value yet, which is expected before a pilot."
        )
    if len(production_below):
        if len(production_below) == 1:
            sentences.append("1 production initiative has not yet earned back its investment.")
        else:
            sentences.append(
                f"{len(production_below)} production initiatives have not yet earned back their investment."
            )
    elif (df["stage"] == "Production").any():
        sentences.append("Every production initiative in this view has earned back its investment.")
    return " ".join(sentences)


def render_overview(df: pd.DataFrame) -> None:
    investment = float(df["cost_eur"].sum())
    expected = float(df["expected_value_eur"].sum())
    realized = float(df["realized_value_eur"].sum())
    roi = ((realized - investment) / investment * 100) if investment else 0.0
    realization = (realized / expected * 100) if expected else 0.0

    cards = st.columns(5)
    specs = [
        ("Initiatives", f"{len(df)}", "In the current filter", ""),
        ("Investment", eur(investment), "Capital plus operating cost", ""),
        ("Expected value", eur(expected), "Approved value cases", ""),
        ("Realized value", eur(realized), "Booked benefit to date", ""),
        (
            "Portfolio ROI",
            f"{roi:.0f}%",
            "(Realized − investment) / investment",
            "pos" if roi >= 0 else "neg",
        ),
    ]
    for column, (label, value, hint, tone) in zip(cards, specs):
        with column:
            kpi_card(label, value, hint, tone)

    st.markdown(
        f'<div class="insight">{portfolio_insight(df)} '
        f"Realization rate is {realization:.0f}% of the value case "
        f"({eur(expected - realized)} still ahead of the book).</div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Portfolio by stage")
    st.caption(
        "A snapshot of the live book, split by how each initiative is led. "
        "Intake is thin because new demand is gated. Production is the stock already scaled, not a conversion rate."
    )
    stage_counts = (
        df.groupby(["stage", "category"], as_index=False)
        .size()
        .rename(columns={"size": "initiatives"})
    )
    stage_fig = go.Figure()
    for category in ordered(stage_counts["category"], CATEGORY_ORDER):
        subset = stage_counts[stage_counts["category"] == category]
        stage_fig.add_trace(
            go.Bar(
                x=subset["stage"],
                y=subset["initiatives"],
                name=category,
                marker_color=CATEGORY_COLORS[category],
                hovertemplate="<b>%{x}</b><br>" + category + ": %{y} initiatives<extra></extra>",
            )
        )
    stage_fig.update_layout(
        barmode="stack",
        xaxis={"categoryorder": "array", "categoryarray": ordered(df["stage"], STAGE_ORDER)},
        yaxis={"title": "", "dtick": 1},
    )
    apply_chart(stage_fig, 380)
    st.plotly_chart(stage_fig, width="stretch", config=PLOT_CONFIG)

    with st.expander("Stage-Gate Criteria"):
        st.markdown(
            """
<div class="gate-row">
<div class="gate-card">
<p class="gate-pill">Intake → Discovery</p>
<p class="gate-rule">Business problem, sponsor, and strategic goal defined.</p>
</div>
<div class="gate-join">--&gt;</div>
<div class="gate-card amber">
<p class="gate-pill">Discovery → Pilot</p>
<p class="gate-rule">Initial cost/value case reviewed with Finance; EU AI Act risk classified.</p>
<div class="gate-dots"><i class="on"></i><i class="on"></i><i class="on"></i><i></i><i></i><span>Sufficient data</span></div>
</div>
<div class="gate-join">--&gt;</div>
<div class="gate-card terracotta">
<p class="gate-pill">Pilot → Production</p>
<p class="gate-rule">KPIs validated, security sign-off complete, delivery risk &lt; 70%.</p>
<div class="gate-dots"><i class="on"></i><i class="on"></i><i class="on"></i><i class="on"></i><i></i><span>Ready for scale</span></div>
</div>
<div class="gate-join">--&gt;</div>
<div class="gate-card teal">
<p class="gate-pill">Production → Value Tracking</p>
<p class="gate-rule">Realized value tracked vs. business case; reuse opportunities logged.</p>
</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Expected and realized value by business unit")
    st.caption("Terracotta is value already booked. Slate is the approved value case. The gap is still ahead of us.")
    totals = (
        df.groupby("business_unit", as_index=False)[["expected_value_eur", "realized_value_eur"]]
        .sum()
    )
    value_fig = go.Figure()
    for column, label in (
        ("expected_value_eur", "Expected value"),
        ("realized_value_eur", "Realized value"),
    ):
        value_fig.add_trace(
            go.Bar(
                x=totals["business_unit"],
                y=totals[column],
                name=label,
                marker_color=VALUE_COLORS[label],
                hovertemplate="<b>%{x}</b><br>" + label + ": €%{y:,.0f}<extra></extra>",
            )
        )
    value_fig.update_layout(
        barmode="group",
        xaxis={"categoryorder": "array", "categoryarray": ordered(totals["business_unit"], BU_ORDER)},
    )
    apply_chart(value_fig, 400)
    peak = float(totals[["expected_value_eur", "realized_value_eur"]].max().max())
    tick_values, tick_labels = compact_million_ticks(peak)
    value_fig.update_yaxes(
        tickmode="array",
        tickvals=tick_values,
        ticktext=tick_labels,
        range=[0, tick_values[-1]],
        title="",
    )
    st.plotly_chart(value_fig, width="stretch", config=PLOT_CONFIG)


def component_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("reusable_component")
        .agg(
            initiatives=("id", "count"),
            unit_count=("business_unit", "nunique"),
            business_units=("business_unit", lambda values: ", ".join(sorted(values.unique()))),
            investment_eur=("cost_eur", "sum"),
            expected_value_eur=("expected_value_eur", "sum"),
            realized_value_eur=("realized_value_eur", "sum"),
        )
        .reset_index()
        .sort_values(["unit_count", "initiatives"], ascending=[False, False])
    )
    summary["signal"] = summary["unit_count"].apply(
        lambda count: "Shared platform" if count >= 2 else "Single unit"
    )
    return summary


def render_reuse(df: pd.DataFrame) -> None:
    summary = component_summary(df)
    shared = summary[summary["unit_count"] >= 2]
    shared_ids = set(df.loc[df["reusable_component"].isin(shared["reusable_component"]), "id"])
    shared_investment = float(df.loc[df["id"].isin(shared_ids), "cost_eur"].sum())

    stat_cols = st.columns(3)
    with stat_cols[0]:
        kpi_card("Shared components", f"{len(shared)}", "Used in two or more business units", "")
    with stat_cols[1]:
        kpi_card(
            "Units involved",
            f"{df.loc[df['id'].isin(shared_ids), 'business_unit'].nunique() if shared_ids else 0}",
            "Units already touching a shared component",
            "",
        )
    with stat_cols[2]:
        kpi_card(
            "Investment on shared components",
            eur(shared_investment),
            "Spend that can sit on a common platform",
            "",
        )

    st.markdown("#### Where the same component already crosses units")
    st.caption(
        "Darker cells are more initiatives. A component that appears in several units is a reuse candidate. "
        "Several initiatives in the same cell are a duplication check inside that unit."
    )

    matrix = pd.crosstab(df["reusable_component"], df["business_unit"])
    matrix = matrix.reindex(columns=[unit for unit in BU_ORDER if unit in matrix.columns]).fillna(0)
    matrix = matrix.loc[summary["reusable_component"].tolist()]
    text = matrix.astype(int).astype(str)
    text = text.mask(matrix.eq(0), "")
    heat = go.Figure(
        data=go.Heatmap(
            z=matrix.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            text=text.values,
            texttemplate="%{text}",
            textfont={"size": 14, "color": SLATE},
            colorscale=[[0, "#F4F6F8"], [1, ACCENT]],
            showscale=False,
            xgap=6,
            ygap=6,
            hovertemplate="<b>%{y}</b><br>%{x}: %{z} initiatives<extra></extra>",
        )
    )
    apply_chart(heat, 360)
    heat.update_layout(margin={"l": 240, "r": 20, "t": 64, "b": 16})
    heat.update_xaxes(side="top", showgrid=False, automargin=True)
    heat.update_yaxes(showgrid=False, autorange="reversed", automargin=False)
    st.plotly_chart(heat, width="stretch", config=PLOT_CONFIG)

    st.markdown("#### Component ledger")
    st.caption("Shared platform marks a component already funded in more than one business unit.")
    ledger = summary.rename(
        columns={
            "reusable_component": "Component",
            "initiatives": "Initiatives",
            "unit_count": "Units",
            "business_units": "Business units",
            "investment_eur": "Investment",
            "expected_value_eur": "Expected value",
            "realized_value_eur": "Realized value",
            "signal": "Signal",
        }
    )
    st.dataframe(
        ledger,
        width="stretch",
        hide_index=True,
        column_config={
            "Investment": st.column_config.NumberColumn(format="euro"),
            "Expected value": st.column_config.NumberColumn(format="euro"),
            "Realized value": st.column_config.NumberColumn(format="euro"),
        },
    )

    clusters = (
        df.groupby(["reusable_component", "business_unit"], as_index=False)
        .size()
        .rename(columns={"size": "initiatives"})
    )
    clusters = clusters[clusters["initiatives"] >= 2].sort_values(
        ["initiatives", "business_unit"], ascending=[False, True]
    )
    st.markdown("#### Inside a single unit")
    if clusters.empty:
        st.caption("No component is repeated inside the same business unit in this view.")
    else:
        st.caption(
            "These clusters are the first place to look for a local model factory, or for two teams paying for the same work."
        )
        cluster_view = clusters.rename(
            columns={
                "reusable_component": "Component",
                "business_unit": "Business unit",
                "initiatives": "Initiatives",
            }
        )
        st.dataframe(cluster_view, width="stretch", hide_index=True)

    st.markdown("#### Initiative register")
    st.caption("Search stays inside the sidebar filters.")
    search_col, component_col = st.columns([2, 1])
    with search_col:
        query = st.text_input(
            "Search",
            placeholder="Name, sponsor, component, goal, or description",
            label_visibility="collapsed",
        )
    with component_col:
        component_options = sorted(df["reusable_component"].unique())
        chosen_components = st.multiselect(
            "Reusable component",
            component_options,
            placeholder="All reusable components",
        )

    register = df.copy()
    if chosen_components:
        register = register[register["reusable_component"].isin(chosen_components)]
    if query.strip():
        blob = (
            register["id"].astype(str)
            + " "
            + register["name"]
            + " "
            + register["sponsor"]
            + " "
            + register["reusable_component"]
            + " "
            + register["strategic_goal"]
            + " "
            + register["short_description"]
        ).str.lower()
        register = register[blob.str.contains(query.strip().lower(), regex=False)]

    st.caption(f"{len(register)} initiatives")
    if register.empty:
        st.info("Nothing in the current filter matches that search.")
        return

    register = register.sort_values("id")
    view = register[
        [
            "id",
            "name",
            "business_unit",
            "category",
            "stage",
            "strategic_goal",
            "reusable_component",
            "sponsor",
            "cost_eur",
            "expected_value_eur",
            "realized_value_eur",
            "roi_pct",
            "data_readiness",
            "eu_ai_act_risk",
            "short_description",
        ]
    ].rename(
        columns={
            "id": "ID",
            "name": "Initiative",
            "business_unit": "Business unit",
            "category": "Category",
            "stage": "Stage",
            "strategic_goal": "Strategic goal",
            "reusable_component": "Reusable component",
            "sponsor": "Sponsor",
            "cost_eur": "Investment",
            "expected_value_eur": "Expected value",
            "realized_value_eur": "Realized value",
            "roi_pct": "ROI %",
            "data_readiness": "Data readiness",
            "eu_ai_act_risk": "EU AI Act",
            "short_description": "Description",
        }
    )
    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        column_config={
            "Investment": st.column_config.NumberColumn(format="euro"),
            "Expected value": st.column_config.NumberColumn(format="euro"),
            "Realized value": st.column_config.NumberColumn(format="euro"),
            "ROI %": st.column_config.NumberColumn(format="%.1f"),
            "Data readiness": st.column_config.NumberColumn(format="%d"),
            "Description": st.column_config.TextColumn(width="large"),
        },
    )


def render_risk(df: pd.DataFrame) -> None:
    high = df[df["eu_ai_act_risk"] == "High"]
    low_ready = df[df["data_readiness"] <= 2]
    both = df[(df["eu_ai_act_risk"] == "High") & (df["data_readiness"] <= 2)]

    left, right = st.columns(2)
    with left:
        high_body = (
            "No high-risk initiatives in this view."
            if high.empty
            else "Classified High under the EU AI Act. These need a conformity path before they scale."
        )
        st.markdown(
            f"""
            <div class="callout">
                <p class="callout-kicker">EU AI Act · High risk</p>
                <div class="callout-num">{len(high)}</div>
                <p>{high_body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        low_body = (
            "No initiatives scored 2 or below in this view."
            if low_ready.empty
            else "Scored 2 or below on data readiness. A strong value case is not enough to leave discovery."
        )
        st.markdown(
            f"""
            <div class="callout slate">
                <p class="callout-kicker">Data readiness · 2 or below</p>
                <div class="callout-num">{len(low_ready)}</div>
                <p>{low_body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if len(both):
        names = "; ".join(both.sort_values("id")["name"].tolist())
        st.markdown(
            f'<div class="insight">{len(both)} initiatives are both high-risk and low readiness: {names}. '
            "They should not pass the next gate on value case alone.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="insight">No initiative in this view is both high-risk and low readiness.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Cost, value case, and readiness")
    st.caption(
        "Horizontal position is investment. Vertical position is the approved value case. "
        "Bubble size is data readiness from 1 to 5. The dotted line is where the value case only covers its cost."
    )
    # Readiness is a 1–5 rubric, so a score of 5 is always the same size.
    size_ref = 2.0 * 5 / (42**2)
    risk_fig = go.Figure()
    for risk in ordered(df["eu_ai_act_risk"], RISK_ORDER):
        subset = df[df["eu_ai_act_risk"] == risk]
        risk_fig.add_trace(
            go.Scatter(
                x=subset["cost_eur"],
                y=subset["expected_value_eur"],
                mode="markers",
                name=risk,
                marker={
                    "size": subset["data_readiness"],
                    "sizemode": "area",
                    "sizeref": size_ref,
                    "sizemin": 7,
                    "color": RISK_COLORS[risk],
                    "line": {"width": 1, "color": "#FFFFFF"},
                    "opacity": 0.92,
                },
                customdata=subset[
                    ["id", "name", "business_unit", "stage", "data_readiness", "reusable_component"]
                ].to_numpy(),
                hovertemplate=(
                    "<b>%{customdata[1]}</b><br>"
                    "%{customdata[0]} · %{customdata[2]} · %{customdata[3]}<br>"
                    "Investment €%{x:,.0f}<br>"
                    "Expected value €%{y:,.0f}<br>"
                    "Data readiness %{customdata[4]}/5<br>"
                    "%{customdata[5]}<extra></extra>"
                ),
            )
        )
    x_max = float(df["cost_eur"].max()) * 1.15
    y_max = float(df["expected_value_eur"].max()) * 1.12
    risk_fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=x_max,
        y1=x_max,
        line={"color": "#C5CDD4", "dash": "dot", "width": 1},
    )
    risk_fig.update_layout(
        xaxis={"title": "Investment (EUR)", "tickprefix": "€", "tickformat": ",", "range": [0, x_max]},
        yaxis={
            "title": "Expected value (EUR)",
            "tickprefix": "€",
            "tickformat": ",",
            "range": [0, y_max],
        },
        legend_title_text="",
    )
    apply_chart(risk_fig, 460)
    risk_fig.update_layout(margin={"l": 72, "r": 36, "t": 64, "b": 84})
    st.plotly_chart(risk_fig, width="stretch", config=PLOT_CONFIG)

    st.markdown("#### Watchlist")
    st.caption("High EU AI Act risk, or data readiness of 2 or below.")
    watch = df[(df["eu_ai_act_risk"] == "High") | (df["data_readiness"] <= 2)].copy()
    if watch.empty:
        st.caption("Nothing on the watchlist in this view.")
        return

    def reason(row: pd.Series) -> str:
        parts = []
        if row["eu_ai_act_risk"] == "High":
            parts.append("High EU AI Act risk")
        if row["data_readiness"] <= 2:
            parts.append("Data readiness 2 or below")
        return " · ".join(parts)

    watch["reason"] = watch.apply(reason, axis=1)
    watch["_risk_rank"] = watch["eu_ai_act_risk"].map({"High": 0, "Limited": 1, "Minimal": 2})
    watch = watch.sort_values(["_risk_rank", "data_readiness", "id"])
    watch_view = watch[
        [
            "id",
            "name",
            "business_unit",
            "stage",
            "eu_ai_act_risk",
            "data_readiness",
            "cost_eur",
            "expected_value_eur",
            "reason",
        ]
    ].rename(
        columns={
            "id": "ID",
            "name": "Initiative",
            "business_unit": "Business unit",
            "stage": "Stage",
            "eu_ai_act_risk": "EU AI Act",
            "data_readiness": "Data readiness",
            "cost_eur": "Investment",
            "expected_value_eur": "Expected value",
            "reason": "Why it is here",
        }
    )
    st.dataframe(
        watch_view,
        width="stretch",
        hide_index=True,
        column_config={
            "Investment": st.column_config.NumberColumn(format="euro"),
            "Expected value": st.column_config.NumberColumn(format="euro"),
        },
    )


DRIVER_LABELS = {
    "cost_eur": "Investment",
    "expected_value_eur": "Expected value",
    "data_readiness": "Data readiness",
    "eu_ai_act_risk_Limited": "EU AI Act: Limited",
    "eu_ai_act_risk_High": "EU AI Act: High",
    "category_Business-led": "Category: Business-led",
    "category_Everyday AI": "Category: Everyday AI",
}
DRIVER_ACTIONS = {
    "cost_eur": "Reconfirm funding against the value case before stage-gate",
    "expected_value_eur": "Tighten the value case before stage-gate",
    "data_readiness": "Run a data readiness check before stage-gate",
    "eu_ai_act_risk_Limited": "Clear the EU AI Act assessment before stage-gate",
    "eu_ai_act_risk_High": "Finish the EU AI Act conformity path before stage-gate",
    "category_Business-led": "Confirm the business sponsor is accountable at the gate",
    "category_Everyday AI": "Confirm everyday-AI scale still has an owner and a control",
}


def risk_tier(score: float) -> str:
    if score >= 70:
        return "High risk"
    if score >= 40:
        return "Elevated risk"
    return "Low risk"


TIER_COLORS = {
    "High risk": "#DC2626",
    "Elevated risk": "#FF6B35",
    "Low risk": "#475569",
}


def explain_initiative(row: pd.Series) -> str:
    """Two plain sentences: why this score, and what to do before the gate."""
    score = float(row["risk_score"])
    readiness = int(row["data_readiness"])
    act = str(row["eu_ai_act_risk"])
    readiness_clause = f"data readiness is {readiness} out of 5"
    if readiness <= 2:
        readiness_clause += ", which is too thin to pass a gate"
    if act == "High":
        act_clause = "the use is High risk under the EU AI Act"
    elif act == "Limited":
        act_clause = "the EU AI Act class is Limited"
    else:
        act_clause = "the EU AI Act class is Minimal"
    return (
        f"{row['name']} scores {score:.0f}% because {readiness_clause} and {act_clause}. "
        f"Before the next stage-gate: {str(row['suggested_action']).rstrip('.')}."
    )


def delivery_target(df: pd.DataFrame) -> pd.Series:
    """Fixed governance label so the demo model is deterministic.

    A case is treated as elevated delivery risk when the data is not ready,
    when a high-risk AI use is already expensive, or when the value case is
    thin relative to the money already committed. Category is deliberately
    left out of the label so the model can show whether it adds anything.
    """
    weak_data = df["data_readiness"] <= 2
    costly_high_risk = (df["eu_ai_act_risk"] == "High") & (df["cost_eur"] >= 200_000)
    thin_value = (df["expected_value_eur"] < df["cost_eur"] * 2.5) & (df["data_readiness"] <= 3)
    return (weak_data | costly_high_risk | thin_value).astype(int)


def _model_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        ["cost_eur", "expected_value_eur", "data_readiness", "eu_ai_act_risk", "category"]
    ].copy()


def _feature_key(raw_name: str) -> str:
    name = raw_name.split("__", 1)[-1]
    return name


def score_delivery_risk(book: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """Fit a logistic regression on the full book and score every row."""
    features = _model_frame(book)
    target = delivery_target(book)
    encoder = OneHotEncoder(
        categories=[["Minimal", "Limited", "High"], CATEGORY_ORDER],
        drop="first",
        sparse_output=False,
        handle_unknown="ignore",
    )
    pipeline = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", "passthrough", ["cost_eur", "expected_value_eur", "data_readiness"]),
                        ("cat", encoder, ["eu_ai_act_risk", "category"]),
                    ]
                ),
            ),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(alpha=1.0, max_iter=1000, random_state=42),
            ),
        ]
    )
    pipeline.fit(features, target)
    model = pipeline.named_steps["model"]
    positive = list(model.classes_).index(1)
    probability = pipeline.predict_proba(features)[:, positive] * 100
    transformed = pipeline.named_steps["scale"].transform(
        pipeline.named_steps["prep"].transform(features)
    )
    contributions = transformed * model.coef_[0]
    feature_keys = [_feature_key(name) for name in pipeline.named_steps["prep"].get_feature_names_out()]
    actions = []
    driver_names = []
    for row in contributions:
        if float(row.max()) <= 0:
            actions.append("Keep the standard stage-gate review")
            driver_names.append("No single upward driver")
            continue
        lead = feature_keys[int(row.argmax())]
        actions.append(DRIVER_ACTIONS.get(lead, "Keep the standard stage-gate review"))
        driver_names.append(DRIVER_LABELS.get(lead, lead))

    scored = book.copy()
    scored["risk_score"] = probability.round(1)
    scored["gate_label"] = target.to_numpy()
    scored["suggested_action"] = actions
    scored["risk_driver"] = driver_names
    scored["risk_tier"] = scored["risk_score"].map(risk_tier)

    drivers = pd.DataFrame(
        {
            "driver": [DRIVER_LABELS.get(key, key) for key in feature_keys],
            "coefficient": model.coef_[0],
        }
    ).sort_values("coefficient", ascending=False)
    return scored, drivers, pipeline


def similar_pairs(df: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    """Cross-unit pairs whose names and descriptions read alike."""
    columns = [
        "initiative_a",
        "unit_a",
        "component_a",
        "initiative_b",
        "unit_b",
        "component_b",
        "similarity",
        "same_tag",
    ]
    if len(df) < 2 or df["business_unit"].nunique() < 2:
        return pd.DataFrame(columns=columns)

    documents = (
        df["name"].fillna("").astype(str)
        + ". "
        + df["short_description"].fillna("").astype(str)
        + ". "
        + df["reusable_component"].fillna("").astype(str)
    )
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(documents)
    similarity = cosine_similarity(matrix)
    units = df["business_unit"].tolist()
    names = df["name"].tolist()
    components = df["reusable_component"].tolist()
    pairs = []
    for left in range(len(df)):
        for right in range(left + 1, len(df)):
            if units[left] == units[right]:
                continue
            pairs.append(
                {
                    "initiative_a": names[left],
                    "unit_a": units[left],
                    "component_a": components[left],
                    "initiative_b": names[right],
                    "unit_b": units[right],
                    "component_b": components[right],
                    "similarity": round(float(similarity[left, right]) * 100, 1),
                    "same_tag": "Yes" if components[left] == components[right] else "No",
                }
            )
    if not pairs:
        return pd.DataFrame(columns=columns)
    ranked = pd.DataFrame(pairs).sort_values(["similarity", "initiative_a"], ascending=[False, True])
    top = ranked.head(limit)
    missed = ranked[ranked["same_tag"] == "No"].head(1)
    combined = pd.concat([top, missed], ignore_index=True).drop_duplicates(
        subset=["initiative_a", "initiative_b"]
    )
    return combined.sort_values(["similarity", "initiative_a"], ascending=[False, True])


def _risk_bubble_trace(subset: pd.DataFrame, act_class: str, size_ref: float) -> go.Scatter:
    """One EU AI Act class. X is the exact readiness score, with a white edge on every bubble."""
    ordered_rows = subset.sort_values("risk_score")
    return go.Scatter(
        x=ordered_rows["data_readiness"],
        y=ordered_rows["risk_score"],
        mode="markers",
        name=act_class,
        marker={
            "size": ordered_rows["cost_eur"],
            "sizemode": "area",
            "sizeref": size_ref,
            "sizemin": 9,
            "color": ML_ACT_COLORS[act_class],
            "line": {"width": 1.5, "color": "#FFFFFF"},
            "opacity": 1,
        },
        customdata=ordered_rows[
            ["id", "name", "business_unit", "stage", "data_readiness", "risk_tier", "risk_driver"]
        ].to_numpy(),
        hovertemplate=(
            "<b>%{customdata[1]}</b><br>"
            "%{customdata[0]} · %{customdata[2]} · %{customdata[3]}<br>"
            "Data readiness %{customdata[4]}/5 · EU AI Act "
            + act_class
            + "<br>Delivery risk %{y:.0f}% · %{customdata[5]}<br>"
            "Main driver: %{customdata[6]}<extra></extra>"
        ),
    )


def _label_priority(
    figure: go.Figure,
    plotted: pd.DataFrame,
    limit: int = 4,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Leader-line labels for the highest-risk initiatives, plus the largest investment if it is not already named."""
    if plotted.empty:
        return
    ranked = plotted.sort_values(["risk_score", "cost_eur", "id"], ascending=[False, False, True])
    picked = []
    seen_readiness: set[int] = set()
    for _, item in ranked.iterrows():
        readiness = int(item["data_readiness"])
        if readiness in seen_readiness:
            continue
        picked.append(item)
        seen_readiness.add(readiness)
        if len(picked) == min(3, limit):
            break
    largest = plotted.sort_values(["cost_eur", "risk_score"], ascending=[False, False]).iloc[0]
    if int(largest["data_readiness"]) not in seen_readiness and len(picked) < limit:
        picked.append(largest)
    panel = {} if row is None else {"row": row, "col": col}
    for item in picked:
        readiness = int(item["data_readiness"])
        score = float(item["risk_score"])
        # One name per readiness tick. Text grows away from the bubble.
        if score >= 80 and readiness <= 2:
            ax, ay, xanchor, yanchor = 18, 22, "left", "top"
        elif score >= 80:
            ax, ay, xanchor, yanchor = 22, -16, "left", "bottom"
        elif score < 40:
            ax, ay, xanchor, yanchor = 0, -26, "center", "bottom"
        else:
            ax = 18 if readiness <= 2 else -18
            ay, xanchor, yanchor = 20, ("left" if ax > 0 else "right"), "top"
        figure.add_annotation(
            x=readiness,
            y=score,
            text=str(item["name"]),
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor="#94A3B8",
            ax=ax,
            ay=ay,
            xanchor=xanchor,
            yanchor=yanchor,
            font={"size": 12, "color": INK},
            bgcolor="rgba(255,255,255,0.92)",
            borderpad=2,
            **panel,
        )


def _add_decision_zones(figure: go.Figure, row: int | None = None, col: int | None = None) -> None:
    """Four gate zones. The split is readiness 3 and the 70% hold line."""
    panel = {} if row is None else {"row": row, "col": col}
    zones = (
        (0.45, 2.5, 70, 112, "rgba(159, 58, 58, 0.09)"),
        (2.5, 5.55, 70, 112, "rgba(217, 119, 6, 0.08)"),
        (0.45, 2.5, 0, 70, "rgba(31, 41, 51, 0.035)"),
        (2.5, 5.55, 0, 70, "rgba(15, 118, 110, 0.07)"),
    )
    for x0, x1, y0, y1, color in zones:
        figure.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=color,
            line={"width": 0},
            layer="below",
            **panel,
        )
    figure.add_shape(
        type="line",
        x0=2.5,
        x1=2.5,
        y0=0,
        y1=112,
        line={"color": "#CBD5E1", "width": 1, "dash": "dot"},
        layer="below",
        **panel,
    )


def _clear_inplot_legend(figure: go.Figure, top: int) -> None:
    """Drop the in-plot legend. The titled color key is rendered above the chart instead."""
    figure.update_layout(showlegend=False, margin={"l": 68, "r": 28, "t": top, "b": 60})


def portfolio_risk_headline(scored: pd.DataFrame) -> str:
    """One action line. It follows the filtered book, not a fixed slogan."""
    low_ready_high = int(((scored["data_readiness"] <= 2) & (scored["risk_score"] >= 70)).sum())
    if low_ready_high:
        return (
            "High delivery risk clusters where data readiness is low"
            "—requiring stricter stage-gate controls"
        )
    if int((scored["risk_score"] >= 70).sum()):
        return "Delivery risk stays above the gate line—hold progression until the gap is closed"
    return "Delivery risk sits below the gate line—advance on the standard stage-gate"


def portfolio_risk_chart(scored: pd.DataFrame, split: bool = False) -> go.Figure:
    """Readiness against predicted delivery risk, framed as a 2×2 stage-gate matrix.

    Points sit on the exact readiness tick. Split view keeps one panel per EU AI Act class.
    """
    plotted = scored.copy()
    cost_max = float(plotted["cost_eur"].max()) or 1.0
    size_ref = 2.0 * cost_max / (34**2)
    axis_x = {
        "title": "Data readiness",
        "tickmode": "array",
        "tickvals": [1, 2, 3, 4, 5],
        "range": [0.4, 5.6],
        "showgrid": False,
        "zeroline": False,
    }
    axis_y = {
        "title": "Predicted delivery risk",
        "ticksuffix": "%",
        "tickmode": "array",
        "tickvals": [0, 20, 40, 60, 80, 100],
        "range": [0, 112],
        "gridcolor": "#E4E8ED",
        "zeroline": False,
    }

    if not split:
        figure = go.Figure()
        _add_decision_zones(figure)
        for act_class in RISK_ORDER:
            subset = plotted[plotted["eu_ai_act_risk"] == act_class]
            if subset.empty:
                continue
            figure.add_trace(_risk_bubble_trace(subset, act_class, size_ref))
        figure.add_hline(y=70, line_dash="dash", line_color="#9F3A3A", line_width=1.25)
        figure.add_hline(y=80, line_dash="dot", line_color="#7F1D1D", line_width=1.25)
        figure.add_annotation(
            x=5.45, y=67, text="70% gate hold", showarrow=False, xanchor="right",
            font={"size": 11, "color": "#9F3A3A"},
        )
        figure.add_annotation(
            x=5.45, y=83, text="80% critical", showarrow=False, xanchor="right",
            font={"size": 11, "color": "#7F1D1D"},
        )
        for x_pos, y_pos, text, anchor in (
            (1.15, 109, "Lower readiness", "left"),
            (4.85, 109, "Higher readiness", "right"),
            (1.15, 74, "Gate Hold / Remediate", "left"),
            (4.85, 90, "Monitor & Control", "right"),
            (1.15, 12, "Strengthen readiness", "left"),
            (4.85, 12, "Scale / Advance", "right"),
        ):
            figure.add_annotation(
                x=x_pos,
                y=y_pos,
                text=text,
                showarrow=False,
                xanchor=anchor,
                font={"size": 11, "color": "#64748B"},
            )
        _label_priority(figure, plotted, limit=4)
        figure.update_layout(xaxis=axis_x, yaxis=axis_y)
        apply_chart(figure, 500)
        _clear_inplot_legend(figure, top=28)
        figure.update_layout(margin={"l": 68, "r": 28, "t": 28, "b": 64})
        return figure

    figure = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        subplot_titles=["Minimal", "Limited", "High"],
        horizontal_spacing=0.05,
    )
    for index, act_class in enumerate(RISK_ORDER, start=1):
        subset = plotted[plotted["eu_ai_act_risk"] == act_class]
        _add_decision_zones(figure, row=1, col=index)
        if subset.empty:
            figure.add_annotation(
                x=3, y=50, text="None in this filter", showarrow=False,
                font={"size": 13, "color": MUTED}, row=1, col=index,
            )
        else:
            figure.add_trace(_risk_bubble_trace(subset, act_class, size_ref), row=1, col=index)
            _label_priority(figure, subset, limit=2, row=1, col=index)
        figure.add_hline(y=70, line_dash="dash", line_color="#9F3A3A", line_width=1.1, row=1, col=index)
        figure.add_hline(y=80, line_dash="dot", line_color="#7F1D1D", line_width=1.1, row=1, col=index)
        figure.update_xaxes(axis_x, row=1, col=index)
    figure.update_yaxes(axis_y, row=1, col=1)
    figure.update_yaxes(
        {"ticksuffix": "%", "tickmode": "array", "tickvals": [0, 20, 40, 60, 80, 100], "range": [0, 112]},
        row=1, col=2,
    )
    figure.update_yaxes(
        {"ticksuffix": "%", "tickmode": "array", "tickvals": [0, 20, 40, 60, 80, 100], "range": [0, 112]},
        row=1, col=3,
    )
    apply_chart(figure, 500)
    _clear_inplot_legend(figure, top=72)
    return figure


def render_high_risk_options(scored: pd.DataFrame) -> None:
    """Three factual options for one high-risk initiative. No estimated loss figures."""
    st.markdown('#### High-risk action options')
    high_risk = scored[scored['risk_score'] >= 70].sort_values(
        ['risk_score', 'id'], ascending=[False, True]
    )
    if high_risk.empty:
        st.info('No initiatives in this filter are at or above the 70% high-risk line.')
        return

    labels = [
        f"{row.id}  ·  {row['name']}  ({row.risk_score:.0f}%)" for _, row in high_risk.iterrows()
    ]
    label_to_id = dict(zip(labels, high_risk['id']))
    selected = st.selectbox(
        'Select a high-risk initiative',
        labels,
        index=0,
        key='ml_high_risk_option',
    )
    chosen = high_risk.loc[high_risk['id'] == label_to_id[selected]].iloc[0]
    readiness = int(chosen['data_readiness'])
    st.markdown(
        f"""
        <div class='insight'>
            <strong>{chosen['name']}</strong> · {chosen['id']}<br>
            Stage {chosen['stage']} · data readiness {readiness}/5 ·
            EU AI Act {chosen['eu_ai_act_risk']} · investment {eur(float(chosen['cost_eur']))} ·
            predicted risk {float(chosen['risk_score']):.0f}%
        </div>
        <ol class='playbook'>
            <li>Hold stage progression until data readiness ({readiness}/5) and the EU AI Act check ({chosen['eu_ai_act_risk']}) are completed.</li>
            <li>Narrow scope or reuse the existing {chosen['reusable_component']} component.</li>
            <li>Pause the initiative and reallocate effort to higher-readiness items.</li>
        </ol>
        """,
        unsafe_allow_html=True,
    )


def render_ml(df: pd.DataFrame, book: pd.DataFrame) -> None:
    st.markdown("#### Stage-gate delivery risk")
    try:
        scored_book, drivers, _pipeline = score_delivery_risk(book)
    except ValueError as exc:
        st.warning(f"The delivery-risk model could not be fit. {exc}")
        scored_book = None

    if scored_book is not None:
        scored = scored_book[scored_book["id"].isin(df["id"])].sort_values(
            ["risk_score", "id"], ascending=[False, True]
        )
        total = len(scored)
        high_count = int((scored["risk_score"] >= 70).sum())
        elevated_count = int(((scored["risk_score"] >= 40) & (scored["risk_score"] < 70)).sum())
        low_count = int((scored["risk_score"] < 40).sum())
        count_cols = st.columns(3)
        with count_cols[0]:
            kpi_card("High risk", f"{high_count} of {total}", "70% or above", "neg")
        with count_cols[1]:
            kpi_card("Elevated risk", f"{elevated_count} of {total}", "40–69%", "")
        with count_cols[2]:
            kpi_card("Low risk", f"{low_count} of {total}", "Below 40%", "pos")
        st.markdown(
            "<div class='insight'>Each score is a lightweight logistic regression estimate of delivery risk, "
            "using data readiness, EU AI Act class, investment, and expected value. "
            "On this 25-row synthetic book it demonstrates the scoring logic. "
            "A production model would be trained on historical gate outcomes.</div>",
            unsafe_allow_html=True,
        )

        st.markdown(f"#### {portfolio_risk_headline(scored)}")
        st.caption(
            "Horizontal axis is data readiness, 1 to 5. Vertical axis is predicted delivery risk. "
            "Bubble size is investment. Color is the EU AI Act risk tier."
        )
        act_view = st.radio(
            "EU AI Act view",
            ["All tiers together", "Separate by EU AI Act tier"],
            horizontal=True,
            key="ml_act_view",
        )
        st.markdown(
            "<div class='tier-legend' style='margin: 10px 0 16px;'>"
            "<span>EU AI Act risk (bubble color):</span>"
            f"<span><i style='background:{ML_ACT_COLORS['Minimal']}'></i>Minimal</span>"
            f"<span><i style='background:{ML_ACT_COLORS['Limited']}'></i>Limited</span>"
            f"<span><i style='background:{ML_ACT_COLORS['High']}'></i>High</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            portfolio_risk_chart(scored, split=act_view.startswith("Separate")),
            width="stretch",
            config=PLOT_CONFIG,
        )
        st.caption(
            "Note: scores are a logistic regression on this synthetic book "
            "(readiness, EU AI Act class, investment, expected value). "
            "The dashed line is the 70% gate hold. The dotted line is 80% critical. "
            "Readiness of 3 is the divide between lower and higher readiness."
        )

        render_high_risk_options(scored)

        st.markdown("#### Why is it risky?")
        choice_labels = [
            f"{row.id}  ·  {row['name']}  ({row.risk_score:.0f}%)" for _, row in scored.iterrows()
        ]
        choice_ids = dict(zip(choice_labels, scored["id"]))
        selected_label = st.selectbox(
            "Select an initiative to inspect",
            choice_labels,
            index=0,
            key="ml_inspect_initiative",
        )
        chosen = scored.loc[scored["id"] == choice_ids[selected_label]].iloc[0]
        st.markdown(
            f"""
            <div class="factor-row">
                <div class="factor">
                    <p class="factor-k">Data readiness</p>
                    <p class="factor-v">{int(chosen['data_readiness'])} / 5</p>
                </div>
                <div class="factor">
                    <p class="factor-k">EU AI Act risk</p>
                    <p class="factor-v">{chosen['eu_ai_act_risk']}</p>
                </div>
                <div class="factor">
                    <p class="factor-k">Stage and investment</p>
                    <p class="factor-v">{chosen['stage']} · {eur(float(chosen['cost_eur']))}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="insight">{explain_initiative(chosen)}</div>', unsafe_allow_html=True)

        st.markdown("#### Highest-risk initiatives")
        st.caption("The cases most likely to struggle at the next stage-gate in this view.")
        top = scored.head(6)
        view = top[["name", "business_unit", "stage", "risk_score", "suggested_action"]].rename(
            columns={
                "name": "Initiative",
                "business_unit": "BU",
                "stage": "Stage",
                "risk_score": "Risk %",
                "suggested_action": "Next action",
            }
        )
        st.dataframe(
            view,
            width="stretch",
            hide_index=True,
            column_config={
                "Risk %": st.column_config.NumberColumn(format="%.0f"),
                "Next action": st.column_config.TextColumn(width="large"),
            },
        )

        st.markdown("#### What drives the score")
        st.caption(
            "Across the whole book, terracotta inputs push a delivery-risk score up and slate inputs pull it down."
        )
        driver_colors = [ACCENT if value > 0 else SLATE for value in drivers["coefficient"]]
        driver_fig = go.Figure(
            go.Bar(
                y=drivers["driver"],
                x=drivers["coefficient"],
                orientation="h",
                marker_color=driver_colors,
                hovertemplate="%{y}<br>Coefficient %{x:.2f}<extra></extra>",
            )
        )
        driver_fig.update_layout(
            xaxis={"title": "Coefficient", "zeroline": True, "zerolinecolor": LINE},
            yaxis={
                "autorange": "reversed",
                "categoryorder": "array",
                "categoryarray": drivers["driver"].tolist(),
            },
            margin={"l": 180, "r": 16, "t": 24, "b": 48},
        )
        apply_chart(driver_fig, 300)
        driver_fig.update_layout(margin={"l": 180, "r": 16, "t": 24, "b": 48})
        driver_fig.update_xaxes(zeroline=True, zerolinecolor=LINE)
        st.plotly_chart(driver_fig, width="stretch", config=PLOT_CONFIG)

    st.markdown("#### Overlap detector")
    st.caption(
        "TF-IDF on the name, the description, and the reusable-component tag. "
        "Pairs are limited to different business units. Short texts keep cosine scores modest, so read the ranking. "
        "Same tag = No is a resemblance the manual tag did not already group."
    )
    pairs = similar_pairs(df)
    if pairs.empty:
        st.info("No cross-unit pairs in this view. Clear the business-unit filter to compare units.")
        return
    pair_view = pairs.rename(
        columns={
            "initiative_a": "Initiative A",
            "unit_a": "Unit A",
            "component_a": "Tag A",
            "initiative_b": "Initiative B",
            "unit_b": "Unit B",
            "component_b": "Tag B",
            "similarity": "Similarity %",
            "same_tag": "Same tag",
        }
    )
    st.dataframe(
        pair_view,
        width="stretch",
        hide_index=True,
        column_config={"Similarity %": st.column_config.NumberColumn(format="%.0f")},
    )


def main() -> None:
    if not DATA_PATH.exists():
        st.error(f"Portfolio file not found at {DATA_PATH}.")
        st.stop()

    try:
        portfolio = load_data(str(DATA_PATH))
    except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(f"Could not read the portfolio file. {exc}")
        st.stop()

    st.sidebar.markdown(
        """
        <div class="brand">
            <span class="brand-mark"></span>
            <div>
                <div class="brand-kicker">Group AI Office</div>
                <div class="brand-name">Portfolio Hub</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Synthetic book for steering. Filters apply to every tab. Leave one empty to include all.")
    st.sidebar.markdown("### Filters")

    selected_units = st.sidebar.multiselect("Business unit", BU_ORDER)
    selected_categories = st.sidebar.multiselect("Category", CATEGORY_ORDER)
    selected_stages = st.sidebar.multiselect("Stage", STAGE_ORDER)

    filtered = portfolio
    if selected_units:
        filtered = filtered[filtered["business_unit"].isin(selected_units)]
    if selected_categories:
        filtered = filtered[filtered["category"].isin(selected_categories)]
    if selected_stages:
        filtered = filtered[filtered["stage"].isin(selected_stages)]

    st.sidebar.caption(f"Showing {len(filtered)} of {len(portfolio)} initiatives.")

    st.markdown(
        """
        <div class="hero">
            <p class="eyebrow">Industrial AI · Portfolio control</p>
            <h1>Enterprise AI Portfolio &amp; Value Management Hub</h1>
            <p>What we are doing with AI, why it is on the book, and what value it is creating
            across aggregates, minerals, metals, and group functions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.info("No initiatives match these filters. Clear a sidebar filter to widen the view.")
        st.stop()

    overview, reuse, risk, ml = st.tabs(
        ["Executive Overview", "Overlaps & Reuse", "Risk & Readiness", "ML Signals & Predictions"]
    )
    with overview:
        render_overview(filtered)
    with reuse:
        render_reuse(filtered)
    with risk:
        render_risk(filtered)
    with ml:
        render_ml(filtered, portfolio)


if __name__ == "__main__":
    main()
