"""Streamlit dashboard for Urban Company 90-day repeat booking discovery."""

from datetime import datetime
import html
import json
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bias_handling import _is_diversion_proxy, _parse_theme_ids
import primary_research
import rag_qa

BASE_DIR = Path(__file__).resolve().parent
OPP_PATH = BASE_DIR / "data" / "opportunities" / "opportunity_scores.json"
FUNNEL_PATH = BASE_DIR / "data" / "clean" / "funnel.json"
GOLDEN_SCORES_PATH = BASE_DIR / "data" / "evals" / "golden_set_scores.json"
GOLDEN_SHEET_PATH = BASE_DIR / "data" / "golden" / "labelling_sheet.csv"
CODEBOOK_PATH = BASE_DIR / "data" / "golden" / "codebook.json"
EXTRACTIONS_PATH = BASE_DIR / "data" / "extractions" / "extractions.csv"
CLEAN_RECORDS_PATH = BASE_DIR / "data" / "clean" / "clean_records.csv"
VERIFY_SUMMARY_PATH = BASE_DIR / "data" / "evals" / "verify_summary.json"
PIPELINE_SUMMARY_PATH = BASE_DIR / "data" / "evals" / "pipeline_summary.json"
THEME_BY_CATEGORY_PATH = BASE_DIR / "data" / "opportunities" / "theme_by_category.json"

SOURCE_DISPLAY_LABELS: dict[str, str] = {
    "play_store": "Google Play Store",
    "app_store": "Apple App Store",
    "reddit": "Reddit",
    "kaggle_reviews": "Kaggle",
}

# Unified Urban Company Design System Tokens
UC_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
UC_PRIMARY = "#0F766E"
UC_GREEN = "#15803D"
UC_AMBER = "#D97706"
UC_RED = "#DC2626"
UC_SLATE = "#64748B"

# Product-fit color coding (preserving exact codebook fit_score values)
FIT_LEGEND_META: dict[int, tuple[str, str]] = {
    5: ("Fit 5 — High product fit", "#15803D"),
    4: ("Fit 4 — Moderate-high product fit", "#0F766E"),
    3: ("Fit 3 — Moderate product fit", "#D97706"),
    1: ("Fit 1 — Outside current product scope", "#DC2626"),
}

FIT_TABLE_STYLES: dict[int, str] = {
    1: "background-color: #FEF2F2; color: #991B1B; font-weight: 600;",
    3: "background-color: #FFFBEB; color: #92400E; font-weight: 600;",
    4: "background-color: #F0FDFA; color: #115E59; font-weight: 600;",
    5: "background-color: #ECFDF5; color: #065F46; font-weight: 600;",
}

THEME_DISPLAY_LABELS: dict[str, str] = {
    "T1_limited_awareness": "T1 — Limited service awareness",
    "T2_geographic_unavailability": "T2 — Geographic/provider unavailability",
    "T3_pricing_perception": "T3 — Pricing perception",
    "T4_technician_trust": "T4 — Technician trust and quality",
    "T5_turns_to_alternative": "T5 — Turns to a local or known alternative",
    "T6_unresponsive_support": "T6 — Unresponsive support",
    "T7_app_booking_friction": "T7 — App/booking technical friction",
    "T8_professional_noshow": "T8 — Professional no-show or cancellation",
    "T9_refund_warranty_clarity": "T9 — Refund/warranty clarity",
}


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _get_data_date(path: Path) -> str:
    if path.exists():
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
    return "2026-12-05"


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* ── Urban Company AI Discovery Engine: Unified Design System ── */
        html, body, .stApp, [data-testid="stAppViewContainer"], button, input, select, textarea {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
        }
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #F7F8FA;
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background-color: rgba(247, 248, 250, 0.92);
            backdrop-filter: blur(6px);
            border-bottom: 1px solid #E5E7EB;
        }
        .block-container, [data-testid="stMainBlockContainer"] {
            padding-top: 4.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1240px;
            overflow: visible;
        }

        /* Consistent heading & text hierarchy across all 7 tabs */
        h1, h2, h3, h4 {
            color: #0F172A !important;
            letter-spacing: -0.015em;
        }
        h2 {
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            margin-top: 0.75rem !important;
            margin-bottom: 0.35rem !important;
        }
        h3 {
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            margin-top: 0.65rem !important;
            margin-bottom: 0.35rem !important;
        }
        h4 {
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            margin-top: 0.5rem !important;
            margin-bottom: 0.3rem !important;
        }
        p, li {
            color: #334155;
            line-height: 1.55;
        }
        [data-testid="stCaptionContainer"] {
            color: #64748B !important;
            font-size: 0.84rem !important;
            line-height: 1.45 !important;
        }

        /* Top bar & hero */
        .uc-topbar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem 1rem;
            padding-top: 0.25rem;
            padding-bottom: 0.95rem;
            border-bottom: 1px solid #E5E7EB;
            margin-bottom: 1.25rem;
            overflow: visible;
        }
        .uc-brand {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.015em;
        }
        .uc-topbar-label {
            font-size: 0.82rem;
            color: #0F766E;
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-weight: 600;
            white-space: nowrap;
        }
        .uc-hero {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.35rem;
        }
        .uc-hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0 0 0.5rem 0;
            line-height: 1.18;
        }
        .uc-hero-subtitle {
            font-size: 1rem;
            color: #475569;
            max-width: 840px;
            margin: 0 0 1rem 0;
            line-height: 1.55;
        }
        .uc-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .uc-info-pill {
            font-size: 0.81rem;
            color: #334155;
            background-color: #F0FDFA;
            border: 1px solid #CCFBF1;
            padding: 0.32rem 0.8rem;
            border-radius: 999px;
        }
        .uc-info-pill strong {
            color: #0F766E;
            margin-right: 0.25rem;
        }

        /* Unified cards (KPI cards, bordered containers, expanders, explorer cards) */
        .uc-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 1rem 1.15rem;
            margin-bottom: 1.1rem;
        }
        .uc-kpi-label {
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .uc-kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 0.35rem 0.25rem;
        }
        [data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            overflow: hidden;
        }
        [data-testid="stExpander"] summary {
            font-weight: 600 !important;
            color: #0F172A !important;
        }

        /* Unified Top Navigation Bar (all 7 tabs) */
        [data-baseweb="tab-list"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 0.35rem;
            gap: 0.35rem;
            border-bottom: 1px solid #E5E7EB !important;
            margin-bottom: 1.35rem;
            overflow-x: auto;
            flex-wrap: nowrap;
        }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
            display: none !important;
        }
        [data-baseweb="tab"] {
            height: 2.35rem !important;
            border-radius: 8px !important;
            padding: 0.35rem 0.95rem !important;
            background-color: transparent !important;
            color: #475569 !important;
            font-size: 0.87rem !important;
            font-weight: 600 !important;
            border: 1px solid transparent !important;
            white-space: nowrap !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-baseweb="tab"]:hover {
            background-color: #F0FDFA !important;
            color: #0F766E !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #0F766E !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 2px rgba(15, 118, 110, 0.22);
        }

        /* Uniform buttons, inputs, dropdowns, progress bars, tables, alerts */
        .stButton > button, .stDownloadButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }
        .stButton > button[kind="primary"] {
            background-color: #0F766E !important;
            border-color: #0F766E !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #115E59 !important;
            border-color: #115E59 !important;
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #FFFFFF !important;
            border: 1px solid #D1D5DB !important;
            color: #0F172A !important;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
            background-color: #F0FDFA !important;
            border-color: #0F766E !important;
            color: #0F766E !important;
        }
        .stTextInput input, .stNumberInput input, [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border-color: #D1D5DB !important;
            border-radius: 8px !important;
            color: #0F172A !important;
        }
        .stTextInput input:focus, [data-baseweb="select"] > div:focus-within {
            border-color: #0F766E !important;
            box-shadow: 0 0 0 1px #0F766E !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            overflow: hidden;
        }
        [data-testid="stProgress"] > div > div > div {
            background-color: #0F766E !important;
        }
        [data-testid="stAlert"] {
            border-radius: 10px !important;
            border: 1px solid #E5E7EB !important;
        }

        /* Explorer & Quote Cards */
        .uc-explorer-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 1rem 1.15rem;
            margin-bottom: 0.7rem;
        }
        .uc-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
            margin-bottom: 0.45rem;
            font-size: 0.76rem;
        }
        .uc-badge {
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            display: inline-block;
            line-height: 1.3;
        }
        .uc-badge-src { background-color: #F0FDFA; color: #0F766E; border: 1px solid #CCFBF1; }
        .uc-badge-theme { background-color: #F1F5F9; color: #334155; border: 1px solid #E2E8F0; }
        .uc-badge-neg { background-color: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
        .uc-badge-neu { background-color: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
        .uc-badge-pos { background-color: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
        .uc-meta-text { color: #64748B; font-size: 0.78rem; }
        .uc-snippet { color: #1E293B; font-size: 0.92rem; line-height: 1.5; }
        mark.uc-hl { background-color: #FEF08A; color: #0F172A; padding: 0 3px; border-radius: 3px; }

        /* Unified Section Kickers & How It Works Module (aligned to main design system) */
        .uc-how-shell {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 1.35rem 1.5rem;
            margin-top: 0.25rem;
            margin-bottom: 1rem;
        }
        .uc-how-purple {
            color: #0F766E;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .uc-how-serif {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.4rem 0;
            line-height: 1.22;
            letter-spacing: -0.02em;
        }
        .uc-how-sub {
            color: #475569;
            font-size: 0.96rem;
            line-height: 1.55;
            margin: 0;
        }
        .uc-stage-row {
            display: flex;
            gap: 0.65rem;
            overflow-x: auto;
            padding-bottom: 0.5rem;
            margin-bottom: 0.75rem;
        }
        .uc-stage-card {
            min-width: 145px;
            flex: 1 0 145px;
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 0.8rem 0.85rem;
        }
        .uc-stage-card.selected {
            border: 2px solid #0F766E;
            background-color: #F0FDFA;
            box-shadow: 0 1px 3px rgba(15, 118, 110, 0.14);
        }
        .uc-stage-top {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .uc-stage-badge {
            width: 26px;
            height: 26px;
            border-radius: 999px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.74rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .uc-stage-badge.done { background-color: #0F766E; color: #FFFFFF; }
        .uc-stage-badge.pending { background-color: #E2E8F0; color: #475569; }
        .uc-stage-name { font-weight: 700; font-size: 0.85rem; color: #0F172A; line-height: 1.25; }
        .uc-stage-metric { font-size: 0.77rem; color: #64748B; }
        .uc-progress-track {
            position: relative;
            width: 100%;
            height: 6px;
            background-color: #E5E7EB;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 1.35rem;
        }
        .uc-progress-teal {
            height: 100%;
            background-color: #0F766E;
            border-radius: 999px;
            transition: width 0.25s ease;
        }
        .uc-progress-purple {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            background-color: #115E59;
        }
        .uc-how-body {
            font-size: 0.95rem;
            line-height: 1.6;
            color: #334155;
            margin-bottom: 1rem;
        }
        .uc-evidence-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            font-size: 0.95rem;
            line-height: 1.55;
            color: #1E293B;
        }
        .uc-hl-green {
            background-color: #ECFDF5;
            color: #065F46;
            padding: 1px 4px;
            border-radius: 4px;
            border: 1px solid #A7F3D0;
        }
        .uc-bar-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.5rem;
            font-size: 0.9rem;
        }
        .uc-bar-label { width: 145px; flex-shrink: 0; color: #334155; }
        .uc-bar-track { flex: 1; height: 9px; background: #E5E7EB; border-radius: 999px; overflow: hidden; }
        .uc-bar-fill { height: 100%; background: #0F766E; border-radius: 999px; }
        .uc-bar-val { width: 76px; text-align: right; font-weight: 600; color: #0F172A; }

        /* Responsive layout tweaks for mobile */
        @media (max-width: 768px) {
            .block-container, [data-testid="stMainBlockContainer"] {
                padding-top: 3.75rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .uc-hero {
                padding: 1rem 1.1rem;
            }
            .uc-hero-title {
                font-size: 1.55rem;
            }
            .uc-kpi-value {
                font-size: 1.4rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .uc-progress-teal { transition: none !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_uc_chart_layout(fig: go.Figure, **overrides) -> go.Figure:
    """Apply consistent Urban Company typography, surfaces, and grid styling to any Plotly chart."""
    base = dict(
        font=dict(family=UC_FONT_FAMILY, size=12, color="#334155"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_family=UC_FONT_FAMILY),
    )
    base.update(overrides)
    fig.update_layout(**base)
    return fig


def _render_kpi_card(value: str, label: str) -> None:
    st.markdown(
        f'<div class="uc-kpi-card"><div class="uc-kpi-label">{label}</div>'
        f'<div class="uc-kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _style_opportunity_table(df: pd.DataFrame):
    """Grey out unreliable rows and apply a color-blind-safe palette to Fit (1/3/5)."""

    def _row_style(row: pd.Series) -> list[str]:
        if row["Status"] != "reliable":
            return ["color: #888888; background-color: #F3F4F6;"] * len(row)
        return [""] * len(row)

    def _fit_style(val: object) -> str:
        try:
            score = int(val)
        except (TypeError, ValueError):
            return ""
        return FIT_TABLE_STYLES.get(score, "")

    return df.style.apply(_row_style, axis=1).map(_fit_style, subset=["Fit"])


def _build_opportunity_lollipop_chart(themes: list[dict]) -> go.Figure:
    """Build horizontal lollipop chart: Frequency (%) sorted highest-to-lowest, colored by Fit."""
    sorted_themes = sorted(themes, key=lambda t: (-float(t["frequency_pct"]), -int(t["count"])))
    ordered_labels = [
        THEME_DISPLAY_LABELS.get(t["theme_id"], t["theme_id"]) for t in sorted_themes
    ]
    max_freq = max((float(t["frequency_pct"]) for t in sorted_themes), default=25.0)

    fig = go.Figure()

    # Thin horizontal stems from 0 to each theme's frequency (never connecting across themes)
    for t, label in zip(sorted_themes, ordered_labels):
        freq = float(t["frequency_pct"])
        fig.add_trace(
            go.Scatter(
                x=[0.0, freq],
                y=[label, label],
                mode="lines",
                line=dict(color="#CBD5E1", width=2.2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Circular dots + count labels grouped by Fit score for a clean legend
    for fit_val in (5, 4, 3, 1):
        group = [t for t in sorted_themes if int(t["fit_score"]) == fit_val]
        if not group:
            continue
        legend_name, color_hex = FIT_LEGEND_META[fit_val]
        fig.add_trace(
            go.Scatter(
                x=[float(t["frequency_pct"]) for t in group],
                y=[THEME_DISPLAY_LABELS.get(t["theme_id"], t["theme_id"]) for t in group],
                mode="markers+text",
                name=legend_name,
                text=[f"  {int(t['count'])}" for t in group],
                textposition="middle right",
                textfont=dict(size=12, color="#1F2937"),
                marker=dict(
                    size=13,
                    color=color_hex,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                customdata=[[t["theme_id"], int(t["count"]), t["metric_tree_node"]] for t in group],
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Frequency: %{x:.1f}% (n=%{customdata[1]})<br>"
                    "Journey node: %{customdata[2]}<br>"
                    f"{legend_name}<extra></extra>"
                ),
            )
        )

    _apply_uc_chart_layout(
        fig,
        margin=dict(l=10, r=40, t=20, b=30),
        height=430,
        xaxis=dict(
            title="Frequency (% of relevant records)",
            range=[0, max_freq * 1.18],
            gridcolor="#F1F5F9",
            zeroline=True,
            zerolinecolor="#CBD5E1",
        ),
        yaxis=dict(
            title="Customer themes",
            categoryorder="array",
            categoryarray=list(reversed(ordered_labels)),
            gridcolor="#F8FAFC",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
        ),
        clickmode="event+select",
    )
    return fig


def _get_representative_quotes(
    theme_id: str, df: pd.DataFrame, limit: int = 3
) -> list[dict]:
    """Return up to `limit` real customer quotes from extractions.csv for theme_id."""
    sub = df[df["theme_list"].apply(lambda lst: theme_id in lst)].copy()
    has_quote = ~sub["quote"].str.strip().isin(["", "not_stated", "unknown"])
    sub = sub[has_quote].copy()
    if sub.empty:
        return []

    sub["_qv"] = sub["quote_verified"].str.strip().str.lower() == "true"
    sub["_has_reason"] = ~sub["reason_stated"].str.strip().isin(["", "not_stated", "unknown"])
    sub = sub.sort_values(by=["_qv", "_has_reason"], ascending=[False, False])

    out: list[dict] = []
    for r in sub.head(limit).itertuples(index=False):
        reason = r.reason_stated.strip() if r.reason_stated.strip() not in ("", "not_stated", "unknown") else "not_stated"
        next_need = (
            r.next_need_mentioned.strip()
            if r.next_need_mentioned.strip() not in ("", "not_stated", "unknown")
            else ""
        )
        unmet = f"{reason}" + (f" (next need: {next_need})" if next_need else "")
        out.append(
            {
                "id": r.id,
                "source": r.source,
                "quote": r.quote.strip(),
                "unmet_need": unmet,
            }
        )
    return out


def _compute_key_insights(themes: list[dict], cb_by_id: dict[str, dict]) -> dict[str, dict]:
    """Derive the 3 Key Insights cards dynamically from existing opportunity & codebook data."""
    most_freq = max(themes, key=lambda t: (int(t["count"]), float(t["frequency_pct"])))
    highest_fit = max(
        themes,
        key=lambda t: (int(t["fit_score"]), t["reliability"] == "reliable", int(t["count"])),
    )
    out_scope_candidates = [t for t in themes if int(t["fit_score"]) == 1] or themes
    important_out_of_scope = max(out_scope_candidates, key=lambda t: int(t["count"]))

    return {
        "most_frequent": {
            "theme_id": most_freq["theme_id"],
            "label": THEME_DISPLAY_LABELS.get(most_freq["theme_id"], most_freq["theme_name"]),
            "count": int(most_freq["count"]),
            "frequency_pct": float(most_freq["frequency_pct"]),
        },
        "highest_fit": {
            "theme_id": highest_fit["theme_id"],
            "label": THEME_DISPLAY_LABELS.get(highest_fit["theme_id"], highest_fit["theme_name"]),
            "fit_score": int(highest_fit["fit_score"]),
            "count": int(highest_fit["count"]),
            "frequency_pct": float(highest_fit["frequency_pct"]),
            "reason": cb_by_id.get(highest_fit["theme_id"], {}).get(
                "fit_reason", highest_fit.get("fit_reason", "")
            ),
        },
        "out_of_scope": {
            "theme_id": important_out_of_scope["theme_id"],
            "label": THEME_DISPLAY_LABELS.get(
                important_out_of_scope["theme_id"], important_out_of_scope["theme_name"]
            ),
            "count": int(important_out_of_scope["count"]),
            "frequency_pct": float(important_out_of_scope["frequency_pct"]),
            "reason": cb_by_id.get(important_out_of_scope["theme_id"], {}).get(
                "fit_reason", important_out_of_scope.get("fit_reason", "")
            ),
        },
    }


def _build_prioritisation_table(themes: list[dict], cb_by_id: dict[str, dict]) -> tuple[pd.DataFrame, list[str]]:
    """Build the Opportunity Prioritisation table without invented weighted scores."""
    ordered = sorted(themes, key=lambda t: (-int(t["count"]), -float(t["frequency_pct"])))
    rows: list[dict] = []
    ordered_ids: list[str] = []

    for t in ordered:
        tid = t["theme_id"]
        ordered_ids.append(tid)
        fit = int(t["fit_score"])
        is_reliable = t["reliability"] == "reliable"
        cb_reason = cb_by_id.get(tid, {}).get("fit_reason", t.get("fit_reason", ""))

        if not is_reliable:
            assessment = "Needs further validation"
            reason = f"Needs further validation (<15 known booking outcomes; n={t['rebook_known_n']}). {cb_reason}"
        elif fit >= 4:
            assessment = "High product priority"
            reason = cb_reason
        elif fit == 3:
            assessment = "Moderate / partial product fit"
            reason = cb_reason
        else:
            assessment = "Out of current product scope"
            reason = cb_reason

        rows.append(
            {
                "Customer problem": THEME_DISPLAY_LABELS.get(tid, tid),
                "Frequency": f"{float(t['frequency_pct']):.1f}%",
                "Customer evidence": f"{int(t['count']):,} records (rebook n={int(t['rebook_known_n'])})",
                "Product fit": f"Fit {fit} / 5",
                "Priority assessment": assessment,
                "Reason for prioritisation": reason,
            }
        )

    return pd.DataFrame(rows), ordered_ids


@st.cache_data
def _load_relevant_extractions(path_str: str = str(EXTRACTIONS_PATH)) -> pd.DataFrame:
    """Load extractions.csv filtered to relevant == 'yes'."""
    df = pd.read_csv(path_str, dtype=str, keep_default_na=False)
    rel = df[df["relevant"].str.strip() == "yes"].copy()
    rel["theme_list"] = rel["theme_ids"].apply(_parse_theme_ids)
    return rel


def _derive_sentiment(booking_quality: str, rating: str) -> str:
    """Derive Negative/Neutral/Positive deterministically from booking_quality + rating."""
    bq = booking_quality.strip().lower()
    if bq == "problem":
        return "Negative"
    if bq == "fine":
        return "Positive"
    r = rating.strip()
    if r in {"1", "2"}:
        return "Negative"
    if r in {"4", "5"}:
        return "Positive"
    return "Neutral"


def _format_rating_display(rating: str) -> str:
    r = rating.strip()
    if r in {"1", "2", "3", "4", "5"}:
        return f"{r} star" if r == "1" else f"{r} stars"
    return "N/A"


@st.cache_data
def _load_explorer_records(
    ext_path_str: str = str(EXTRACTIONS_PATH),
    clean_path_str: str = str(CLEAN_RECORDS_PATH),
) -> pd.DataFrame:
    """Join deduplicated relevant extractions with clean_records for Feedback Explorer."""
    ext = pd.read_csv(ext_path_str, dtype=str, keep_default_na=False)
    ext = ext[ext["relevant"].str.strip() == "yes"].drop_duplicates(subset=["id"]).copy()

    clean = pd.read_csv(clean_path_str, dtype=str, keep_default_na=False)
    clean = clean.drop_duplicates(subset=["id"])[["id", "date", "rating", "original_text", "text"]]

    merged = ext.merge(clean, on="id", how="left")
    merged["date"] = merged["date"].fillna("").str.strip()
    merged["rating"] = merged["rating"].fillna("").str.strip()
    merged["original_feedback"] = merged.apply(
        lambda r: (r["original_text"] or r["text"] or "").strip(), axis=1
    )
    merged["source_label"] = merged["source"].apply(
        lambda s: SOURCE_DISPLAY_LABELS.get(s, s or "N/A")
    )
    merged["theme_list"] = merged["theme_ids"].apply(_parse_theme_ids)
    merged["theme_display"] = merged["theme_list"].apply(
        lambda lst: ", ".join(THEME_DISPLAY_LABELS.get(tid, tid) for tid in lst) if lst else "N/A"
    )
    merged["primary_theme"] = merged["theme_list"].apply(
        lambda lst: THEME_DISPLAY_LABELS.get(lst[0], lst[0]) if lst else "zzz_None"
    )
    merged["sentiment"] = merged.apply(
        lambda r: _derive_sentiment(r["booking_quality"], r["rating"]), axis=1
    )
    merged["rating_display"] = merged["rating"].apply(_format_rating_display)
    merged["rating_num"] = pd.to_numeric(merged["rating"], errors="coerce")
    merged["date_dt"] = pd.to_datetime(merged["date"], errors="coerce")
    merged["year_month"] = merged["date_dt"].dt.strftime("%Y-%m").fillna("")
    return merged


def _highlight_terms(raw_text: str, query: str) -> str:
    """Escape HTML and highlight matching search tokens with <mark>."""
    escaped = html.escape(raw_text)
    tokens = [t for t in re.split(r"\s+", query.strip()) if len(t) >= 2]
    if not tokens:
        return escaped
    pattern = re.compile("(" + "|".join(re.escape(t) for t in sorted(set(tokens), key=len, reverse=True)) + ")", re.IGNORECASE)
    return pattern.sub(r'<mark class="uc-hl">\1</mark>', escaped)


def filter_and_sort_explorer(
    df: pd.DataFrame,
    search_query: str = "",
    source_filter: str = "All sources",
    theme_filter: str = "All themes",
    sentiment_filter: str = "All sentiment",
    date_mode: str = "All dates",
    date_range: tuple | None = None,
    month_year: str = "",
    rating_filter: str = "All ratings",
    sort_by: str = "Newest first",
) -> pd.DataFrame:
    """Apply all Feedback Explorer filters and sorting deterministically."""
    out = df.copy()

    if search_query.strip():
        q = search_query.strip().lower()
        search_blob = (
            out["original_feedback"].str.lower()
            + " "
            + out["id"].str.lower()
            + " "
            + out["reason_stated"].str.lower()
            + " "
            + out["next_need_mentioned"].str.lower()
            + " "
            + out["category"].str.lower()
        )
        out = out[search_blob.str.contains(re.escape(q), na=False)]

    if source_filter != "All sources":
        out = out[out["source_label"] == source_filter]

    if theme_filter != "All themes":
        target_tid = next(
            (tid for tid, lbl in THEME_DISPLAY_LABELS.items() if lbl == theme_filter),
            theme_filter,
        )
        out = out[out["theme_list"].apply(lambda lst: target_tid in lst)]

    if sentiment_filter != "All sentiment":
        out = out[out["sentiment"] == sentiment_filter]

    if date_mode == "Custom date range" and date_range and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        out = out[out["date_dt"].notna() & (out["date_dt"] >= start_d) & (out["date_dt"] <= end_d)]
    elif date_mode == "Month and year" and month_year:
        out = out[out["year_month"] == month_year]

    if rating_filter != "All ratings":
        out = out[out["rating_display"] == rating_filter]

    if sort_by == "Newest first":
        out = out.sort_values(by=["date_dt", "id"], ascending=[False, True], na_position="last")
    elif sort_by == "Oldest first":
        out = out.sort_values(by=["date_dt", "id"], ascending=[True, True], na_position="last")
    elif sort_by == "Source A–Z":
        out = out.sort_values(by=["source_label", "date_dt"], ascending=[True, False], na_position="last")
    elif sort_by == "Theme A–Z":
        out = out.sort_values(by=["primary_theme", "date_dt"], ascending=[True, False], na_position="last")
    elif sort_by == "Rating highest first":
        out = out.sort_values(by=["rating_num", "date_dt"], ascending=[False, False], na_position="last")
    elif sort_by == "Rating lowest first":
        out = out.sort_values(by=["rating_num", "date_dt"], ascending=[True, False], na_position="last")
    elif sort_by == "Record ID":
        out = out.sort_values(by=["id"], ascending=[True])

    return out


def theme_frequency(theme_id: str, df: pd.DataFrame) -> dict:
    """Return count and % of relevant records tagged with theme_id."""
    total = len(df)
    count = int(df["theme_list"].apply(lambda lst: theme_id in lst).sum())
    pct = round(count / total * 100, 2) if total else 0.0
    return {"theme_id": theme_id, "count": count, "total_relevant": total, "pct": pct}


def theme_vs_rebook(theme_id: str, df: pd.DataFrame) -> dict:
    """Among records with theme_id and rebook_status != 'unknown', return % did_not_rebook and n."""
    sub = df[df["theme_list"].apply(lambda lst: theme_id in lst)]
    known = sub[sub["rebook_status"].str.strip().isin(["rebooked", "did_not_rebook"])]
    n = int(len(known))
    k = int((known["rebook_status"].str.strip() == "did_not_rebook").sum())
    pct = round(k / n * 100, 1) if n else 0.0
    return {"theme_id": theme_id, "did_not_rebook_k": k, "known_n": n, "pct_did_not_rebook": pct}


def booking_quality_breakdown(source: str | None = None, df: pd.DataFrame | None = None) -> dict:
    """Return counts and % of fine/problem/unclear/out_of_metric, optionally filtered by source."""
    if df is None:
        df = _load_relevant_extractions()
    sub = df[df["source"].str.strip() == source] if source else df
    total = int(len(sub))
    counts = sub["booking_quality"].value_counts().to_dict()
    breakdown = {}
    for key in ("fine", "problem", "unclear", "out_of_metric"):
        cnt = int(counts.get(key, 0))
        breakdown[key] = {"count": cnt, "pct": round(cnt / total * 100, 1) if total else 0.0}
    return {"source": source or "all sources", "total": total, "breakdown": breakdown}


def zero_theme_fine_vs_problem(df: pd.DataFrame) -> dict:
    """Return booking_quality breakdown for relevant records with zero theme_ids assigned."""
    zero = df[df["theme_list"].apply(len) == 0]
    total_zero = int(len(zero))
    counts = zero["booking_quality"].value_counts().to_dict()
    fine_cnt = int(counts.get("fine", 0))
    prob_cnt = int(counts.get("problem", 0))
    unclear_cnt = int(counts.get("unclear", 0))
    oom_cnt = int(counts.get("out_of_metric", 0))
    return {
        "total_zero_theme": total_zero,
        "fine": fine_cnt,
        "problem": prob_cnt,
        "unclear": unclear_cnt,
        "problem_plus_unclear": prob_cnt + unclear_cnt,
        "out_of_metric": oom_cnt,
    }


def diversion_signal_count(df: pd.DataFrame) -> dict:
    """Return raw count and % of relevant records showing diversion proxy (LOWER BOUND)."""
    total = int(len(df))
    count = int(df["who_turned_to"].apply(_is_diversion_proxy).sum())
    pct = round(count / total * 100, 2) if total else 0.0
    return {"lower_bound_count": count, "total_relevant": total, "pct": pct}


def category_breakdown(df: pd.DataFrame) -> dict:
    """Return counts and % per category across all relevant records."""
    total = int(len(df))
    counts = df["category"].value_counts().to_dict()
    rows = [
        {
            "Category": str(cat),
            "Count": int(cnt),
            "Share (%)": round(int(cnt) / total * 100, 1) if total else 0.0,
        }
        for cat, cnt in counts.items()
    ]
    return {"total_relevant": total, "rows": rows}


THEME_ALIASES: dict[str, tuple[str, ...]] = {
    "T1_limited_awareness": ("t1", "limited awareness", "awareness", "didn't know"),
    "T2_geographic_unavailability": ("t2", "geographic", "unavailability", "location", "city", "area"),
    "T3_pricing_perception": ("t3", "pricing", "prices", "expensive", "overcharg", "charges"),
    "T4_technician_trust": ("t4", "technician trust", "trust", "technician", "quality", "untrained"),
    "T5_turns_to_alternative": ("t5", "turns to alternative", "alternative", "competitor"),
    "T6_unresponsive_support": ("t6", "unresponsive support", "support", "customer care", "helpline"),
    "T7_app_booking_friction": ("t7", "app booking friction", "app", "booking friction", "slot", "bug"),
    "T8_professional_noshow": ("t8", "noshow", "no-show", "no show", "cancel", "didn't show"),
    "T9_refund_warranty_clarity": ("t9", "refund", "warranty", "guarantee"),
}

SOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "play_store": ("play_store", "play store", "playstore", "google play"),
    "app_store": ("app_store", "app store", "appstore", "ios"),
    "kaggle_reviews": ("kaggle_reviews", "kaggle"),
    "reddit": ("reddit",),
}

EXAMPLE_QUESTIONS: list[str] = [
    "How often does T4_technician_trust appear?",
    "What is the did_not_rebook rate for T3_pricing_perception?",
    "What is the booking quality breakdown for play_store?",
    "How many zero-theme records are fine vs problem or unclear?",
    "How many records show a diversion signal (local/family/DIY)?",
    "What is the breakdown by service category?",
]


def _extract_theme_id(query_low: str, codebook: list[dict]) -> str | None:
    for t in codebook:
        tid = t["theme_id"]
        tname = (t.get("name") or t.get("theme_name") or "").lower()
        if tid.lower() in query_low or (tname and tname in query_low):
            return tid
    for tid, aliases in THEME_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}", query_low):
                return tid
    return None


def _extract_source(query_low: str) -> str | None:
    for src, aliases in SOURCE_ALIASES.items():
        for alias in aliases:
            if alias in query_low:
                return src
    return None


def answer_question(
    question: str, codebook: list[dict], df: pd.DataFrame
) -> tuple[str, pd.DataFrame | None, bool]:
    """Route a question to one of the 6 fixed query functions and build a factual answer."""
    q = question.strip().lower()
    if not q:
        return "", None, False

    theme_id = _extract_theme_id(q, codebook)
    source = _extract_source(q)

    if any(kw in q for kw in ("zero theme", "zero-theme", "no theme", "untagged", "0 theme")):
        res = zero_theme_fine_vs_problem(df)
        msg = (
            f"Among **{res['total_zero_theme']:,}** relevant records with zero themes assigned: "
            f"**{res['fine']:,}** are `fine`, **{res['problem_plus_unclear']:,}** are `problem` or `unclear` "
            f"(**{res['problem']:,}** `problem` + **{res['unclear']:,}** `unclear`), "
            f"and **{res['out_of_metric']:,}** are `out_of_metric`."
        )
        tbl = pd.DataFrame(
            [
                {"booking_quality": "fine", "Count": res["fine"]},
                {"booking_quality": "problem", "Count": res["problem"]},
                {"booking_quality": "unclear", "Count": res["unclear"]},
                {"booking_quality": "out_of_metric", "Count": res["out_of_metric"]},
            ]
        )
        return msg, tbl, True

    if any(kw in q for kw in ("diversion", "local", "neighbour", "neighbor", "family", "whatsapp", "diy", "who_turned_to", "lower bound")):
        res = diversion_signal_count(df)
        msg = (
            f"**LOWER BOUND:** **{res['lower_bound_count']:,}** of **{res['total_relevant']:,}** "
            f"relevant records (**{res['pct']}%**) explicitly mention turning to a local provider, "
            f"neighbour/family, WhatsApp/community group, or DIY. This is strictly a lower bound, "
            f"not a true diversion rate."
        )
        return msg, None, True

    if any(kw in q for kw in ("rebook", "did_not_rebook", "repeat", "retention", "churn")) and theme_id:
        res = theme_vs_rebook(theme_id, df)
        reliability_note = "" if res["known_n"] >= 15 else " (unreliable — fewer than 15 known rebook records)"
        msg = (
            f"For `{res['theme_id']}`: among **{res['known_n']:,}** records with a known `rebook_status` "
            f"(`rebook_status != 'unknown'`), **{res['did_not_rebook_k']:,}** (**{res['pct_did_not_rebook']}%**) "
            f"did not rebook{reliability_note}."
        )
        return msg, None, True

    if theme_id and any(kw in q for kw in ("often", "freq", "frequency", "how many", "count", "share", "%", "appear", "common")):
        res = theme_frequency(theme_id, df)
        msg = (
            f"`{res['theme_id']}` appears in **{res['count']:,}** of **{res['total_relevant']:,}** "
            f"relevant records (**{res['pct']}%**)."
        )
        return msg, None, True

    if any(kw in q for kw in ("booking quality", "booking_quality", "fine", "problem", "complaint", "source")) or source:
        res = booking_quality_breakdown(source=source, df=df)
        b = res["breakdown"]
        msg = (
            f"Booking quality for **{res['source']}** (n = **{res['total']:,}** relevant records): "
            f"**{b['fine']['count']:,}** `fine` ({b['fine']['pct']}%), "
            f"**{b['problem']['count']:,}** `problem` ({b['problem']['pct']}%), "
            f"**{b['unclear']['count']:,}** `unclear` ({b['unclear']['pct']}%), "
            f"**{b['out_of_metric']['count']:,}** `out_of_metric` ({b['out_of_metric']['pct']}%)."
        )
        tbl = pd.DataFrame(
            [{"booking_quality": k, "Count": v["count"], "Share (%)": v["pct"]} for k, v in b.items()]
        )
        return msg, tbl, True

    if any(kw in q for kw in ("category", "categories", "service type", "services")):
        res = category_breakdown(df)
        top3 = ", ".join(f"`{r['Category']}` ({r['Count']:,}, {r['Share (%)']}%)" for r in res["rows"][:3])
        msg = (
            f"Category breakdown across **{res['total_relevant']:,}** relevant records "
            f"(top 3: {top3}):"
        )
        return msg, pd.DataFrame(res["rows"]), True

    if theme_id:
        res = theme_frequency(theme_id, df)
        msg = (
            f"`{res['theme_id']}` appears in **{res['count']:,}** of **{res['total_relevant']:,}** "
            f"relevant records (**{res['pct']}%**)."
        )
        return msg, None, True

    return (
        "This question isn't covered by the 6 built-in queries. Try one of the example buttons above.",
        None,
        False,
    )


def _render_count_tiles(tiles: list[tuple[str, str]]) -> None:
    """Render editorial count tiles with large serif numbers and small grey captions."""
    cols = st.columns(len(tiles))
    for col, (val, cap) in zip(cols, tiles):
        with col:
            st.markdown(
                f'<div class="uc-evidence-card">'
                f'<div class="uc-how-serif" style="font-size:1.7rem;">{html.escape(val)}</div>'
                f'<div style="font-size:0.82rem; color:#6B7280;">{html.escape(cap)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_teal_bars(items: list[tuple[str, int, str]]) -> None:
    """Render horizontal teal bars on a light grey track with right-aligned numbers."""
    max_val = max((v for _, v, _ in items), default=1) or 1
    rows_html = []
    for label, val, display_txt in items:
        pct = round(val / max_val * 100, 1) if max_val else 0.0
        rows_html.append(
            f'<div class="uc-bar-row">'
            f'  <span class="uc-bar-label">{html.escape(label)}</span>'
            f'  <div class="uc-bar-track"><div class="uc-bar-fill" style="width:{pct}%;"></div></div>'
            f'  <span class="uc-bar-val">{html.escape(display_txt)}</span>'
            f'</div>'
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def _render_stage_evidence(step: int, ev: dict, mismatches: list[dict]) -> None:
    """Render real stage evidence for the selected How It Works step."""
    if step == 1:
        _render_count_tiles([(f"{ev.get('raw_total', 0):,}", "Total raw posts collected")])
        by_src = ev.get("by_source", {})
        if by_src:
            st.markdown("**Posts collected by source**")
            _render_teal_bars(
                [(SOURCE_DISPLAY_LABELS.get(k, k), int(v), f"{int(v):,}") for k, v in by_src.items()]
            )
    elif step == 2:
        _render_count_tiles(
            [
                (f"{ev.get('total_rows', 0):,}", "Total reviewed"),
                (f"{ev.get('usable_count', 0):,}", "All records marked usable"),
                (f"{ev.get('excluded_count', 0):,}", "Excluded (tagged, not deleted)"),
            ]
        )
        excl = ev.get("by_exclusion_reason", {})
        excl_items = [(k, int(v), f"{int(v):,}") for k, v in excl.items() if k != "none"]
        if excl_items:
            st.markdown("**Exclusions by reason**")
            _render_teal_bars(excl_items)
        by_src = ev.get("by_source", {})
        if by_src:
            src_rows = [
                {
                    "Source": SOURCE_DISPLAY_LABELS.get(k, k),
                    "Before": v.get("before", 0),
                    "Usable": v.get("after", 0),
                    "Excluded": v.get("excluded", 0),
                }
                for k, v in by_src.items()
            ]
            st.dataframe(pd.DataFrame(src_rows), width="stretch", hide_index=True)
        for mm in mismatches:
            if "usable_count" in mm:
                st.info(f"Count note: {mm['description']}")
    elif step == 3:
        sample_sz = ev.get("sample_size", "Not yet measured")
        cand_cnt = ev.get("candidate_count", 0)
        _render_count_tiles(
            [
                (f"{sample_sz:,}" if isinstance(sample_sz, int) else str(sample_sz), "Stratified sample posts"),
                (f"{cand_cnt}", "Merged candidate themes"),
            ]
        )
        s_by_src = ev.get("sample_by_source", {})
        if s_by_src:
            st.markdown("**Stratified sample by source**")
            _render_teal_bars(
                [(SOURCE_DISPLAY_LABELS.get(k, k), int(v), f"{int(v):,}") for k, v in s_by_src.items()]
            )
        top_c = ev.get("top_candidates", [])
        if top_c:
            st.markdown("**Top candidate themes proposed**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Candidate theme": c["theme_name"],
                            "Journey node": c["node"],
                            "Proposals": c["proposal_count"],
                        }
                        for c in top_c
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
    elif step == 4:
        themes_cb = ev.get("themes", [])
        _render_count_tiles([(f"{ev.get('theme_count', len(themes_cb))}", "Frozen codebook themes")])
        if themes_cb:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Theme ID": t["theme_id"],
                            "Theme": t["name"],
                            "Node": t["node"],
                            "Fit": t["fit_score"],
                            "Definition": t["definition"],
                        }
                        for t in themes_cb
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
    elif step == 5:
        splits = ev.get("splits", {})
        test_s = splits.get("test", {})
        dev_s = splits.get("dev", {})
        test_n = test_s.get("n", 0)
        dev_n = dev_s.get("n", 0)
        _render_count_tiles(
            [
                (f"n={test_n}", "Test split (the real evaluation)"),
                (f"n={dev_n}", "Dev split (tuning context)"),
            ]
        )
        test_f = test_s.get("fields", {})
        dev_f = dev_s.get("fields", {})

        def _fmt_field(fields_dict: dict, key: str, count_key: str = "agree", total_key: str = "total", pct_key: str = "pct") -> str:
            st_f = fields_dict.get(key, {})
            if not st_f:
                return "Not yet measured"
            return f"{st_f.get(count_key, 0)}/{st_f.get(total_key, 0)} ({st_f.get(pct_key, 0.0):.1f}%)"

        gs_rows = []
        for f_name in ("relevant", "category", "booking_quality", "rebook_status", "severity"):
            gs_rows.append(
                {
                    "Field": f_name,
                    f"Test — the real evaluation (n={test_n})": _fmt_field(test_f, f_name),
                    f"Dev — tuning context (n={dev_n})": _fmt_field(dev_f, f_name),
                }
            )
        gs_rows.append(
            {
                "Field": "theme_ids (exact match)",
                f"Test — the real evaluation (n={test_n})": _fmt_field(test_f, "theme_ids_exact"),
                f"Dev — tuning context (n={dev_n})": _fmt_field(dev_f, "theme_ids_exact"),
            }
        )
        gs_rows.append(
            {
                "Field": "theme_ids (partial overlap, non-empty)",
                f"Test — the real evaluation (n={test_n})": _fmt_field(
                    test_f, "theme_ids_partial_overlap", "at_least_one_in_common_non_empty", "non_empty_total", "pct_non_empty"
                ),
                f"Dev — tuning context (n={dev_n})": _fmt_field(
                    dev_f, "theme_ids_partial_overlap", "at_least_one_in_common_non_empty", "non_empty_total", "pct_non_empty"
                ),
            }
        )
        st.dataframe(pd.DataFrame(gs_rows), width="stretch", hide_index=True)
        for mm in mismatches:
            if "excluded_instahelp" in mm:
                st.info(f"Count note: {mm['description']}")
    elif step == 6:
        _render_count_tiles(
            [
                (f"{ev.get('total_extracted', 0):,}", "All records marked usable (extracted)"),
                (f"{ev.get('relevant_yes', 0):,}", "Marked relevant='yes'"),
                (f"{ev.get('errors_remaining', 0)}", "Remaining API errors"),
            ]
        )
        models = ev.get("models", {})
        pvs = ev.get("prompt_versions", {})
        st.markdown(
            f'<div class="uc-evidence-card">'
            f'<strong>Model(s):</strong> {html.escape(", ".join(f"{k} ({v:,})" for k, v in models.items()) or "Not yet measured")}<br>'
            f'<strong>Prompt version(s):</strong> {html.escape(", ".join(f"{k} ({v:,})" for k, v in pvs.items()) or "Not yet measured")}'
            f'</div>',
            unsafe_allow_html=True,
        )
        for mm in mismatches:
            if "usable_count" in mm:
                st.info(f"Count note: {mm['description']}")
    elif step == 7:
        qv = ev.get("quote_verified_overall", {})
        qv_false = ev.get("quote_verified_false_breakdown", {})
        vf = ev.get("validation_failures", {})
        _render_count_tiles(
            [
                (f"{qv.get('true_pct', 0.0):.1f}%", f"Quotes verified ({qv.get('true_count', 0):,}/{qv.get('total', 0):,})"),
                (f"{qv_false.get('actual_quote_failed', 0)}", "Actual quotes failed check"),
                (f"{vf.get('total_failures_fired', 0)}", "Validation flags fired"),
            ]
        )
        by_cat = vf.get("by_category", {})
        if by_cat:
            st.markdown("**Validation flags by type**")
            _render_teal_bars([(k, int(v), f"{int(v):,}") for k, v in by_cat.items()])

        pass_ex = ev.get("pass_example")
        if pass_ex:
            raw_txt = pass_ex["text"]
            q_txt = pass_ex["quote"]
            esc_txt = html.escape(raw_txt)
            esc_q = html.escape(q_txt)
            highlighted = re.sub(
                re.escape(esc_q),
                lambda m: f'<span class="uc-hl-green">{m.group(0)}</span>',
                esc_txt,
                count=1,
                flags=re.IGNORECASE,
            )
            src_lbl = SOURCE_DISPLAY_LABELS.get(pass_ex["source"], pass_ex["source"])
            st.markdown(
                f'<div class="uc-evidence-card">'
                f'<div style="font-size:0.8rem; color:#6B7280; margin-bottom:0.4rem;">'
                f'{html.escape(src_lbl)} review, text as stored · ID: {html.escape(pass_ex["id"])}</div>'
                f'<div>{highlighted}</div>'
                f'<div style="color:#0F766E; font-weight:600; margin-top:0.5rem;">'
                f'✓ Quote found word for word. Label kept.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        fail_ex = ev.get("fail_example")
        if fail_ex:
            src_lbl = SOURCE_DISPLAY_LABELS.get(fail_ex["source"], fail_ex["source"])
            st.markdown(
                f'<div class="uc-evidence-card">'
                f'<div style="font-size:0.8rem; color:#64748B; margin-bottom:0.4rem;">'
                f'Failed verification example · {html.escape(src_lbl)} · ID: {html.escape(fail_ex["id"])}</div>'
                f'<div>{html.escape(fail_ex["text"])}</div>'
                f'<div style="margin-top:0.45rem; font-size:0.9rem;"><strong>Extracted quote:</strong> {html.escape(fail_ex["quote"])}</div>'
                f'<div style="color:#DC2626; font-weight:600; margin-top:0.4rem;">'
                f'✕ Quote not matched word for word (flagged for review).</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    elif step == 8:
        known_n = int(ev.get("known_outcome_n", 0))
        dnr_k = int(ev.get("non_rebook_count", 0))
        dnr_pct = float(ev.get("non_rebook_share_pct", 0.0))
        total_rel = int(ev.get("total_relevant_yes", 0))
        div = ev.get("diversion_lower_bound", {})
        _render_count_tiles(
            [
                (f"{known_n:,} / {total_rel:,}", "Records with a known outcome"),
                (f"{dnr_pct:.1f}%", f"Non-rebook posts ({dnr_k:,}/{known_n:,})"),
                (f"{div.get('raw_count', 0):,}", "Diversion mentions (lower bound)"),
            ]
        )
        st.markdown(
            '<div class="uc-evidence-card">'
            '<strong>Important:</strong> This is not Urban Company\'s real repeat rate.'
            '</div>',
            unsafe_allow_html=True,
        )
        bq = ev.get("booking_quality_overall", {})
        if bq:
            st.markdown("**Post tone across all relevant records**")
            plain_map = [
                ("fine", "Bookings that went fine", "booking_quality == 'fine'"),
                ("problem", "Bookings with a problem", "booking_quality == 'problem'"),
                ("unclear", "Unclear bookings", "booking_quality == 'unclear'"),
                ("out_of_metric", "Out of metric", "booking_quality == 'out_of_metric'"),
            ]
            bar_items = []
            for raw_k, plain_lbl, hover_raw in plain_map:
                cnt = int(bq.get(raw_k, {}).get("count", 0))
                bar_items.append((plain_lbl, cnt, f"{cnt:,}"))
            _render_teal_bars(bar_items)
            st.markdown(
                f'<span title="Raw fields: rebook_status, booking_quality, who_turned_to" '
                f'style="font-size:0.82rem; color:#6B7280; text-decoration:underline dotted; cursor:help;">'
                f'Hover for raw field names</span>',
                unsafe_allow_html=True,
            )
    elif step == 9:
        opp_themes = ev.get("themes", [])
        rel_cnt = sum(1 for t in opp_themes if t.get("reliability") == "reliable")
        sens = ev.get("sensitivity_check", {})
        _render_count_tiles(
            [
                (f"{rel_cnt} / {len(opp_themes)}", "Themes with reliable outcome n (≥15)"),
                ("Unchanged" if not sens.get("top2_changed") else "Changed", "Equal-weight 1×1×1 top-2 check"),
            ]
        )
        if opp_themes:
            st.markdown("**Theme frequency across relevant posts**")
            _render_teal_bars(
                [
                    (
                        THEME_DISPLAY_LABELS.get(t["theme_id"], t["theme_id"]).split(" — ")[0],
                        int(t["count"]),
                        f"{t['frequency_pct']:.1f}% ({t['count']})",
                    )
                    for t in sorted(opp_themes, key=lambda x: -int(x["count"]))
                ]
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Theme": THEME_DISPLAY_LABELS.get(t["theme_id"], t["theme_id"]),
                            "Count": t["count"],
                            "Freq (%)": f"{t['frequency_pct']:.1f}%",
                            "Severity": f"{t['severity_mean']:.2f}",
                            "Fit": t["fit_score"],
                            "Status": t["reliability"],
                        }
                        for t in sorted(opp_themes, key=lambda x: -int(x["count"]))
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.markdown(
            f'<div class="uc-evidence-card"><strong>Stage summary:</strong> '
            f'Step {step} evidence ready in pipeline_summary.json.</div>',
            unsafe_allow_html=True,
        )


SEGMENT_DIMENSIONS: list[tuple[str, str]] = [
    ("Service category", "category"),
    ("City", "city"),
    ("Household composition", "household_composition"),
    ("Housing status", "housing_status"),
    ("Discovery channel", "discovery_channel"),
]

BQ_STACK_COLORS: dict[str, tuple[str, str]] = {
    "fine": ("Fine", "#15803D"),
    "problem": ("Problem", "#DC2626"),
    "unclear": ("Unclear", "#94A3B8"),
    "out_of_metric": ("Out of metric", "#0F766E"),
}


def _compute_dimension_stats(
    rel_df: pd.DataFrame, dim_col: str, tbc_by_cat: dict[str, dict]
) -> dict:
    """Compute real coverage, summary cards, and stacked counts for one segment dimension."""
    total = len(rel_df)
    vals = rel_df[dim_col].str.strip().replace("", "not_stated")
    not_stated_mask = vals == "not_stated"
    not_stated_n = int(not_stated_mask.sum())
    stated_n = total - not_stated_n
    coverage_pct = round(stated_n / total * 100, 1) if total else 0.0
    not_stated_pct = round(not_stated_n / total * 100, 1) if total else 0.0

    counts = vals.value_counts()
    stated_vals = [v for v in counts.index if v != "not_stated"]

    def _row_stats(raw_val: str) -> dict:
        sub = rel_df[vals == raw_val]
        n = int(len(sub))
        bq_c = sub["booking_quality"].str.strip().value_counts().to_dict()
        prob_n = int(bq_c.get("problem", 0))
        fine_n = int(bq_c.get("fine", 0))
        unclear_n = int(bq_c.get("unclear", 0))
        oom_n = int(bq_c.get("out_of_metric", 0))

        top_theme = "insufficient data"
        if dim_col == "category" and raw_val in tbc_by_cat:
            t_list = tbc_by_cat[raw_val].get("top_themes", [])
            if t_list:
                tid = t_list[0]["theme_id"]
                top_theme = f"{tid.split('_')[0]} ({t_list[0]['pct']:.0f}%)"

        return {
            "raw_value": raw_val,
            "display_name": "Not stated" if raw_val == "not_stated" else raw_val,
            "count": n,
            "pct_of_sample": round(n / total * 100, 1) if total else 0.0,
            "problem_n": prob_n,
            "problem_pct": round(prob_n / n * 100, 1) if n else 0.0,
            "fine_n": fine_n,
            "fine_pct": round(fine_n / n * 100, 1) if n else 0.0,
            "unclear_n": unclear_n,
            "out_of_metric_n": oom_n,
            "top_theme": top_theme,
        }

    # Summary cards: top 3 stated values + Not stated (4 cards)
    card_values = stated_vals[:3] + (["not_stated"] if not_stated_n > 0 else [])
    cards = [_row_stats(v) for v in card_values]

    # Chart values: top 10 values overall by count descending (includes Not stated naturally)
    chart_raw_vals = list(counts.index[:10])
    chart_rows = [_row_stats(v) for v in chart_raw_vals]

    # Stated rows with n >= 15 for reliable comparative observations
    stated_all_stats = [_row_stats(v) for v in stated_vals]

    return {
        "dim_col": dim_col,
        "total": total,
        "stated_n": stated_n,
        "coverage_pct": coverage_pct,
        "not_stated_n": not_stated_n,
        "not_stated_pct": not_stated_pct,
        "cards": cards,
        "chart_rows": chart_rows,
        "stated_all_stats": stated_all_stats,
        "default_filter_val": stated_vals[0] if stated_vals else "not_stated",
    }


def _build_segment_stacked_chart(chart_rows: list[dict]) -> go.Figure:
    """Stacked bar chart of segment values by booking_quality, sorted descending by count."""
    x_labels = [r["display_name"] for r in chart_rows]
    raw_vals = [r["raw_value"] for r in chart_rows]

    fig = go.Figure()
    for bq_key, (bq_label, color_hex) in BQ_STACK_COLORS.items():
        y_vals = [r[f"{bq_key}_n"] for r in chart_rows]
        fig.add_trace(
            go.Bar(
                name=bq_label,
                x=x_labels,
                y=y_vals,
                marker_color=color_hex,
                customdata=raw_vals,
                hovertemplate=f"<b>%{{x}}</b><br>{bq_label}: %{{y:,}}<extra></extra>",
            )
        )

    _apply_uc_chart_layout(
        fig,
        barmode="stack",
        margin=dict(l=15, r=15, t=25, b=40),
        height=390,
        xaxis=dict(title="", tickangle=-25),
        yaxis=dict(title="Relevant records (n)", gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, title_text=""),
        clickmode="event+select",
    )
    return fig


def _build_segment_observations(stats: dict, dim_label: str) -> list[str]:
    """Generate 2-4 code-driven bullet observations from real segment counts."""
    bullets: list[str] = []
    stated = stats["stated_all_stats"]
    reliable_stated = [s for s in stated if s["count"] >= 15]

    if reliable_stated:
        by_prob = sorted(reliable_stated, key=lambda x: -x["problem_pct"])
        if len(by_prob) >= 2:
            top1, top2 = by_prob[0], by_prob[1]
            bullets.append(
                f"**{top1['display_name']}** and **{top2['display_name']}** have the highest problem rates "
                f"(**{top1['problem_pct']:.0f}%** and **{top2['problem_pct']:.0f}%**, n={top1['count']} and n={top2['count']})."
            )
        low1 = by_prob[-1]
        bullets.append(
            f"**{low1['display_name']}** has the lowest problem rate among stated segments "
            f"(**{low1['problem_pct']:.0f}%** problem, **{low1['fine_pct']:.0f}%** fine, n={low1['count']})."
        )
        largest = max(reliable_stated, key=lambda x: x["count"])
        bullets.append(
            f"The most frequently mentioned stated value is **{largest['display_name']}** "
            f"(**{largest['count']:,}** records, **{largest['pct_of_sample']:.1f}%** of relevant feedback)."
        )
    else:
        bullets.append(
            f"Only **{stats['stated_n']:,}** of **{stats['total']:,}** relevant records "
            f"(**{stats['coverage_pct']:.1f}%**) mention a {dim_label.lower()}."
        )
        if stated:
            top_items = ", ".join(f"**{s['display_name']}** (n={s['count']})" for s in stated[:3])
            bullets.append(f"Most frequent stated values: {top_items}.")
        bullets.append(
            "No individual stated value reaches `n ≥ 15`, so comparative problem rates across values are not statistically reliable."
        )

    return bullets


def _compute_theme_analysis(
    rel_df: pd.DataFrame, codebook_themes: list[dict], opp_themes: list[dict]
) -> list[dict]:
    """Compute per-theme stats dynamically from codebook.json, extractions.csv, and opportunity_scores.json."""
    total_rel = len(rel_df)
    total_sources = int(rel_df["source"].nunique()) if total_rel else 0
    opp_by_id = {t["theme_id"]: t for t in opp_themes}
    sources_order = ("play_store", "app_store", "reddit", "kaggle_reviews")

    stats: list[dict] = []
    for cb_t in codebook_themes:
        tid = cb_t["theme_id"]
        short_id = tid.split("_")[0]
        name = cb_t.get("name") or cb_t.get("theme_name") or tid
        fit_score = int(cb_t.get("fit_score", 0))
        fit_reason = cb_t.get("fit_reason", "")

        sub = rel_df[rel_df["theme_list"].apply(lambda lst, target=tid: target in lst)]
        count = int(len(sub))
        share_pct = round(count / total_rel * 100, 1) if total_rel else 0.0

        bq_counts = sub["booking_quality"].str.strip().value_counts().to_dict()
        prob_n = int(bq_counts.get("problem", 0))
        fine_n = int(bq_counts.get("fine", 0))
        prob_pct = round(prob_n / count * 100, 1) if count else 0.0
        fine_pct = round(fine_n / count * 100, 1) if count else 0.0
        most_common_bq = (
            sub["booking_quality"].str.strip().value_counts().index[0]
            if count > 0
            else "N/A"
        )

        src_vc = sub["source"].str.strip().value_counts().to_dict()
        src_counts = {s: int(src_vc.get(s, 0)) for s in sources_order}
        src_diversity = sum(1 for v in src_counts.values() if v > 0)

        opp_entry = opp_by_id.get(tid, {})
        opp_score = float(opp_entry.get("opportunity", 0.0))

        stats.append(
            {
                "theme_id": tid,
                "short_id": short_id,
                "name": name,
                "display_label": f"{short_id} — {name}",
                "fit_score": fit_score,
                "fit_reason": fit_reason,
                "count": count,
                "share_pct": share_pct,
                "problem_n": prob_n,
                "fine_n": fine_n,
                "problem_pct": prob_pct,
                "fine_pct": fine_pct,
                "most_common_bq": most_common_bq,
                "source_counts": src_counts,
                "source_diversity": src_diversity,
                "total_sources": total_sources,
                "opportunity": opp_score,
            }
        )

    stats.sort(key=lambda x: (-x["count"], x["theme_id"]))
    return stats


def _build_theme_analysis_chart(theme_stats: list[dict], mode: str) -> go.Figure:
    """Horizontal bar chart of all 9 themes sorted by count descending, toggling Frequency vs Problem rate."""
    ordered = list(reversed(theme_stats))  # highest count at top
    labels = [t["display_label"] for t in ordered]
    tids = [t["theme_id"] for t in ordered]

    if mode == "Problem rate":
        x_vals = [t["problem_pct"] for t in ordered]
        text_vals = [f"  {t['problem_pct']:.1f}% (n={t['count']})" for t in ordered]
        x_title = "Problem rate (% booking_quality == 'problem' within theme)"
        x_max = 112.0
        bar_color = "#D97706"
    else:
        x_vals = [t["count"] for t in ordered]
        text_vals = [f"  {t['count']:,} ({t['share_pct']:.1f}%)" for t in ordered]
        x_title = "Relevant records (n)"
        x_max = max(x_vals, default=100) * 1.22
        bar_color = "#0F766E"

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=labels,
            orientation="h",
            marker_color=bar_color,
            text=text_vals,
            textposition="outside",
            customdata=tids,
            hovertemplate="<b>%{y}</b><br>Value: %{x}<extra></extra>",
        )
    )
    _apply_uc_chart_layout(
        fig,
        margin=dict(l=10, r=95, t=15, b=30),
        height=400,
        xaxis=dict(title=x_title, range=[0, x_max], gridcolor="#F1F5F9"),
        yaxis=dict(title=""),
        clickmode="event+select",
    )
    return fig


def _build_source_heatmap_styler(theme_stats: list[dict]):
    """Build 9x4 theme x source count table with a sequential teal shade (no red/green, no matplotlib)."""
    sources_order = ("play_store", "app_store", "reddit", "kaggle_reviews")
    col_labels = [SOURCE_DISPLAY_LABELS.get(s, s) for s in sources_order]
    rows = []
    max_cell = 1
    for t in theme_stats:
        row = {"Theme": t["display_label"]}
        for s_key, s_lbl in zip(sources_order, col_labels):
            val = int(t["source_counts"].get(s_key, 0))
            row[s_lbl] = val
            if val > max_cell:
                max_cell = val
        rows.append(row)

    df = pd.DataFrame(rows)

    def _seq_teal(val: object) -> str:
        try:
            num = int(val)
        except (TypeError, ValueError):
            return ""
        ratio = min(1.0, max(0.0, num / max_cell)) if max_cell > 0 else 0.0
        # Sequential interpolation from #F8FAFC (248, 250, 252) to #0F766E (15, 118, 110)
        r = int(round(248 + (15 - 248) * ratio))
        g = int(round(250 + (118 - 250) * ratio))
        b = int(round(252 + (110 - 252) * ratio))
        fg = "#FFFFFF" if ratio >= 0.52 else "#0F172A"
        return f"background-color: rgb({r},{g},{b}); color: {fg}; font-weight: 600;"

    return df, df.style.map(_seq_teal, subset=col_labels)


def _build_theme_comparison_table(stat_a: dict, stat_b: dict) -> pd.DataFrame:
    """Build side-by-side comparison table for Theme A and Theme B."""
    col_a = stat_a["display_label"]
    col_b = stat_b["display_label"]
    if col_a == col_b:
        col_a = f"{col_a} (A)"
        col_b = f"{col_b} (B)"
    rows = [
        {"Metric": "Records", col_a: f"{stat_a['count']:,}", col_b: f"{stat_b['count']:,}"},
        {"Metric": "Share of relevant records", col_a: f"{stat_a['share_pct']:.1f}%", col_b: f"{stat_b['share_pct']:.1f}%"},
        {"Metric": "Problem %", col_a: f"{stat_a['problem_pct']:.1f}%", col_b: f"{stat_b['problem_pct']:.1f}%"},
        {
            "Metric": "Source diversity",
            col_a: f"{stat_a['source_diversity']} of {stat_a['total_sources']}",
            col_b: f"{stat_b['source_diversity']} of {stat_b['total_sources']}",
        },
        {"Metric": "Most common booking_quality", col_a: stat_a["most_common_bq"], col_b: stat_b["most_common_bq"]},
        {
            "Metric": "Fit score",
            col_a: f"Fit {stat_a['fit_score']}/5" + (" (Out of scope)" if stat_a["fit_score"] == 1 else ""),
            col_b: f"Fit {stat_b['fit_score']}/5" + (" (Out of scope)" if stat_b["fit_score"] == 1 else ""),
        },
        {"Metric": "Opportunity score", col_a: f"{stat_a['opportunity']:.4f}", col_b: f"{stat_b['opportunity']:.4f}"},
        {
            "Metric": "View records",
            col_a: f"{stat_a['count']:,} records in Feedback Explorer",
            col_b: f"{stat_b['count']:,} records in Feedback Explorer",
        },
    ]
    return pd.DataFrame(rows)


def _build_priority_segments_table(
    tbc_categories: list[dict], opp_themes: list[dict]
) -> pd.DataFrame:
    """Re-slice opportunity_scores.json by category using each category's dominant theme."""
    opp_by_id = {t["theme_id"]: t for t in opp_themes}
    rows = []
    for c in sorted(tbc_categories, key=lambda x: -x["count"]):
        top_list = c.get("top_themes", [])
        if not top_list:
            continue
        dom = top_list[0]
        dom_tid = dom["theme_id"]
        opp_t = opp_by_id.get(dom_tid, {})
        rows.append(
            {
                "Category": c["category"],
                "Category n": c["count"],
                "Dominant theme": THEME_DISPLAY_LABELS.get(dom_tid, dom_tid),
                "Theme share in category": f"{dom['pct']:.1f}% ({dom['count']}/{c['count']})",
                "Theme Freq (overall)": f"{opp_t.get('frequency_pct', 0.0):.1f}%",
                "Theme Lift (overall)": f"{opp_t.get('lift', 0.0):.2f}",
                "Theme Severity (overall)": f"{opp_t.get('severity_mean', 0.0):.2f}",
                "Theme Fit (overall)": opp_t.get("fit_score", "—"),
                "Theme Opportunity (overall)": f"{opp_t.get('opportunity', 0.0):.4f}",
                "Theme reliability": opp_t.get("reliability", "—"),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _load_primary_research() -> dict:
    """Load independent Google Forms primary research analysis (cached, strictly separate from public engine)."""
    return primary_research.analyze_primary_research()


def _build_pr_hbar(
    rows: list[dict],
    label_key: str = "option",
    color: str = "#0F766E",
    x_title: str = "Share of respondents (%)",
    height: int = 310,
) -> go.Figure:
    """Build a clean horizontal bar chart showing % and n/denom beside each bar."""
    ordered = list(reversed(rows))
    y_labels = [str(r[label_key]) for r in ordered]
    x_vals = [float(r["pct"]) for r in ordered]
    text_vals = [f"  {r['pct']:.1f}% ({r['count']}/{r['denominator']})" for r in ordered]
    max_x = max(x_vals, default=10.0)
    x_upper = min(132.0, max(35.0, max_x * 1.42))

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=color,
            text=text_vals,
            textposition="outside",
            customdata=[[r["count"], r["denominator"]] for r in ordered],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Share: %{x:.1f}% (%{customdata[0]}/%{customdata[1]})<extra></extra>"
            ),
        )
    )
    _apply_uc_chart_layout(
        fig,
        margin=dict(l=10, r=95, t=12, b=32),
        height=height,
        xaxis=dict(title=x_title, range=[0, x_upper], gridcolor="#F1F5F9"),
        yaxis=dict(title="", automargin=True),
    )
    return fig


def _style_pr_status(val: object) -> str:
    """Colour-blind-safe pill styling for Validated / Challenged / Inconclusive."""
    s = str(val).strip()
    if s == "Validated":
        return "background-color: #ECFDF5; color: #065F46; font-weight: 700;"
    if s == "Challenged":
        return "background-color: #FFFBEB; color: #92400E; font-weight: 700;"
    if s == "Inconclusive":
        return "background-color: #F1F5F9; color: #475569; font-weight: 700;"
    return ""


def _render_primary_research_validation() -> None:
    """Render the independent Primary Research Validation section inside the Customer Segment tab."""
    st.divider()
    st.markdown('<div class="uc-how-purple">PRIMARY RESEARCH VALIDATION</div>', unsafe_allow_html=True)
    st.subheader("Primary Research Validation")
    st.caption(
        "Independent analysis of Google Forms customer survey responses "
        "(`data/primary_research/google_forms_responses.csv`). Kept strictly separate from the "
        "frozen public-text AI discovery engine — no survey rows are merged into public-text "
        "datasets or theme scores. Findings below reflect survey responses only (qualitative "
        "interviews are not yet integrated)."
    )

    pr = _load_primary_research()
    if not pr.get("available"):
        st.warning(
            "Primary research survey CSV not found at "
            "`data/primary_research/google_forms_responses.csv`."
        )
        return

    ov = pr["overview"]
    beh = pr["behaviour"]
    needs = pr["needs"]
    val_rows = pr["validation_table"]

    # ── A. Research Overview ──────────────────────────────────────────────────
    st.markdown("### A. Research Overview")
    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (
            "TOTAL SURVEY RESPONSES",
            f"{ov['total_responses']}",
            f"100% of submitted rows (n={ov['total_responses']})",
        ),
        (
            "URBAN COMPANY USERS",
            f"{ov['uc_users_n']}",
            f"{ov['uc_users_pct']:.1f}% ({ov['uc_users_n']}/{ov['total_responses']}) · existing customers",
        ),
        (
            "NEVER BOOKED UC",
            f"{ov['never_booked_n']}",
            f"{ov['never_booked_pct']:.1f}% ({ov['never_booked_n']}/{ov['total_responses']}) · separated from UC stats",
        ),
        (
            "REPEAT HISTORY (2+ BOOKINGS)",
            f"{ov['repeat_history_n']}",
            f"{round(ov['repeat_history_n'] / ov['uc_users_n'] * 100, 1):.1f}% ({ov['repeat_history_n']}/{ov['uc_users_n']} UC users)",
        ),
    ]
    for col, (lbl, val, sub) in zip((k1, k2, k3, k4), kpis):
        with col:
            st.markdown(
                f"""
                <div class="uc-kpi-card">
                    <div class="uc-kpi-label">{html.escape(lbl)}</div>
                    <div class="uc-kpi-value">{html.escape(val)}</div>
                    <div style="font-size:0.78rem; color:#64748B; margin-top:0.25rem;">
                        {html.escape(sub)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if ov["exact_duplicate_uc_rows"] > 0:
        st.caption(
            f"Data hygiene note: {ov['exact_duplicate_uc_rows']} exact duplicate submission was "
            f"detected among the {ov['uc_users_n']} Urban Company user rows (export has no "
            f"timestamps/respondent IDs). All {ov['total_responses']} submitted rows are retained "
            f"as exported; excluding the duplicate would yield n={ov['uc_users_n'] - ov['exact_duplicate_uc_rows']} "
            f"UC users and a {beh['dedup_rebooked_pct']:.1f}% ({beh['dedup_rebooked_n']}/{beh['dedup_eligible_n']}) "
            f"90-day repeat completion rate."
        )

    ov_c1, ov_c2 = st.columns(2, gap="medium")
    with ov_c1:
        with st.container(border=True):
            st.markdown(f"**Booking frequency among UC users** (n = {ov['uc_users_n']})")
            st.caption(
                f"Single-choice breakdown of total completed UC bookings. "
                f"Denominator: {ov['uc_users_n']} existing UC users ({ov['never_booked_n']} never-booked excluded)."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    ov["booking_freq"],
                    color="#0F766E",
                    x_title=f"% of UC users (n={ov['uc_users_n']})",
                    height=260,
                ),
                width="stretch",
                key="pr_booking_freq_chart",
            )
    with ov_c2:
        with st.container(border=True):
            st.markdown(f"**Services ever booked through UC** (n = {ov['uc_users_n']})")
            st.caption(
                f"Multi-select responses (shares can exceed 100%). Denominator: {ov['uc_users_n']} UC users."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    ov["services_booked"],
                    color="#0F766E",
                    x_title=f"% of UC users (n={ov['uc_users_n']})",
                    height=330,
                ),
                width="stretch",
                key="pr_services_booked_chart",
            )

    prof_c1, prof_c2 = st.columns(2, gap="medium")
    with prof_c1:
        with st.container(border=True):
            st.markdown(f"**Why respondents first chose UC** (n = {ov['uc_users_n']})")
            st.caption(f"Multi-select respondent profile. Denominator: {ov['uc_users_n']} UC users.")
            st.plotly_chart(
                _build_pr_hbar(
                    ov["first_choice"],
                    color="#0F766E",
                    x_title=f"% of UC users (n={ov['uc_users_n']})",
                    height=300,
                ),
                width="stretch",
                key="pr_first_choice_chart",
            )
    with prof_c2:
        with st.container(border=True):
            st.markdown(f"**How respondents manage household maintenance** (n = {ov['uc_users_n']})")
            st.caption(
                f"Multi-select profile. {ov['offline_habit_pct']:.1f}% ({ov['offline_habit_n']}/{ov['uc_users_n']}) "
                "use saved local providers and/or family, neighbours & WhatsApp groups."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    ov["household_mgmt"],
                    color="#64748B",
                    x_title=f"% of UC users (n={ov['uc_users_n']})",
                    height=300,
                ),
                width="stretch",
                key="pr_household_mgmt_chart",
            )

    # ── B. Customer Behaviour ─────────────────────────────────────────────────
    st.markdown("### B. Customer Behaviour")
    st.markdown(
        f"""
        <div style="background-color:#FFFBEB; border:1px solid #FDE68A; border-radius:10px;
                    padding:0.75rem 1rem; margin-bottom:1rem; font-size:0.88rem; color:#78350F;">
            <strong>90-day observation window exclusion:</strong> Of {beh['uc_users_n']} existing UC users,
            <strong>{beh['excluded_total_n']} respondents are excluded</strong> from the 90-day repeat calculation
            ({beh['excluded_not_passed_n']} where <em>"90 days have not passed yet"</em> and
            {beh['excluded_cannot_recall_n']} who answered <em>"Cannot recall"</em>).
            All 90-day repeat percentages below use the <strong>eligible cohort denominator of n = {beh['eligible_90d_n']}</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns(3)
    beh_kpis = [
        (
            "ELIGIBLE 90-DAY COHORT",
            f"{beh['eligible_90d_n']} / {beh['uc_users_n']}",
            f"{beh['excluded_total_n']} excluded ({beh['excluded_not_passed_n']} window open, {beh['excluded_cannot_recall_n']} cannot recall)",
        ),
        (
            "REBOOKED & COMPLETED (90D)",
            f"{beh['rebooked_completed_pct']:.1f}%",
            f"{beh['rebooked_completed_n']} / {beh['eligible_90d_n']} eligible UC users",
        ),
        (
            "DID NOT COMPLETE ANOTHER (90D)",
            f"{beh['did_not_complete_pct']:.1f}%",
            f"{beh['did_not_complete_n']} / {beh['eligible_90d_n']} ({beh['no_booking_90d_n']} no booking, {beh['incomplete_rebook_n']} booked but incomplete)",
        ),
    ]
    for col, (lbl, val, sub) in zip((b1, b2, b3), beh_kpis):
        with col:
            st.markdown(
                f"""
                <div class="uc-kpi-card">
                    <div class="uc-kpi-label">{html.escape(lbl)}</div>
                    <div class="uc-kpi-value">{html.escape(val)}</div>
                    <div style="font-size:0.78rem; color:#64748B; margin-top:0.25rem;">
                        {html.escape(sub)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    beh_c1, beh_c2 = st.columns(2, gap="medium")
    with beh_c1:
        with st.container(border=True):
            st.markdown(f"**90-day repeat booking breakdown** (eligible n = {beh['eligible_90d_n']})")
            st.caption(
                f"Denominator: {beh['eligible_90d_n']} UC users with completed 90-day window and known outcome."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    beh["repeat_90d_breakdown"],
                    color="#0F766E",
                    x_title=f"% of eligible 90-day cohort (n={beh['eligible_90d_n']})",
                    height=280,
                ),
                width="stretch",
                key="pr_repeat_90d_chart",
            )
    with beh_c2:
        with st.container(border=True):
            st.markdown(f"**Reference booking experience** (all UC users, n = {beh['uc_users_n']})")
            st.caption(
                f"{beh['positive_exp_all_pct']:.1f}% ({beh['positive_exp_all_n']}/{beh['uc_users_n']}) "
                "rated their reference booking 'Met' or 'Exceeded' expectations."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    beh["experience_dist"],
                    color="#15803D",
                    x_title=f"% of UC users (n={beh['uc_users_n']})",
                    height=280,
                ),
                width="stretch",
                key="pr_experience_chart",
            )

    beh_c3, beh_c4 = st.columns(2, gap="medium")
    with beh_c3:
        with st.container(border=True):
            st.markdown(f"**Experience vs 90-day outcome** (eligible n = {beh['eligible_90d_n']})")
            exp90_df = pd.DataFrame(
                [
                    {
                        "Reference booking experience": r["experience"],
                        "Eligible n": r["eligible_n"],
                        "Rebooked (completed)": r["rebooked_completed"],
                        "No booking in 90d": r["no_booking_90d"],
                        "Booked, not completed": r["booked_not_completed"],
                    }
                    for r in beh["exp_vs_90d"]
                ]
            )
            st.dataframe(exp90_df, width="stretch", hide_index=True)
            st.caption(
                f"Key observation: {beh['satisfied_no_booking_pct']:.1f}% "
                f"({beh['satisfied_no_booking_n']}/{beh['no_booking_90d_n']}) of respondents who did "
                "not book again in 90 days had rated their prior booking 'Met' or 'Exceeded' "
                "expectations. Directional only (small cell sizes; not causal)."
            )
    with beh_c4:
        with st.container(border=True):
            st.markdown(
                f"**Reasons for not booking again within 90 days** "
                f"(non-rebookers, n = {beh['non_rebook_reasons_denom']})"
            )
            st.caption(
                f"Small sample (n = {beh['non_rebook_reasons_denom']}): directional evidence only — "
                "insufficient sample size for statistical generalization. Multi-select; strictly "
                "filtered to respondents where 90 days passed without another booking (1 additional "
                "respondent who booked again but had an incomplete service selected 'Other')."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    beh["non_rebook_reasons"],
                    color="#D97706",
                    x_title=f"% of 90-day non-rebookers (n={beh['non_rebook_reasons_denom']})",
                    height=280,
                ),
                width="stretch",
                key="pr_non_rebook_reasons_chart",
            )

    # ── C. Customer Needs ─────────────────────────────────────────────────────
    st.markdown("### C. Customer Needs")
    n_c1, n_c2 = st.columns(2, gap="medium")
    with n_c1:
        with st.container(border=True):
            st.markdown(f"**Most frequently selected positive experiences** (n = {needs['uc_users_n']})")
            st.caption(
                f"Selected from 'What did you experience during or after that booking?' "
                f"(multi-select, denominator n = {needs['uc_users_n']} UC users)."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    needs["positive_experiences"],
                    color="#15803D",
                    x_title=f"% of UC users (n={needs['uc_users_n']})",
                    height=250,
                ),
                width="stretch",
                key="pr_pos_exp_chart",
            )
    with n_c2:
        with st.container(border=True):
            st.markdown(f"**Common customer-reported barriers** (n = {needs['uc_users_n']})")
            st.caption(
                f"Friction items reported during or after the reference booking "
                f"(multi-select, denominator n = {needs['uc_users_n']} UC users)."
            )
            st.plotly_chart(
                _build_pr_hbar(
                    needs["reported_barriers"],
                    color="#DC2626",
                    x_title=f"% of UC users (n={needs['uc_users_n']})",
                    height=250,
                ),
                width="stretch",
                key="pr_barriers_chart",
            )

    with st.container(border=True):
        st.markdown(
            f"**What customers want to improve** (open-ended responses, n = {needs['improvement_denom']})"
        )
        st.caption(
            f"Grouped deterministically from verbatim answers to "
            f"'What would make managing and booking home services easier for you?' "
            f"(denominator n = {needs['improvement_denom']} UC users; a response can mention more than one topic)."
        )
        st.plotly_chart(
            _build_pr_hbar(
                needs["improvement_themes"],
                label_key="theme",
                color="#0F766E",
                x_title=f"% of respondents mentioning topic (n={needs['improvement_denom']})",
                height=290,
            ),
            width="stretch",
            key="pr_improvements_chart",
        )
        with st.expander(
            f"View all {needs['improvement_denom']} verbatim survey improvement responses",
            expanded=False,
        ):
            verb_df = pd.DataFrame(
                [
                    {
                        "UC User #": item["respondent_num"],
                        "Total Bookings": item["booking_freq"],
                        "Reference Experience": item["experience"],
                        "90-Day Outcome": item["repeat_90d"],
                        "Verbatim Response": item["suggestion"],
                    }
                    for item in needs["verbatim_improvements"]
                ]
            )
            st.dataframe(verb_df, width="stretch", hide_index=True)

    # ── D. Engine vs Primary Research Validation ──────────────────────────────
    st.markdown("### D. Engine vs Primary Research Validation")
    st.caption(
        "Direct comparison between frozen public-text engine outputs (1,971 relevant public records) "
        "and independent Google Forms survey findings (25 UC users; 17 eligible for 90-day repeat). "
        "Only comparisons supported by actual evidence are included."
    )
    with st.container(border=True):
        val_df = pd.DataFrame(val_rows)
        val_styler = val_df.style.map(_style_pr_status, subset=["Status"])
        st.dataframe(val_styler, width="stretch", hide_index=True)
        st.markdown(
            "**Research integrity & scope notes:**\n"
            "- **Survey vs interviews:** All primary research evidence above comes from the "
            "structured Google Forms survey (`n = 32` total; `n = 25` UC users). Qualitative "
            "customer interviews are not yet available in this workspace.\n"
            "- **Sample size caution:** Sub-group sample sizes (`n = 17` eligible 90-day cohort; "
            "`n = 7` non-rebookers; `n = 1–9` per reference category) are directional and "
            "insufficient for causal claims or category-level statistical significance.\n"
            "- **Strict data separation:** Survey data is stored and analysed independently in "
            "`data/primary_research/google_forms_responses.csv` and never modifies "
            "`raw_records.csv`, `clean_records.csv`, `extractions.csv`, or `opportunity_scores.json`."
        )


HVAI_FIELDS: tuple[str, ...] = (
    "relevant",
    "category",
    "booking_quality",
    "rebook_status",
    "severity",
    "theme_ids",
)


def _parse_ordered_theme_list(val: object) -> list[str]:
    """Parse JSON array or comma/semicolon-separated theme_ids while preserving original order."""
    if val is None or pd.isna(val):
        return []
    s = str(val).strip()
    if not s or s.lower() in {"[]", "not_stated", "not stated", "none"}:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    parts = re.split(r"[,;]+", s)
    return [
        p.strip()
        for p in parts
        if p.strip() and p.strip().lower() not in {"not_stated", "not stated", "none"}
    ]


def _format_hvai_value(val: object, field: str) -> str:
    """Format scalar or list-like golden-set / AI labels cleanly for display."""
    if field == "theme_ids":
        if isinstance(val, list):
            items = [str(x).strip() for x in val if str(x).strip()]
        else:
            items = _parse_ordered_theme_list(val)
        return ", ".join(items) if items else "[]"
    if val is None or pd.isna(val):
        return "not_stated"
    s = str(val).strip()
    if not s:
        return "not_stated"
    if field == "severity" and re.fullmatch(r"\d+\.0+", s):
        return s.split(".")[0]
    return s


@st.cache_data(show_spinner=False)
def _load_golden_comparison_data() -> dict:
    """Load pre-scored golden-set evaluation results, raw labels, confidences, and confusion matrix.

    Reads directly from data/evals/golden_set_scores.json, data/golden/labelling_sheet.csv,
    data/extractions/extractions.csv, and data/clean/clean_records.csv without re-scoring.
    """
    scores = _load_json(GOLDEN_SCORES_PATH)
    if not scores or not GOLDEN_SHEET_PATH.exists() or not EXTRACTIONS_PATH.exists():
        return {"available": False}

    golden = pd.read_csv(GOLDEN_SHEET_PATH, dtype=str, keep_default_na=False)
    golden = golden[golden["category"].str.strip() != "InstaHelp"].copy()
    ext = pd.read_csv(EXTRACTIONS_PATH, dtype=str, keep_default_na=False)
    ext_sub = ext[ext["id"].isin(set(golden["id"]))].copy()
    merged = golden.merge(ext_sub, on="id", how="left", suffixes=("_human", "_ai"))

    # Disagreement lookup directly from golden_set_scores.json (do NOT re-score)
    disagree_lookup: dict[tuple[str, str, str], dict] = {}
    for d in scores.get("disagreements", []):
        key = (str(d["split"]).strip().lower(), str(d["id"]).strip(), str(d["field"]).strip())
        disagree_lookup[key] = d

    # Build primary-theme confusion matrix (dev + test combined, both human and AI non-empty)
    human_primaries: list[str] = []
    ai_primaries: list[str] = []
    for row in merged.itertuples(index=False):
        h_list = _parse_ordered_theme_list(row.theme_ids_human)
        a_list = _parse_ordered_theme_list(row.theme_ids_ai)
        if h_list and a_list:
            human_primaries.append(h_list[0].split("_")[0])
            ai_primaries.append(a_list[0].split("_")[0])

    confusion_n = len(human_primaries)
    if confusion_n > 0:
        cm = pd.crosstab(
            pd.Series(human_primaries, name="Human \\ AI"),
            pd.Series(ai_primaries, name="AI"),
        )
        cm = cm.reindex(sorted(cm.index), axis=0).reindex(sorted(cm.columns), axis=1)
        cm_df = cm.reset_index()
    else:
        cm_df = pd.DataFrame()

    # Pull actual quotes/texts for C-02 and C-03 directly from clean_records.csv / extractions.csv
    record_texts: dict[str, str] = {}
    target_ids = {
        "app_store_14831798864",
        "play_store_597e7864-5866-4e42-84b7-e3036aa37477",
    }
    if CLEAN_RECORDS_PATH.exists():
        cdf = pd.read_csv(CLEAN_RECORDS_PATH, dtype=str, keep_default_na=False)
        for r in cdf[cdf["id"].isin(target_ids)].itertuples(index=False):
            record_texts[r.id] = r.text
    for r in ext[ext["id"].isin(target_ids)].itertuples(index=False):
        record_texts.setdefault(r.id, r.quote)

    return {
        "available": True,
        "scores": scores,
        "merged": merged,
        "disagree_lookup": disagree_lookup,
        "confusion_df": cm_df,
        "confusion_n": confusion_n,
        "record_texts": record_texts,
    }


def _style_hvai_result(val: object) -> str:
    """Green badge for Agree, red badge for Corrected."""
    s = str(val).strip()
    if s == "Agree":
        return "background-color: #ECFDF5; color: #065F46; font-weight: 700;"
    if s == "Corrected":
        return "background-color: #FEF2F2; color: #991B1B; font-weight: 700;"
    return ""


def _style_confusion_matrix(cm_df: pd.DataFrame):
    """Shade confusion matrix counts using a sequential teal scale (no matplotlib)."""
    num_cols = [c for c in cm_df.columns if c != "Human \\ AI"]
    max_val = int(cm_df[num_cols].to_numpy().max()) if (not cm_df.empty and num_cols) else 1
    max_val = max(max_val, 1)

    def _seq_teal(val: object) -> str:
        try:
            num = int(val)
        except (TypeError, ValueError):
            return ""
        if num == 0:
            return "background-color: #FFFFFF; color: #94A3B8;"
        ratio = min(1.0, max(0.0, num / max_val))
        r = int(round(240 + (15 - 240) * ratio))
        g = int(round(253 + (118 - 253) * ratio))
        b = int(round(250 + (110 - 250) * ratio))
        fg = "#FFFFFF" if ratio >= 0.55 else "#0F172A"
        return f"background-color: rgb({r},{g},{b}); color: {fg}; font-weight: 700;"

    return cm_df.style.map(_seq_teal, subset=num_cols)


def _open_record_in_explorer(record_id: str) -> None:
    """Pre-filter Feedback Explorer to a specific record ID and select it for inspection."""
    st.session_state["fe_search"] = record_id
    st.session_state["fe_source"] = "All sources"
    st.session_state["fe_theme"] = "All themes"
    st.session_state["fe_sentiment"] = "All sentiment"
    st.session_state["fe_date_choice"] = "All dates"
    st.session_state["fe_sort"] = "Newest first"
    st.session_state["fe_page"] = 1
    st.session_state["fe_selected_id"] = record_id


def _render_ai_evidence_log(verify_data: dict | None) -> None:
    """Render the AI Evidence Log tab (Human vs AI Validation + Correction Register)."""
    st.markdown('<div class="uc-how-purple">HUMAN VS AI VALIDATION</div>', unsafe_allow_html=True)
    st.subheader("Human vs AI validation")
    st.caption(
        "A golden set of 39 records hand-labelled before any AI output was seen, compared "
        "against the AI's actual extraction, to show where correction was needed."
    )

    hvai = _load_golden_comparison_data()
    if not hvai.get("available"):
        st.warning(
            "Golden set files (`data/golden/labelling_sheet.csv`, `data/evals/golden_set_scores.json`, "
            "or `data/extractions/extractions.csv`) are missing."
        )
        return

    scores = hvai["scores"]
    merged = hvai["merged"]
    disagree_lookup = hvai["disagree_lookup"]
    cm_df = hvai["confusion_df"]
    cm_n = int(hvai["confusion_n"])
    record_texts = hvai["record_texts"]

    test_split = scores.get("splits", {}).get("test", {})
    dev_split = scores.get("splits", {}).get("dev", {})
    test_fields = test_split.get("fields", {})
    test_n = int(test_split.get("n", 20))
    dev_n = int(dev_split.get("n", 19))
    golden_n = test_n + dev_n

    # Initialize field selector state so KPI cards update immediately on the same rerun
    if "hvai_field" not in st.session_state:
        st.session_state["hvai_field"] = "relevant"
    selected_field = st.session_state["hvai_field"]

    if selected_field == "theme_ids":
        tf_exact = test_fields.get("theme_ids_exact", {})
        tf_part = test_fields.get("theme_ids_partial_overlap", {})
        test_agree_n = int(tf_exact.get("agree", 0))
        test_agree_pct = float(tf_exact.get("pct", 0.0))
        test_disagree_n = test_n - test_agree_n
        agree_sub = (
            f"Exact match on 'theme_ids' ({test_agree_n}/{test_n} test) · "
            f"{tf_part.get('pct_non_empty', 0.0):.1f}% partial overlap"
        )
    else:
        tf = test_fields.get(selected_field, {})
        test_agree_n = int(tf.get("agree", 0))
        test_agree_pct = float(tf.get("pct", 0.0))
        test_disagree_n = test_n - test_agree_n
        agree_sub = f"Field '{selected_field}' ({test_agree_n}/{test_n} on test split)"

    # ── KPI ROW (4 cards) ─────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            """
            <div class="uc-kpi-card" style="min-height:112px; display:flex; align-items:center;">
                <div class="uc-kpi-label" style="margin-bottom:0; font-size:0.85rem; color:#0F172A;">
                    GOLDEN SET
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    other_kpi_cards = [
        (
            "TEST-SPLIT AGREEMENT",
            f"{test_agree_pct:.1f}%",
            agree_sub,
        ),
        (
            "DISAGREEMENTS",
            f"{test_disagree_n}",
            f"Mismatched records on '{selected_field}' (test split only, n={test_n})",
        ),
        (
            "CORRECTION REGISTER",
            "4",
            "Documented case studies",
        ),
    ]
    for col, (lbl, val, sub) in zip((k2, k3, k4), other_kpi_cards):
        with col:
            st.markdown(
                f"""
                <div class="uc-kpi-card" style="min-height:112px;">
                    <div class="uc-kpi-label">{html.escape(lbl)}</div>
                    <div class="uc-kpi-value">{html.escape(val)}</div>
                    <div style="font-size:0.78rem; color:#64748B; margin-top:0.25rem; line-height:1.35;">
                        {html.escape(sub)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── PART 1 (Left: Golden Set Comparison Table) & PART 2 (Right: Theme Confusion Matrix)
    col_tbl, col_cm = st.columns([1.48, 1.0], gap="large")

    with col_tbl:
        st.markdown("### Golden set comparison table")
        ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.25, 1.05], vertical_alignment="bottom")
        with ctrl1:
            selected_field = st.selectbox(
                "Field",
                options=list(HVAI_FIELDS),
                key="hvai_field",
            )
        with ctrl2:
            result_filter = st.segmented_control(
                "Filter",
                options=["All", "Agree", "Disagree"],
                default="All",
                key="hvai_result_filter",
            ) or "All"
        with ctrl3:
            include_dev = st.toggle(
                f"Include dev split (n={dev_n})",
                value=False,
                key="hvai_include_dev",
            )

        splits_to_show = ["test", "dev"] if include_dev else ["test"]
        table_rows: list[dict[str, str]] = []
        for row in merged.itertuples(index=False):
            sp = str(row.split).strip().lower()
            if sp not in splits_to_show:
                continue
            rid = str(row.id).strip()
            disagree_rec = disagree_lookup.get((sp, rid, selected_field))
            is_agree = disagree_rec is None
            if result_filter == "Agree" and not is_agree:
                continue
            if result_filter == "Disagree" and is_agree:
                continue

            if disagree_rec is not None:
                h_disp = _format_hvai_value(disagree_rec.get("human_label"), selected_field)
                a_disp = _format_hvai_value(disagree_rec.get("ai_label"), selected_field)
            else:
                h_disp = _format_hvai_value(getattr(row, f"{selected_field}_human"), selected_field)
                a_disp = _format_hvai_value(getattr(row, f"{selected_field}_ai"), selected_field)

            conf_raw = str(getattr(row, "confidence", "")).strip() or "N/A"
            table_rows.append(
                {
                    "Record ID": rid,
                    "Split": sp,
                    "Human label": h_disp,
                    "AI label": a_disp,
                    "AI confidence": conf_raw,
                    "Result": "Agree" if is_agree else "Corrected",
                }
            )

        # Sort test rows first, then disagreements first for easier inspection
        table_rows.sort(
            key=lambda r: (0 if r["Split"] == "test" else 1, 0 if r["Result"] == "Corrected" else 1, r["Record ID"])
        )

        scope_lbl = f"test + dev (n={golden_n})" if include_dev else f"test split only (n={test_n})"
        st.caption(
            f"Showing **{len(table_rows)}** record(s) for field `{selected_field}` ({scope_lbl}), "
            "sourced directly from `golden_set_scores.json`."
        )
        with st.container(border=True):
            if table_rows:
                cmp_df = pd.DataFrame(table_rows)
                st.dataframe(
                    cmp_df.style.map(_style_hvai_result, subset=["Result"]),
                    width="stretch",
                    hide_index=True,
                    height=430,
                )
            else:
                st.info("No records match the selected filter.")

    with col_cm:
        st.markdown("### Theme confusion matrix")
        tp_test = test_fields.get("theme_ids_partial_overlap", {})
        te_test = test_fields.get("theme_ids_exact", {})
        part_pct = float(tp_test.get("pct_non_empty", 0.0))
        part_k = int(tp_test.get("at_least_one_in_common_non_empty", 0))
        part_n = int(tp_test.get("non_empty_total", 0))

        with st.container(border=True):
            st.markdown(
                f"**Theme partial-match agreement:** {part_pct:.1f}% on non-empty overlaps, "
                f"test split ({part_k}/{part_n})"
            )
            st.progress(min(1.0, max(0.0, part_pct / 100.0)))
            st.caption(
                f"Test-split exact theme-set match: {te_test.get('pct', 0.0):.1f}% "
                f"({te_test.get('agree', 0)}/{te_test.get('total', test_n)}). "
                f"Matrix below uses each side's first-listed theme across dev + test records "
                f"where both human and AI assigned at least one theme (n = {cm_n})."
            )
            if not cm_df.empty:
                st.dataframe(
                    _style_confusion_matrix(cm_df),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No overlapping non-empty theme records available.")

            st.markdown(
                f"""
                <div style="background-color:#FFFBEB; border:1px solid #FDE68A; border-radius:10px;
                            padding:0.75rem 0.9rem; margin-top:0.75rem; font-size:0.86rem; color:#78350F;">
                    Illustrative only. With n={cm_n}, a single label changes agreement by several
                    points, so even these figures are indicative rather than statistically reliable.
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── PART 3: CORRECTION REGISTER ───────────────────────────────────────────
    st.markdown("### Correction register")
    st.caption(
        "Four documented real-world corrections from the Evidence Log — covering systemic "
        "verification normalization, prompt/override tuning, theme-boundary confusion, and "
        "an own-process human labelling schema fix."
    )

    qv_overall = (verify_data or {}).get("quote_verified_overall", {})
    qv_pct_val = qv_overall.get("true_pct", 98.73)
    qv_true_cnt = qv_overall.get("true_count", 1947)
    qv_total_cnt = qv_overall.get("total", 1972)
    override_cnt = (verify_data or {}).get("validation_failures", {}).get("by_category", {}).get("RELEVANT OVERRIDE", 78)

    c02_id = "app_store_14831798864"
    c02_text = record_texts.get(
        c02_id,
        "Poor service. Very poor service never buy again any service or product",
    )
    c03_id = "play_store_597e7864-5866-4e42-84b7-e3036aa37477"
    c03_text = record_texts.get(
        c03_id,
        "The worst, I recommend all my friends in property business to remove this app asap. "
        "They change/cancel cleaners at the last moment and put our business in trouble. "
        "Never recommended. I still.need to get my money back. I was a premium customer for "
        "urban company and this is my condition. They call you at the last moment and cancel "
        "booking. Don't waste your time and energy.",
    )

    correction_cases = [
        {
            "key": "c01",
            "title": "C-01 · Quote verification failing on curly quotes & punctuation normalization (Systemic fix)",
            "expanded": True,
            "is_own_process": False,
            "record_id": None,
            "real_record": (
                "**Systemic across `play_store` & multi-source reviews** (no single record ID). "
                "Reviews containing typographic curly quotes/apostrophes (`‘’`, `“”`), en/em dashes, "
                "extra spaces before punctuation, or ellipsis-bridged excerpts."
            ),
            "ai_or_process": (
                "Extracted verbatim customer quotes using straight ASCII quotes (`'`/`\"`) or "
                "wrapped in enclosing quotation marks. Strict raw-substring checking flagged these "
                "valid quotes as `quote_verified = False`."
            ),
            "human_correction": (
                "Updated `_normalize_for_quote_match()` and `verify_quote()` in `extract.py` to "
                "normalize curly quotes/apostrophes and dashes to ASCII, collapse punctuation "
                "spacing, strip LLM-added enclosing quotes, and verify ellipsis-bridged segments "
                f"in order. Post-fix verified rate: **{qv_pct_val:.2f}%** ({qv_true_cnt:,}/{qv_total_cnt:,})."
            ),
            "why": (
                "Genuine verbatim quotes were failing verification solely because of Unicode "
                "punctuation differences rather than hallucination. Normalizing punctuation "
                "eliminated false negatives while keeping strict word-for-word grounding intact."
            ),
        },
        {
            "key": "c02",
            "title": "C-02 · Short reviews falsely marked relevant='no' (app_store_14831798864)",
            "expanded": False,
            "is_own_process": False,
            "record_id": c02_id,
            "real_record": f"**Record ID:** `{c02_id}` (Apple App Store)\n\n> \"{c02_text}\"",
            "ai_or_process": (
                "Under earlier prompt `extract_v2`, the model marked short reviews lacking a "
                "named category or booking detail as `relevant = \"no\"`, dropping genuine Urban "
                "Company service feedback."
            ),
            "human_correction": (
                "Added explicit short-review positive counter-examples to the extraction prompt "
                "(including this exact text → `relevant: yes`) plus a post-processing "
                "`RELEVANT OVERRIDE` guard for curated app-store/Kaggle sources without non-UC "
                f"brand mentions ({override_cnt} overrides logged across the full run). Record now "
                "extracts as `relevant = \"yes\"`, `booking_quality = \"problem\"`."
            ),
            "why": (
                "Brevity or missing category detail does not make a review off-topic. Excluding "
                "concise reviews systematically dropped short praise and blunt churn signals from "
                "downstream theme and sentiment counts."
            ),
        },
        {
            "key": "c03",
            "title": "C-03 · Theme boundary confusion: T4 vs T8 (play_store_597e7864-5866-4e42-84b7-e3036aa37477)",
            "expanded": False,
            "is_own_process": False,
            "record_id": c03_id,
            "real_record": f"**Record ID:** `{c03_id}` (Google Play Store · test split)\n\n> \"{c03_text}\"",
            "ai_or_process": (
                "`theme_ids = [\"T4_technician_trust\"]` (confidence: `high`; category: `not_stated`). "
                "The model grouped last-minute cleaner cancellations under general technician quality/trust."
            ),
            "human_correction": (
                "Human golden label: `theme_ids = [\"T8_professional_noshow\"]` (and `category = \"deep cleaning\"`). "
                "Retained as a documented test-split disagreement rather than hand-editing the test set."
            ),
            "why": (
                "The review explicitly describes last-minute cancellation/reassignment of cleaners "
                "(`T8 — Professional no-show or cancellation`), not poor work performed on site "
                "(`T4 — Technician trust and quality`). In the confusion matrix (n=24), 4 of 7 human "
                "T8 cases were mapped to T4, revealing a directional T8 → T4 boundary overlap."
            ),
        },
        {
            "key": "c04",
            "title": "C-04 · Own-Process Correction (Not an AI Output Error): Golden-set category schema normalization",
            "expanded": False,
            "is_own_process": True,
            "record_id": None,
            "real_record": (
                "**Golden-set `category` labels** in `data/golden/labelling_sheet.csv` "
                "(39 scored records: 19 dev + 20 test; 1 InstaHelp record moved to "
                "`data/golden/instahelp_excluded.csv` as out of metric scope)."
            ),
            "ai_or_process": (
                "**Own-process labelling mismatch (not an AI error):** Initial human labels used "
                "free-text phrases (e.g. `\"Deep home cleaning\"`, `\"Plumbing / water tank installation\"`, "
                "`\"Car cleaning / detailing\"`, `\"Appliance repair / refrigerator cleaning\"`) that "
                "did not match the fixed 7-value extraction schema, artificially depressing measured "
                "agreement to **65.0%** (test) and **45.0%** (dev)."
            ),
            "human_correction": (
                "Normalized only the human `category` column via `normalize_golden_category.py` to "
                "the exact fixed schema (`AC servicing`, `deep cleaning`, `plumbing`, `electrical`, "
                "`salon and beauty`, `pest control`, `other`, `not_stated`) and separated the single "
                "InstaHelp record. Measured agreement rose from **65% → 80.0%** (16/20, test) and "
                "**45% → 89.5%** (17/19, dev) with zero changes to AI outputs."
            ),
            "why": (
                "Scoring free-text human labels against a fixed controlled vocabulary measured "
                "string-formatting differences rather than model accuracy. Aligning the human rubric "
                "to the fixed schema restored a fair, reproducible evaluation."
            ),
        },
    ]

    for case in correction_cases:
        with st.expander(case["title"], expanded=case["expanded"]):
            if case["is_own_process"]:
                st.markdown(
                    '<span class="uc-badge uc-badge-neu" style="margin-bottom:0.5rem;">'
                    "OWN-PROCESS CORRECTION — NOT AN AI OUTPUT ERROR</span>",
                    unsafe_allow_html=True,
                )
            col_r1, col_r2, col_r3, col_r4 = st.columns(4, gap="medium")
            with col_r1:
                st.markdown("**REAL RECORD**")
                st.markdown(case["real_record"])
                if case["record_id"]:
                    if st.button(
                        "Open record in Feedback Explorer →",
                        key=f"hvai_open_{case['key']}",
                        width="stretch",
                    ):
                        _open_record_in_explorer(case["record_id"])
                        st.info(
                            f"Feedback Explorer filtered to `{case['record_id']}`. "
                            "Switch to the **Feedback Explorer** tab to inspect the full record."
                        )
            with col_r2:
                st.markdown(
                    "**OWN-PROCESS ISSUE**" if case["is_own_process"] else "**AI OUTPUT**"
                )
                st.markdown(case["ai_or_process"])
            with col_r3:
                st.markdown("**HUMAN CORRECTION**")
                st.markdown(case["human_correction"])
            with col_r4:
                st.markdown("**WHY IT WAS CORRECTED**")
                st.markdown(case["why"])


def main() -> None:
    st.set_page_config(page_title="Urban Company — 90-Day Repeat Discovery", layout="wide")
    _inject_custom_css()

    opp_data = _load_json(OPP_PATH)
    funnel_data = _load_json(FUNNEL_PATH)
    golden_data = _load_json(GOLDEN_SCORES_PATH)
    codebook_data = _load_json(CODEBOOK_PATH)
    verify_data = _load_json(VERIFY_SUMMARY_PATH)

    if opp_data is None or golden_data is None or codebook_data is None:
        st.error(
            "Missing required precomputed JSON files. Ensure opportunity_scores.json, "
            "golden_set_scores.json, and codebook.json exist."
        )
        return

    # ── Top Introduction Section ─────────────────────────────────────────────
    st.markdown(
        """
        <div class="uc-topbar">
            <span class="uc-brand">Urban Company AI Discovery Engine</span>
            <span class="uc-topbar-label">Customer research · Product discovery</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    collected = funnel_data.get("total_rows", 1972) if funnel_data else 1972
    cleaned = funnel_data.get("total_relevant_for_extraction", 1972) if funnel_data else 1972
    relevant_yes = opp_data.get("total_relevant_records", 1971)
    num_themes = len(codebook_data.get("themes", []))
    qv_pct = (
        verify_data.get("quote_verified_overall", {}).get("true_pct")
        if verify_data
        else None
    )

    if qv_pct is not None:
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            _render_kpi_card(f"{collected:,}", "RAW ITEMS")
        with k2:
            _render_kpi_card(f"{cleaned:,}", "CLEANED")
        with k3:
            _render_kpi_card(f"{relevant_yes:,}", "RELEVANT")
        with k4:
            _render_kpi_card(f"{num_themes}", "THEMES")
        with k5:
            _render_kpi_card(f"{qv_pct:.1f}%", "QUOTES VERIFIED")
    else:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _render_kpi_card(f"{collected:,}", "RAW ITEMS")
        with k2:
            _render_kpi_card(f"{cleaned:,}", "CLEANED")
        with k3:
            _render_kpi_card(f"{relevant_yes:,}", "RELEVANT")
        with k4:
            _render_kpi_card(f"{num_themes}", "THEMES")

    st.markdown(
        """
        <div class="uc-hero">
            <h1 class="uc-hero-title">What drives Urban Company customer experience?</h1>
            <p class="uc-hero-subtitle">
                An AI discovery engine analysing public customer conversations about Urban Company to
                identify, quantify and understand the problems customers face across their service journey.
            </p>
            <div class="uc-pill-row">
                <span class="uc-info-pill"><strong>CASE:</strong> Urban Company · Consumer Growth</span>
                <span class="uc-info-pill"><strong>METRIC:</strong> 90-Day Repeat Booking Rate</span>
                <span class="uc-info-pill"><strong>FOCUS:</strong> Understanding customer problems and barriers to repeat booking</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_opp, tab_explorer, tab_theme_analysis, tab_segment, tab_hvai, tab_how = st.tabs(
        [
            "Try It Live",
            "Opportunity Map",
            "Feedback Explorer",
            "Theme Analysis",
            "Customer Segment",
            "AI Evidence Log",
            "How It Works",
        ]
    )

    # ── Tab 1: Opportunity map ───────────────────────────────────────────────
    with tab_opp:
        themes = opp_data.get("themes", [])
        cb_by_id = {t["theme_id"]: t for t in codebook_data.get("themes", [])}
        sorted_themes = sorted(themes, key=lambda t: (-float(t["frequency_pct"]), -int(t["count"])))
        rel_df = _load_relevant_extractions()
        insights = _compute_key_insights(sorted_themes, cb_by_id)

        # 1. Customer Problem Landscape
        st.subheader("Customer Problem Landscape — Frequency vs Product Fit")
        st.caption(
            "How frequently customers mention each problem, and how suitable it is for product intervention."
        )
        fig = _build_opportunity_lollipop_chart(sorted_themes)
        chart_event = st.plotly_chart(
            fig,
            width="stretch",
            on_select="rerun",
            selection_mode="points",
            key="opp_lollipop_chart",
        )

        # 2. Inspect a Theme + Opportunity Prioritisation (side by side)
        theme_ids_ordered = [t["theme_id"] for t in sorted_themes]
        if "selected_theme_id" not in st.session_state:
            st.session_state["selected_theme_id"] = theme_ids_ordered[0] if theme_ids_ordered else ""

        if chart_event and getattr(chart_event, "selection", None):
            pts = chart_event.selection.get("points", [])
            if pts and pts[0].get("customdata"):
                clicked_tid = pts[0]["customdata"][0]
                if clicked_tid in cb_by_id:
                    st.session_state["selected_theme_id"] = clicked_tid

        prio_df, prio_ids = _build_prioritisation_table(sorted_themes, cb_by_id)
        col_inspect, col_prio = st.columns([1.2, 1.3], gap="large")

        with col_prio:
            st.subheader("Opportunity Prioritisation")
            st.caption("Click any row below (or a dot on the chart above) to inspect its supporting evidence.")
            prio_event = st.dataframe(
                prio_df,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="opp_prio_table",
            )
            if prio_event and getattr(prio_event, "selection", None):
                sel_rows = prio_event.selection.get("rows", [])
                if sel_rows and 0 <= sel_rows[0] < len(prio_ids):
                    st.session_state["selected_theme_id"] = prio_ids[sel_rows[0]]

        with col_inspect:
            st.subheader("Inspect a Theme")
            selected_tid = st.selectbox(
                "Inspect a theme (click a dot/row or select here):",
                options=theme_ids_ordered,
                format_func=lambda tid: THEME_DISPLAY_LABELS.get(tid, tid),
                key="selected_theme_id",
            )

            if selected_tid and selected_tid in cb_by_id:
                sel_opp = next((t for t in sorted_themes if t["theme_id"] == selected_tid), {})
                sel_cb = cb_by_id[selected_tid]
                actual_total = len(rel_df)
                actual_count = int(rel_df["theme_list"].apply(lambda lst: selected_tid in lst).sum())
                actual_freq = round(actual_count / actual_total * 100, 1) if actual_total else 0.0

                with st.container(height=500, border=True):
                    st.markdown(f"**{THEME_DISPLAY_LABELS.get(selected_tid, selected_tid)}**")
                    st.write(sel_cb.get("definition", ""))
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Record count", f"{actual_count:,}")
                    m2.metric("Frequency", f"{actual_freq:.1f}% ({actual_count}/{actual_total:,})")
                    m3.metric("Journey stage", sel_cb.get("metric_tree_node", sel_opp.get("metric_tree_node", "—")))
                    m4.metric("Product-fit score", f"{sel_cb.get('fit_score', sel_opp.get('fit_score', '—'))} / 5")
                    st.markdown(f"**Product-fit explanation:** {sel_cb.get('fit_reason', '')}")

                    st.markdown("**Representative customer quotes:**")
                    quotes = _get_representative_quotes(selected_tid, rel_df, limit=3)
                    for q_idx, q_item in enumerate(quotes, start=1):
                        st.markdown(
                            f"> {q_idx}. *\"{q_item['quote']}\"*  \n"
                            f"> **Source:** `{q_item['source']}` · **Record ID:** `{q_item['id']}` · "
                            f"**AI-extracted unmet need:** {q_item['unmet_need']}"
                        )

        # 3. Key Insights
        st.subheader("Key Insights")
        ki1, ki2, ki3 = st.columns(3)
        mf = insights["most_frequent"]
        hf = insights["highest_fit"]
        oos = insights["out_of_scope"]
        with ki1:
            with st.container(border=True):
                st.caption("MOST FREQUENT PROBLEM")
                st.markdown(f"**{mf['label']}**")
                st.markdown(f"**{mf['count']:,} records** ({mf['frequency_pct']:.1f}% of relevant)")
        with ki2:
            with st.container(border=True):
                st.caption("HIGHEST PRODUCT-FIT OPPORTUNITY")
                st.markdown(f"**{hf['label']}**")
                st.markdown(f"**Fit {hf['fit_score']} / 5** · {hf['count']:,} records ({hf['frequency_pct']:.1f}%)")
                st.caption(hf["reason"])
        with ki3:
            with st.container(border=True):
                st.caption("IMPORTANT OUT-OF-SCOPE PROBLEM")
                st.markdown(f"**{oos['label']}**")
                st.markdown(f"**{oos['count']:,} records** ({oos['frequency_pct']:.1f}%)")
                st.caption(oos["reason"])

        st.subheader("Exploratory Non-Rebook Association Table")
        st.caption(
            "Non-Rebook Association Index: Exploratory association among records with an identifiable "
            "booking outcome. This is not a causal estimate or a verified 90-day repeat-booking rate."
        )
        table_rows = []
        for t in themes:
            ci_lo, ci_hi = t["lift_wilson_95_ci"]
            table_rows.append(
                {
                    "Rank": t["rank_opportunity"],
                    "Theme": THEME_DISPLAY_LABELS.get(t["theme_id"], f"{t['theme_id']} — {t['theme_name']}"),
                    "Node": t["metric_tree_node"],
                    "Count": t["count"],
                    "Frequency (%)": f"{t['frequency_pct']:.1f}%",
                    "Non-Rebook Association Index (95% CI, n)": f"{t['lift']:.2f} [{ci_lo:.2f}, {ci_hi:.2f}] (n={t['rebook_known_n']})",
                    "Severity": f"{t['severity_mean']:.2f}",
                    "Stated-reason %": f"{t['stated_reason_share_pct']:.1f}%",
                    "Fit": t["fit_score"],
                    "Opportunity": f"{t['opportunity']:.4f}",
                    "Status": t["reliability"],
                }
            )

        opp_df = pd.DataFrame(table_rows)
        st.dataframe(_style_opportunity_table(opp_df), width="stretch", hide_index=True)

    # ── Tab 2: Theme Analysis ────────────────────────────────────────────────
    with tab_theme_analysis:
        ta_rel_df = _load_relevant_extractions()
        ta_cb_themes = codebook_data.get("themes", [])
        ta_stats = _compute_theme_analysis(ta_rel_df, ta_cb_themes, opp_data.get("themes", []))
        ta_by_id = {t["theme_id"]: t for t in ta_stats}

        st.markdown('<div class="uc-how-purple">THEME ANALYSIS</div>', unsafe_allow_html=True)
        st.subheader("Customer problem discovery")
        st.caption(
            f"{len(ta_cb_themes)} themes from the frozen codebook, scored against {len(ta_rel_df):,} "
            "relevant records. Records can carry more than one theme, so shares do not sum to 100%."
        )

        # 1. Theme cards (3 per row, all 9 themes)
        for row_start in range(0, len(ta_stats), 3):
            card_cols = st.columns(3)
            for col_c, t in zip(card_cols, ta_stats[row_start : row_start + 3]):
                fit = t["fit_score"]
                dot_color = "#15803D" if fit >= 4 else ("#D97706" if fit == 3 else "#DC2626")
                prob_w = t["problem_pct"]
                fine_w = t["fine_pct"]
                with col_c:
                    st.markdown(
                        f"""
                        <div class="uc-kpi-card" style="min-height:142px; display:flex; flex-direction:column; justify-content:space-between;">
                            <div>
                                <div style="display:flex; align-items:center; gap:0.45rem; margin-bottom:0.35rem;">
                                    <span style="width:10px; height:10px; border-radius:999px; background:{dot_color}; display:inline-block; flex-shrink:0;"></span>
                                    <span style="font-size:0.95rem; font-weight:700; color:#0F172A; line-height:1.25;">
                                        {html.escape(t["display_label"])}
                                    </span>
                                </div>
                                <div style="font-size:0.86rem; color:#334155; margin-bottom:0.55rem;">
                                    <strong>{t["count"]:,} records</strong> · {t["share_pct"]:.1f}%
                                </div>
                            </div>
                            <div>
                                <div style="display:flex; width:100%; height:8px; background:#E5E7EB; border-radius:999px; overflow:hidden; margin-bottom:0.25rem;">
                                    <div style="width:{prob_w}%; background:#DC2626;"></div>
                                    <div style="width:{fine_w}%; background:#15803D; margin-left:auto;"></div>
                                </div>
                                <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#64748B; margin-bottom:0.45rem;">
                                    <span>{t["problem_pct"]:.1f}% problem</span>
                                    <span>{t["fine_pct"]:.1f}% fine</span>
                                </div>
                                <div style="font-size:0.78rem; color:#64748B;">
                                    {t["source_diversity"]} of {t["total_sources"]} sources
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # 2. Theme Frequency Chart (toggle: Frequency vs Problem rate)
        st.subheader("Theme Frequency Chart")
        ta_mode = st.segmented_control(
            "Chart metric",
            options=["Frequency", "Problem rate"],
            default="Frequency",
            label_visibility="collapsed",
            key="ta_chart_mode",
        ) or "Frequency"

        with st.container(border=True):
            ta_fig = _build_theme_analysis_chart(ta_stats, ta_mode)
            ta_event = st.plotly_chart(
                ta_fig,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="ta_freq_chart",
            )
            if ta_event and getattr(ta_event, "selection", None):
                pts = ta_event.selection.get("points", [])
                if pts and pts[0].get("customdata"):
                    clicked_tid = pts[0]["customdata"]
                    if isinstance(clicked_tid, list):
                        clicked_tid = clicked_tid[0]
                    if clicked_tid in THEME_DISPLAY_LABELS:
                        st.session_state["fe_theme"] = THEME_DISPLAY_LABELS[clicked_tid]
                        st.session_state["fe_page"] = 1
                        clicked_stat = ta_by_id.get(clicked_tid, {})
                        st.info(
                            f"Filtered Feedback Explorer to **{clicked_stat.get('display_label', clicked_tid)}** "
                            f"({clicked_stat.get('count', 0):,} records). Switch to the **Feedback Explorer** tab to inspect them."
                        )
            else:
                st.caption("Click any bar to pre-filter that theme in the Feedback Explorer tab.")

        # 3. Source Distribution Heatmap (9 themes x 4 sources)
        st.subheader("Source Distribution Heatmap")
        st.caption("Record count for each theme × source combination (darker teal = higher count).")
        with st.container(border=True):
            _hm_df, hm_styler = _build_source_heatmap_styler(ta_stats)
            st.dataframe(hm_styler, width="stretch", hide_index=True)

        # 4. Theme Comparison (Theme A vs Theme B, defaulting to top 2 by frequency)
        st.subheader("Theme Comparison")
        ta_ids = [t["theme_id"] for t in ta_stats]
        cmp_c1, cmp_c2 = st.columns(2)
        with cmp_c1:
            theme_a_id = st.selectbox(
                "Theme A",
                options=ta_ids,
                index=0,
                format_func=lambda tid: ta_by_id[tid]["display_label"],
                key="ta_cmp_a",
            )
        with cmp_c2:
            theme_b_id = st.selectbox(
                "Theme B",
                options=ta_ids,
                index=1 if len(ta_ids) > 1 else 0,
                format_func=lambda tid: ta_by_id[tid]["display_label"],
                key="ta_cmp_b",
            )

        stat_a = ta_by_id[theme_a_id]
        stat_b = ta_by_id[theme_b_id]
        with st.container(border=True):
            cmp_df = _build_theme_comparison_table(stat_a, stat_b)
            st.dataframe(cmp_df, width="stretch", hide_index=True)
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                if st.button(
                    f"Filter Feedback Explorer → {stat_a['short_id']} ({stat_a['count']:,} records)",
                    key="ta_view_a",
                    width="stretch",
                ):
                    if theme_a_id in THEME_DISPLAY_LABELS:
                        st.session_state["fe_theme"] = THEME_DISPLAY_LABELS[theme_a_id]
                        st.session_state["fe_page"] = 1
                        st.info(f"Feedback Explorer filtered to **{stat_a['display_label']}** — open the Feedback Explorer tab.")
            with v_col2:
                if st.button(
                    f"Filter Feedback Explorer → {stat_b['short_id']} ({stat_b['count']:,} records)",
                    key="ta_view_b",
                    width="stretch",
                ):
                    if theme_b_id in THEME_DISPLAY_LABELS:
                        st.session_state["fe_theme"] = THEME_DISPLAY_LABELS[theme_b_id]
                        st.session_state["fe_page"] = 1
                        st.info(f"Feedback Explorer filtered to **{stat_b['display_label']}** — open the Feedback Explorer tab.")

    # ── Tab: AI Evidence Log ─────────────────────────────────────────────────
    with tab_hvai:
        _render_ai_evidence_log(verify_data)

    # ── Tab 4: Customer Segment ──────────────────────────────────────────────
    with tab_segment:
        tbc_data = _load_json(THEME_BY_CATEGORY_PATH)
        if not tbc_data:
            st.warning(
                "theme_by_category.json not found. Run `uv run python theme_by_category.py` first."
            )
        else:
            tbc_cats = tbc_data.get("categories", [])
            tbc_by_cat = {c["category"]: c for c in tbc_cats}
            opp_themes_list = opp_data.get("themes", [])
            seg_rel_df = _load_relevant_extractions()

            # PART 1 -- Interactive Segment Dimension Analysis
            st.markdown('<div class="uc-how-purple">CUSTOMER SEGMENTS</div>', unsafe_allow_html=True)
            st.subheader("Urban Company segment analysis")
            st.caption(
                "Compare how feedback differs across segment dimensions. Each dimension is labelled "
                "by how much of the dataset actually states it."
            )

            dim_labels = [lbl for lbl, _ in SEGMENT_DIMENSIONS]
            dim_map = dict(SEGMENT_DIMENSIONS)

            c_pills, c_badge = st.columns([3.2, 1.3], vertical_alignment="center")
            with c_pills:
                selected_dim_label = st.segmented_control(
                    "Segment dimension",
                    options=dim_labels,
                    default="Service category",
                    label_visibility="collapsed",
                    key="seg_dim_selector",
                )
            if not selected_dim_label:
                selected_dim_label = "Service category"
            selected_dim_col = dim_map[selected_dim_label]

            dim_stats = _compute_dimension_stats(seg_rel_df, selected_dim_col, tbc_by_cat)
            with c_badge:
                st.markdown(
                    f'<div style="text-align:right;">'
                    f'<span class="uc-topbar-label">Coverage: {dim_stats["coverage_pct"]:.1f}% of records state this</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # 3-4 summary cards (top 3 stated values + Not stated)
            cards = dim_stats["cards"]
            card_cols = st.columns(len(cards))
            for col, card in zip(card_cols, cards):
                with col:
                    st.markdown(
                        f"""
                        <div class="uc-kpi-card" style="margin-top:0.5rem;">
                            <div style="font-size:1.05rem; font-weight:700; color:#0F172A; margin-bottom:0.2rem;">
                                {html.escape(card["display_name"])}
                            </div>
                            <div style="font-size:0.84rem; color:#475569; margin-bottom:0.55rem;">
                                <strong>{card["count"]:,}</strong> records ({card["pct_of_sample"]:.1f}% of sample)
                            </div>
                            <div style="display:flex; gap:0.85rem; font-size:0.88rem; margin-bottom:0.45rem;">
                                <span style="color:#DC2626; font-weight:700;">Problem {card["problem_pct"]:.1f}%</span>
                                <span style="color:#15803D; font-weight:700;">Fine {card["fine_pct"]:.1f}%</span>
                            </div>
                            <div style="font-size:0.78rem; color:#64748B;">
                                Top theme: <strong>{html.escape(card["top_theme"])}</strong>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Stacked bar chart + "What this tells us" panel side by side
            chart_col, notes_col = st.columns([1.65, 1.0], gap="large")
            chart_rows = dim_stats["chart_rows"]
            filter_state_key = f"seg_val_{selected_dim_col}"
            if filter_state_key not in st.session_state:
                st.session_state[filter_state_key] = dim_stats["default_filter_val"]

            with chart_col:
                with st.container(border=True):
                    fig_stack = _build_segment_stacked_chart(chart_rows)
                    bar_event = st.plotly_chart(
                        fig_stack,
                        width="stretch",
                        on_select="rerun",
                        selection_mode="points",
                        key=f"seg_bar_{selected_dim_col}",
                    )
                    if bar_event and getattr(bar_event, "selection", None):
                        pts = bar_event.selection.get("points", [])
                        if pts and pts[0].get("customdata"):
                            clicked_val = pts[0]["customdata"]
                            if isinstance(clicked_val, list):
                                clicked_val = clicked_val[0]
                            st.session_state[filter_state_key] = str(clicked_val)

            with notes_col:
                with st.container(border=True):
                    st.markdown("**What this tells us**")
                    for b_txt in _build_segment_observations(dim_stats, selected_dim_label):
                        st.markdown(f"- {b_txt}")
                    st.markdown(
                        f"""
                        <div style="background-color:#FFFBEB; border:1px solid #FDE68A; border-radius:10px;
                                    padding:0.75rem 0.9rem; margin-top:0.75rem; font-size:0.88rem; color:#78350F;">
                            <strong>ℹ️ Honesty note:</strong> {dim_stats["not_stated_n"]:,} records
                            ({dim_stats["not_stated_pct"]:.1f}%) do not state this dimension and are kept
                            as <strong>Not Stated</strong> rather than guessed.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # Segment-specific sample feedback (3-column grid, up to 9 quotes)
            st.markdown("#### Segment-specific sample feedback")
            available_seg_vals = [r["raw_value"] for r in chart_rows]
            if st.session_state[filter_state_key] not in available_seg_vals and available_seg_vals:
                st.session_state[filter_state_key] = available_seg_vals[0]

            selected_seg_val = st.selectbox(
                "Showing feedback for segment value (or click any bar above):",
                options=available_seg_vals,
                format_func=lambda v: "Not stated" if v == "not_stated" else v,
                key=filter_state_key,
            )

            seg_vals_series = seg_rel_df[selected_dim_col].str.strip().replace("", "not_stated")
            seg_subset = seg_rel_df[seg_vals_series == selected_seg_val].copy()
            seg_total_n = len(seg_subset)
            seg_with_quote = seg_subset[~seg_subset["quote"].str.strip().isin(["", "not_stated", "unknown"])]
            sample_rows = (seg_with_quote if not seg_with_quote.empty else seg_subset).head(9)

            st.caption(
                f"Showing {len(sample_rows)} of {seg_total_n:,}. Use Feedback Explorer for the full list."
            )

            bq_dot_colors = {
                "fine": "#15803D",
                "problem": "#DC2626",
                "unclear": "#94A3B8",
                "out_of_metric": "#0F766E",
            }
            for row_start in range(0, len(sample_rows), 3):
                grid_cols = st.columns(3)
                chunk = sample_rows.iloc[row_start : row_start + 3]
                for g_col, rec in zip(grid_cols, chunk.itertuples(index=False)):
                    src_lbl = SOURCE_DISPLAY_LABELS.get(rec.source, rec.source)
                    bq_val = rec.booking_quality.strip()
                    dot_col = bq_dot_colors.get(bq_val, "#9CA3AF")
                    theme_pills = "".join(
                        f'<span class="uc-badge uc-badge-theme">{html.escape(tid.split("_")[0])}</span>'
                        for tid in rec.theme_list
                    ) or '<span class="uc-badge uc-badge-theme">No theme</span>'
                    q_display = rec.quote if rec.quote not in {"", "not_stated", "unknown"} else "(no quote extracted)"
                    with g_col:
                        st.markdown(
                            f"""
                            <div class="uc-explorer-card" style="min-height:165px;">
                                <div class="uc-badge-row">
                                    <span class="uc-badge uc-badge-src">{html.escape(src_lbl)}</span>
                                    {theme_pills}
                                    <span style="display:inline-flex; align-items:center; gap:4px; font-size:0.75rem; color:#475569;">
                                        <span style="width:8px; height:8px; border-radius:999px; background:{dot_col}; display:inline-block;"></span>
                                        {html.escape(bq_val)}
                                    </span>
                                </div>
                                <div class="uc-snippet" style="margin:0.45rem 0;">"{html.escape(q_display)}"</div>
                                <div class="uc-meta-text">ID: {html.escape(rec.id)}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Priority Segments
            st.subheader("Priority Segments")
            st.caption(
                "Each category (n ≥ 15) paired with its dominant theme and that theme's exact "
                "Frequency / Lift / Severity / Fit / Opportunity score from opportunity_scores.json."
            )
            with st.container(border=True):
                prio_seg_df = _build_priority_segments_table(tbc_cats, opp_themes_list)
                st.dataframe(prio_seg_df, width="stretch", hide_index=True)

            # Segment Coverage Limitations (always visible at bottom, not collapsed)
            st.subheader("Segment Coverage Limitations")
            with st.container(border=True):
                st.markdown(
                    "**Coverage gap:** `category` is the only segment dimension with sufficient "
                    "coverage to analyse (**26.3%** of relevant records). `city` (**3.4%**), "
                    "`discovery_channel` (**1.6%**), `household_composition` (**1.1%**) and "
                    "`housing_status` (**0.8%**) are too sparse in public text to segment reliably "
                    "— these are addressed through primary research, not this engine."
                )
                st.markdown(
                    "**Source selection bias (not a customer-segment finding):** Public platforms "
                    "differ sharply in complaint skew — e.g. `kaggle_reviews` is **95.3%** problem "
                    "bookings (n=215) vs. `app_store` at **38.6%** problem bookings (n=44)."
                )

            # Primary Research Validation (independent Google Forms survey analysis)
            _render_primary_research_validation()

    # ── Tab 4: How it works ──────────────────────────────────────────────────
    with tab_how:
        pipeline_data = _load_json(PIPELINE_SUMMARY_PATH)
        if not pipeline_data or not pipeline_data.get("stages"):
            st.warning(
                "pipeline_summary.json not found. Run `uv run python build_pipeline_summary.py` first."
            )
        else:
            stages = pipeline_data["stages"]
            n_stages = len(stages)
            if "how_step" not in st.session_state:
                st.session_state["how_step"] = 1
            if "how_playing" not in st.session_state:
                st.session_state["how_playing"] = False

            @st.fragment(run_every=6 if st.session_state.get("how_playing") else None)
            def _render_how_it_works() -> None:
                if st.session_state.get("how_playing"):
                    st.session_state["how_step"] = (st.session_state["how_step"] % n_stages) + 1

                cur_step = int(st.session_state["how_step"])
                cur_stage = stages[cur_step - 1]

                st.markdown(
                    """
                    <div class="uc-how-shell">
                        <div class="uc-how-purple">HOW IT WORKS</div>
                        <h2 class="uc-how-serif" style="font-size: 1.95rem;">
                            From public posts to opportunities you can check
                        </h2>
                        <p class="uc-how-sub">
                            Nine steps from raw posts to evidence you can open. Click a step, or press Play to walk through them.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Nine stage cards in one horizontal row
                cards_html = ['<div class="uc-stage-row">']
                for s in stages:
                    step_num = int(s["step"])
                    is_sel = step_num == cur_step
                    done = bool(s.get("has_data"))
                    badge_cls = "done" if done else "pending"
                    badge_txt = f"{step_num} ✓" if done else f"{step_num}"
                    sel_cls = " selected" if is_sel else ""
                    cards_html.append(
                        f'<div class="uc-stage-card{sel_cls}">'
                        f'  <div class="uc-stage-top">'
                        f'    <span class="uc-stage-badge {badge_cls}">{badge_txt}</span>'
                        f'    <span class="uc-stage-name">{html.escape(s["name"])}</span>'
                        f'  </div>'
                        f'  <div class="uc-stage-metric">{html.escape(s.get("card_metric", "Not yet measured"))}</div>'
                        f'</div>'
                    )
                cards_html.append("</div>")
                st.markdown("".join(cards_html), unsafe_allow_html=True)

                # Playback & step controls directly under the pipeline row
                c_play, c_prev, c_next, c_pos = st.columns([1.1, 1.1, 1.1, 3.0])
                with c_play:
                    play_lbl = "⏸ Pause" if st.session_state["how_playing"] else "▶ Play"
                    if st.button(play_lbl, key="how_play_btn", width="stretch"):
                        st.session_state["how_playing"] = not st.session_state["how_playing"]
                        st.rerun()
                with c_prev:
                    if st.button("← Previous", key="how_prev_btn", disabled=(cur_step <= 1), width="stretch"):
                        st.session_state["how_playing"] = False
                        st.session_state["how_step"] = max(1, cur_step - 1)
                        st.rerun()
                with c_next:
                    if st.button("Next →", key="how_next_btn", disabled=(cur_step >= n_stages), width="stretch"):
                        st.session_state["how_playing"] = False
                        st.session_state["how_step"] = min(n_stages, cur_step + 1)
                        st.rerun()
                with c_pos:
                    st.caption(
                        f"Step {cur_step} of {n_stages} · "
                        + ("Autoplay active (every 6s)" if st.session_state["how_playing"] else "Paused — use Previous/Next or Play")
                    )

                # Progress bar (teal fill + purple walkthrough marker)
                pct = round(cur_step / n_stages * 100, 1)
                st.markdown(
                    f"""
                    <div class="uc-progress-track">
                        <div class="uc-progress-teal" style="width: {pct}%;"></div>
                        <div class="uc-progress-purple" style="left: calc({pct}% - 2px);"></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Selected-stage 60/40 two-column area
                col_l, col_r = st.columns([1.5, 1.0], gap="large")
                with col_l:
                    st.markdown(
                        f'<div class="uc-how-purple">STEP {cur_step} OF {n_stages}</div>'
                        f'<h3 class="uc-how-serif" style="font-size: 1.65rem;">{html.escape(cur_stage["name"])}</h3>',
                        unsafe_allow_html=True,
                    )
                    mismatches = pipeline_data.get("count_mismatches", [])
                    _render_stage_evidence(cur_step, cur_stage.get("evidence", {}), mismatches)

                with col_r:
                    st.markdown(
                        f"""
                        <div class="uc-how-purple">WHAT HAPPENS</div>
                        <div class="uc-how-body">{html.escape(cur_stage.get("what_happens", ""))}</div>
                        <div class="uc-how-purple">HOW IT IS CHECKED</div>
                        <div class="uc-how-body">{html.escape(cur_stage.get("how_checked", ""))}</div>
                        <div class="uc-how-purple">WHAT IT CANNOT TELL YOU</div>
                        <div class="uc-how-body">{html.escape(cur_stage.get("what_cannot_tell", ""))}</div>
                        """,
                        unsafe_allow_html=True,
                    )

            _render_how_it_works()

    # ── Tab 4: Try it live (RAG Q&A) ─────────────────────────────────────────
    with tab_live:
        live_rel_df = _load_relevant_extractions()
        n_live_rel = len(live_rel_df)
        n_live_sources = int(live_rel_df["source"].nunique())

        if "live_history" not in st.session_state:
            st.session_state["live_history"] = []  # list of {"question": str, "result": dict}
        if "live_active_idx" not in st.session_state:
            st.session_state["live_active_idx"] = None
        if "live_pending_q" not in st.session_state:
            st.session_state["live_pending_q"] = ""

        asked_count = len(st.session_state["live_history"])
        cap_reached = asked_count >= rag_qa.MAX_QUESTIONS_PER_SESSION

        def _submit_live_question(q_text: str) -> None:
            q_clean = q_text.strip()
            if not q_clean or len(st.session_state["live_history"]) >= rag_qa.MAX_QUESTIONS_PER_SESSION:
                return
            result = rag_qa.answer_with_rag(q_clean, live_rel_df, opp_data)
            st.session_state["live_history"].append({"question": q_clean, "result": result})
            st.session_state["live_active_idx"] = len(st.session_state["live_history"]) - 1

        # Handle queued button question before rendering columns
        if st.session_state["live_pending_q"]:
            queued = st.session_state["live_pending_q"]
            st.session_state["live_pending_q"] = ""
            _submit_live_question(queued)
            asked_count = len(st.session_state["live_history"])
            cap_reached = asked_count >= rag_qa.MAX_QUESTIONS_PER_SESSION

        col_l_live, col_m_live, col_r_live = st.columns([1.05, 1.45, 1.25], gap="medium")

        # LEFT COLUMN -- Suggested research questions + Conversation history
        with col_l_live:
            st.markdown("#### Suggested research questions")
            for qid, q_text in rag_qa.SUGGESTED_QUESTIONS:
                if st.button(
                    q_text,
                    key=f"live_sugg_{qid}",
                    width="stretch",
                    disabled=cap_reached,
                ):
                    st.session_state["live_pending_q"] = q_text
                    st.rerun()

            st.markdown("#### Conversation history")
            with st.container(border=True):
                if not st.session_state["live_history"]:
                    st.caption("No questions asked yet.")
                else:
                    for h_idx, item in enumerate(st.session_state["live_history"]):
                        is_active = h_idx == st.session_state["live_active_idx"]
                        if st.button(
                            f"{h_idx + 1}. {item['question']}",
                            key=f"live_hist_{h_idx}",
                            width="stretch",
                            type="primary" if is_active else "secondary",
                        ):
                            st.session_state["live_active_idx"] = h_idx
                            st.rerun()

        # MIDDLE COLUMN -- Discovery Assistant Chat
        with col_m_live:
            st.markdown("### Discovery Assistant")
            st.caption(
                f"Grounded in {n_live_rel:,} relevant records across {n_live_sources} sources · "
                f"{asked_count}/{rag_qa.MAX_QUESTIONS_PER_SESSION} questions used this session"
            )

            with st.container(border=True):
                if not st.session_state["live_history"]:
                    st.markdown("**What would you like to learn about Urban Company customers?**")
                    st.caption("Pick a suggested question or type your own below:")
                    inline_cols = st.columns(1)
                    for idx_p, (pqid, pq_text) in enumerate(rag_qa.SUGGESTED_QUESTIONS[:3]):
                        if inline_cols[0].button(
                            pq_text,
                            key=f"live_inline_{pqid}",
                            disabled=cap_reached,
                        ):
                            st.session_state["live_pending_q"] = pq_text
                            st.rerun()
                else:
                    for item in st.session_state["live_history"]:
                        with st.chat_message("user"):
                            st.write(item["question"])
                        with st.chat_message("assistant"):
                            res = item["result"]
                            st.write(res["answer"])
                            if res.get("verified") and res.get("badge"):
                                st.caption(res["badge"])

            if cap_reached:
                st.info(
                    f"Session limit reached ({rag_qa.MAX_QUESTIONS_PER_SESSION} questions per session). "
                    "Click any item in Conversation history to revisit its evidence, or explore Feedback Explorer."
                )
            else:
                in_col, send_col = st.columns([4, 1], vertical_alignment="bottom")
                with in_col:
                    user_typed = st.text_input(
                        "Ask a research question",
                        key="live_chat_input",
                        placeholder="Type a question about Urban Company customers...",
                        label_visibility="collapsed",
                    )
                with send_col:
                    if st.button("Send", key="live_send_btn", type="primary", width="stretch"):
                        if user_typed.strip():
                            st.session_state["live_pending_q"] = user_typed.strip()
                            st.rerun()

        # RIGHT COLUMN -- Research answer panel
        with col_r_live:
            st.markdown("#### Research answer panel")
            with st.container(border=True):
                active_idx = st.session_state.get("live_active_idx")
                if active_idx is None or active_idx >= len(st.session_state["live_history"]):
                    st.caption(
                        "Ask a question to see the structured answer, supporting evidence, "
                        "source attribution and limitations."
                    )
                else:
                    active_item = st.session_state["live_history"][active_idx]
                    res = active_item["result"]

                    # 1. Question header (bold)
                    st.markdown(f"### {active_item['question']}")

                    if not res["covered"]:
                        st.info(res["answer"])
                    else:
                        if res["verified"]:
                            st.markdown(
                                '<span class="uc-badge uc-badge-pos">Generated summary: verified</span>',
                                unsafe_allow_html=True,
                            )

                        # 2. SUMMARY section
                        st.markdown('<div class="uc-how-purple" style="margin-top:0.8rem;">SUMMARY</div>', unsafe_allow_html=True)
                        st.write(res["answer"])

                        # 3. KEY OBSERVATIONS (strictly grounded & validated)
                        obs_list = res.get("observations", [])
                        if obs_list:
                            st.markdown('<div class="uc-how-purple">KEY OBSERVATIONS</div>', unsafe_allow_html=True)
                            for bullet in obs_list:
                                st.markdown(f"- {bullet}")

                        # 5. SOURCE ATTRIBUTION (per-question counts as pills)
                        src_counts = res.get("source_counts", {})
                        st.markdown('<div class="uc-how-purple" style="margin-top:0.75rem;">SOURCE ATTRIBUTION</div>', unsafe_allow_html=True)
                        if src_counts:
                            pills = "".join(
                                f'<span class="uc-badge uc-badge-src" style="margin-right:0.35rem; margin-bottom:0.35rem;">'
                                f'{html.escape(SOURCE_DISPLAY_LABELS.get(s_key, s_key))} {cnt:,}</span>'
                                for s_key, cnt in src_counts.items()
                            )
                            st.markdown(f'<div style="margin-bottom:0.75rem;">{pills}</div>', unsafe_allow_html=True)
                        else:
                            st.caption("No matching records.")

                        # 6. SUPPORTING SAMPLE FEEDBACK (up to 3 verified quote cards, scrollable)
                        st.markdown('<div class="uc-how-purple">SUPPORTING SAMPLE FEEDBACK</div>', unsafe_allow_html=True)
                        quotes = res.get("quotes", [])
                        if quotes:
                            q_cards_html = ['<div style="max-height:290px; overflow-y:auto; padding-right:4px;">']
                            for q_item in quotes:
                                src_lbl = SOURCE_DISPLAY_LABELS.get(q_item["source"], q_item["source"])
                                q_cards_html.append(
                                    f'<div class="uc-explorer-card" style="padding:0.7rem 0.85rem; margin-bottom:0.5rem;">'
                                    f'  <div class="uc-badge-row" style="margin-bottom:0.3rem;">'
                                    f'    <span class="uc-badge uc-badge-src">{html.escape(src_lbl)}</span>'
                                    f'    <span class="uc-meta-text">ID: {html.escape(q_item["id"])}</span>'
                                    f'  </div>'
                                    f'  <div class="uc-snippet">"{html.escape(q_item["quote"])}"</div>'
                                    f'</div>'
                                )
                            q_cards_html.append("</div>")
                            st.markdown("".join(q_cards_html), unsafe_allow_html=True)
                        else:
                            st.caption("No verified quotes matched this subset.")

                        st.markdown('<div class="uc-how-purple" style="margin-top:0.65rem;">WHAT THIS CANNOT TELL YOU</div>', unsafe_allow_html=True)
                        st.caption(res["caveat"])

    # ── Tab 5: Feedback Explorer ─────────────────────────────────────────────
    with tab_explorer:
        st.subheader("Feedback Explorer")
        st.caption("Explore customer feedback. Search, filter and inspect individual records.")

        explorer_df = _load_explorer_records()
        cb_by_id = {t["theme_id"]: t for t in codebook_data.get("themes", [])}

        # Dynamic options from dataset
        available_sources = ["All sources"] + sorted(explorer_df["source_label"].unique().tolist())
        theme_options = ["All themes"] + [
            THEME_DISPLAY_LABELS[t["theme_id"]]
            for t in codebook_data.get("themes", [])
            if t["theme_id"] in THEME_DISPLAY_LABELS
        ]
        sentiment_options = ["All sentiment", "Negative", "Neutral", "Positive"]
        available_months = sorted([m for m in explorer_df["year_month"].unique().tolist() if m], reverse=True)
        date_options = ["All dates"] + available_months
        sort_options = [
            "Newest first",
            "Oldest first",
            "Source A–Z",
            "Theme A–Z",
            "Record ID",
        ]

        filter_defaults = {
            "fe_search": "",
            "fe_source": "All sources",
            "fe_theme": "All themes",
            "fe_sentiment": "All sentiment",
            "fe_date_choice": "All dates",
            "fe_sort": "Newest first",
            "fe_page": 1,
        }
        for k, v in filter_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        def _clear_filters() -> None:
            for k, v in filter_defaults.items():
                st.session_state[k] = v
            st.session_state.pop("fe_selected_id", None)

        search_q = st.text_input(
            "Search feedback",
            key="fe_search",
            placeholder="Search feedback text or ID, e.g. technician, pricing, cancellation, UC-001",
        )

        # Five filters in one horizontal row + Reset button on the right
        c_src, c_thm, c_snt, c_dat, c_srt, c_rst = st.columns([1.2, 1.7, 1.0, 1.0, 1.1, 0.7])
        with c_src:
            src_val = st.selectbox("SOURCE", available_sources, key="fe_source")
        with c_thm:
            theme_val = st.selectbox("THEME", theme_options, key="fe_theme")
        with c_snt:
            sent_val = st.selectbox("SENTIMENT", sentiment_options, key="fe_sentiment")
        with c_dat:
            date_choice = st.selectbox("DATE", date_options, key="fe_date_choice")
        with c_srt:
            sort_val = st.selectbox("SORT BY", sort_options, key="fe_sort")
        with c_rst:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            st.button("Reset", on_click=_clear_filters, width="stretch")

        filtered_df = filter_and_sort_explorer(
            explorer_df,
            search_query=search_q,
            source_filter=src_val,
            theme_filter=theme_val,
            sentiment_filter=sent_val,
            date_mode="All dates" if date_choice == "All dates" else "Month and year",
            month_year="" if date_choice == "All dates" else date_choice,
            sort_by=sort_val,
        )

        total_matches = len(filtered_df)
        top_bar_l, top_bar_r = st.columns([3, 1])
        with top_bar_l:
            st.markdown(f"**{total_matches:,}** matching record(s) out of **{len(explorer_df):,}** relevant records")
        with top_bar_r:
            export_cols = [
                "id",
                "source_label",
                "date",
                "rating_display",
                "sentiment",
                "theme_display",
                "category",
                "booking_quality",
                "rebook_status",
                "reason_stated",
                "confidence",
                "relevant",
                "original_feedback",
            ]
            csv_bytes = filtered_df[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export filtered CSV",
                data=csv_bytes,
                file_name="urban_company_filtered_feedback.csv",
                mime="text/csv",
                width="stretch",
                disabled=(total_matches == 0),
            )

        if total_matches == 0:
            st.info(
                "No feedback records match the current filters. Try broadening your search or "
                "clicking Clear All Filters."
            )
        else:
            page_size = 15
            total_pages = max(1, (total_matches + page_size - 1) // page_size)
            if st.session_state["fe_page"] > total_pages:
                st.session_state["fe_page"] = 1

            p_col1, p_col2, p_col3 = st.columns([1, 2, 1])
            with p_col1:
                if st.button("← Previous", disabled=(st.session_state["fe_page"] <= 1), key="fe_prev"):
                    st.session_state["fe_page"] -= 1
                    st.rerun()
            with p_col2:
                page_num = st.number_input(
                    f"Page (1–{total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    step=1,
                    key="fe_page",
                )
            with p_col3:
                if st.button("Next →", disabled=(st.session_state["fe_page"] >= total_pages), key="fe_next"):
                    st.session_state["fe_page"] += 1
                    st.rerun()

            start_idx = (int(page_num) - 1) * page_size
            end_idx = min(start_idx + page_size, total_matches)
            page_df = filtered_df.iloc[start_idx:end_idx]
            st.caption(f"Showing records {start_idx + 1}–{end_idx} of {total_matches:,}")

            list_col, detail_col = st.columns([1.45, 1.15], gap="large")
            with list_col:
                for row in page_df.itertuples(index=False):
                    raw_fb = row.original_feedback
                    snippet_raw = raw_fb if len(raw_fb) <= 220 else raw_fb[:217] + "..."
                    snippet_html = _highlight_terms(snippet_raw, search_q)
                    sent_cls = (
                        "uc-badge-neg"
                        if row.sentiment == "Negative"
                        else ("uc-badge-pos" if row.sentiment == "Positive" else "uc-badge-neu")
                    )
                    date_str = row.date if row.date else "N/A"
                    rating_str = row.rating_display if row.rating_display else "N/A"
                    theme_badges = "".join(
                        f'<span class="uc-badge uc-badge-theme">{html.escape(THEME_DISPLAY_LABELS.get(tid, tid))}</span>'
                        for tid in row.theme_list
                    ) or '<span class="uc-badge uc-badge-theme">No theme assigned</span>'

                    st.markdown(
                        f"""
                        <div class="uc-explorer-card">
                            <div class="uc-badge-row">
                                <span class="uc-badge uc-badge-src">{html.escape(row.source_label)}</span>
                                <span class="uc-badge {sent_cls}">{html.escape(row.sentiment)}</span>
                                {theme_badges}
                            </div>
                            <div class="uc-snippet">{snippet_html}</div>
                            <div class="uc-meta-text" style="margin-top:0.45rem;">
                                <strong>ID:</strong> {html.escape(row.id)} ·
                                <strong>Date:</strong> {html.escape(date_str)} ·
                                <strong>Rating:</strong> {html.escape(rating_str)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button("Inspect record", key=f"inspect_{row.id}"):
                        st.session_state["fe_selected_id"] = row.id

            with detail_col:
                sel_id = st.session_state.get("fe_selected_id")
                if not sel_id or sel_id not in set(filtered_df["id"]):
                    sel_id = page_df.iloc[0]["id"]
                rec = filtered_df[filtered_df["id"] == sel_id].iloc[0]

                with st.container(border=True):
                    st.markdown("### Record Inspection")
                    st.markdown(f"**Record ID:** `{rec['id']}`")
                    d1, d2, d3 = st.columns(3)
                    d1.markdown(f"**Original source:**  \n{rec['source_label']}")
                    d2.markdown(f"**Original date:**  \n{rec['date'] or 'N/A'}")
                    d3.markdown(f"**Original rating:**  \n{rec['rating_display'] or 'N/A'}")

                    st.markdown("**Complete original feedback:**")
                    st.markdown(
                        f'<div style="background:#F9FAFB; border:1px solid #E5E7EB; border-radius:8px; '
                        f'padding:0.85rem; white-space:pre-wrap; font-size:0.93rem;">'
                        f'{_highlight_terms(rec["original_feedback"], search_q)}</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown("**Assigned theme & description:**")
                    if rec["theme_list"]:
                        for tid in rec["theme_list"]:
                            t_meta = cb_by_id.get(tid, {})
                            lbl = THEME_DISPLAY_LABELS.get(tid, tid)
                            desc = t_meta.get("definition", "N/A")
                            st.markdown(f"- **{lbl}:** {desc}")
                    else:
                        st.write("N/A (no codebook theme assigned)")

                    unmet_need_str = rec["next_need_mentioned"].strip() or "not_stated"
                    stated_reason_str = rec["reason_stated"].strip() or "not_stated"
                    conf_str = (
                        rec["confidence"]
                        if rec["confidence"] not in {"", "not_stated", "unknown"}
                        else "N/A"
                    )

                    m_a, m_b, m_c = st.columns(3)
                    m_a.markdown(f"**Sentiment:** {rec['sentiment']}")
                    m_b.markdown(f"**Relevance classification:** `{rec['relevant']}`")
                    m_c.markdown(f"**AI confidence score:** `{conf_str}`")
                    st.markdown(f"**AI-extracted unmet need:** {unmet_need_str}")
                    st.markdown(f"**Stated reason:** {stated_reason_str}")


if __name__ == "__main__":
    main()
