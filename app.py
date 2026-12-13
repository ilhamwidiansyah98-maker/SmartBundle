"""SmartBundle — VisionOS-Inspired Spatial Frosted Bento Dashboard powered by FP-Growth."""

from __future__ import annotations

import base64
import html
import math
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from chatbot_assistant import generate_chat_reply, get_configured_gemini_key
from data_loader import (
    NONE_OPTION,
    ColumnMapping,
    build_basket_matrix,
    generate_csv_template_bytes,
    guess_column_mapping,
    load_uploaded_file,
    preprocess_transactions,
)
from fpgrowth_engine import (
    GOAL_ALL,
    GOAL_COMPANION,
    GOAL_FLAGSHIP,
    build_affinity_matrix,
    compute_basket_profile,
    compute_product_stats,
    deduplicate_symmetric_rules,
    mine_association_rules,
)
from sample_data import generate_sample_ecommerce_data


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
ICON_PATH = ASSETS_DIR / "smartbundle_icon.png"
LOCAL_SAMPLE_XLSX = BASE_DIR / "dataset.xlsx"

# Spatial Frosted Bento Palette (inspired by modern VisionOS glass dashboard)
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#64748B"
ORANGE_ACCENT = "#F97316"
ORANGE_DEEP = "#EA580C"
GREEN_ACCENT = "#22C55E"
ROSE_ACCENT = "#EC4899"
BLUE_ACCENT = "#3B82F6"
TEAL_ACCENT = "#0D9488"

BRAND_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#FED7AA"),
    (0.38, "#FB923C"),
    (0.72, "#EA580C"),
    (1.0, "#1E293B"),
]

_page_icon = str(ICON_PATH) if ICON_PATH.exists() else "📦"
st.set_page_config(
    page_title="SmartBundle | Spatial E-Commerce Analytics",
    page_icon=_page_icon,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def _load_logo_base64(path_str: str) -> str:
    path = Path(path_str)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def inject_custom_styles() -> None:
    """Apply Spatial Frosted Bento Glass styling inspired by modern Apple-style dashboards."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        /* Warm ambient spatial backdrop */
        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(251, 146, 60, 0.18) 0%, transparent 38%),
                radial-gradient(circle at 86% 14%, rgba(59, 130, 246, 0.14) 0%, transparent 35%),
                radial-gradient(circle at 75% 85%, rgba(34, 197, 94, 0.14) 0%, transparent 38%),
                linear-gradient(135deg, #DED7CE 0%, #D2C9BE 52%, #E1DBD3 100%);
            background-attachment: fixed;
            color: #1E293B;
        }
        .main .block-container {
            padding-top: 0.85rem;
            padding-bottom: 5.5rem;
            max-width: 1440px;
        }
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        /* ----------------------------------------------------------
         * 1. Floating Top Pill Navbar (.st-key-sb_topnav)
         * ---------------------------------------------------------- */
        .st-key-sb_topnav {
            position: sticky;
            top: 0.6rem;
            z-index: 900;
            max-width: 960px;
            margin: 0 auto 1rem auto;
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.75);
            border-radius: 999px;
            padding: 0.32rem 0.9rem;
            box-shadow: 0 8px 28px rgba(30, 41, 59, 0.10);
        }
        .sb-navbar-brand {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            white-space: nowrap;
        }
        .sb-navbar-brand img {
            height: 30px;
            width: auto;
            display: block;
        }
        .sb-brand-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #1E293B;
            letter-spacing: -0.02em;
        }
        .sb-brand-title span {
            color: #EA580C;
        }
        .st-key-sb_topnav div[data-testid="stPopover"] > button {
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 999px !important;
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            padding: 0.36rem 0.72rem !important;
            box-shadow: none !important;
            transition: all 0.15s ease !important;
        }
        .st-key-sb_topnav div[data-testid="stPopover"] > button:hover {
            background: rgba(255, 255, 255, 0.9) !important;
            color: #0F172A !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06) !important;
        }
        .sb-nav-status {
            display: flex;
            justify-content: flex-end;
            align-items: center;
        }
        .sb-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: #1E293B;
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(255, 255, 255, 0.9);
            border-radius: 999px;
            padding: 0.28rem 0.72rem;
            white-space: nowrap;
        }
        .sb-status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #22C55E;
            box-shadow: 0 0 6px #22C55E;
        }

        /* ----------------------------------------------------------
         * 2. Main Frosted Spatial Window Shell (.st-key-sb_shell)
         * ---------------------------------------------------------- */
        .st-key-sb_shell {
            background: rgba(246, 243, 238, 0.68);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            border: 1.5px solid rgba(255, 255, 255, 0.65);
            border-radius: 28px;
            padding: 1.35rem;
            box-shadow: 0 24px 60px rgba(30, 41, 59, 0.14);
        }

        /* Greeting Header Row */
        .sb-greet-wrap {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
            margin-bottom: 1.05rem;
        }
        .sb-greet-title {
            font-size: clamp(1.35rem, 2vw, 1.72rem);
            font-weight: 800;
            color: #1E293B;
            margin: 0 0 0.18rem 0;
            letter-spacing: -0.025em;
        }
        .sb-greet-sub {
            font-size: 0.87rem;
            color: #57534E;
            margin: 0;
        }
        .sb-quick-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.78);
            border: 1px solid rgba(255, 255, 255, 0.9);
            border-radius: 999px;
            padding: 0.4rem 0.9rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: #334155;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }

        /* ----------------------------------------------------------
         * 3. Bento Visual KPI Cards (like Calories / Heart Rate / Steps / Sleep)
         * ---------------------------------------------------------- */
        .bento-kpi {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 0.95rem 1rem;
            box-shadow: 0 8px 22px rgba(30, 41, 59, 0.06);
            height: 152px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            margin-bottom: 0.65rem;
        }
        .bento-kpi:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(30, 41, 59, 0.10);
        }
        .bkpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
        }
        .bkpi-label {
            font-size: 0.8rem;
            font-weight: 700;
            color: #475569;
            white-space: nowrap;
        }
        .bkpi-icon {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
            color: #FFFFFF;
            font-weight: 700;
            flex-shrink: 0;
        }
        .bkpi-viz {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 52px;
        }
        .bkpi-bottom {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.35rem;
            flex-wrap: wrap;
        }
        .bkpi-val {
            font-size: clamp(1.1rem, 1.35vw, 1.36rem);
            font-weight: 800;
            color: #0F172A;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }
        .bkpi-unit {
            font-size: 0.72rem;
            font-weight: 600;
            color: #64748B;
        }

        /* ----------------------------------------------------------
         * 4. Tabs & Inner Bento Cards
         * ---------------------------------------------------------- */
        div[data-testid="stTabs"] [role="tablist"] {
            background: rgba(255, 255, 255, 0.65);
            border: 1px solid rgba(255, 255, 255, 0.85);
            border-radius: 999px;
            padding: 0.28rem;
            gap: 0.25rem;
            margin: 0.45rem 0 0.95rem 0;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            padding: 0.45rem 0.95rem;
            font-weight: 600;
            font-size: 0.84rem;
            color: #475569;
            border-radius: 999px;
            border: none;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            color: #0F172A;
            background: rgba(255, 255, 255, 0.75);
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #FFFFFF;
            font-weight: 700;
            background: linear-gradient(135deg, #FB923C 0%, #EA580C 100%);
            box-shadow: 0 4px 12px rgba(234, 88, 12, 0.28);
        }

        /* Bento Bundle Recommendation Cards (White + Featured Vibrant Orange #1 like Diet Plan) */
        .bundle-card {
            background: rgba(255, 255, 255, 0.92);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 1.05rem 1.1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 22px rgba(30, 41, 59, 0.06);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        .bundle-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 26px rgba(30, 41, 59, 0.10);
        }
        .bundle-card.featured {
            background: linear-gradient(135deg, #FB923C 0%, #EA580C 100%);
            border: none;
            color: #FFFFFF;
            box-shadow: 0 12px 28px rgba(234, 88, 12, 0.28);
        }
        .bundle-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.6rem;
        }
        .bundle-pill {
            font-size: 0.71rem;
            font-weight: 700;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            background: #F1F5F9;
            color: #334155;
        }
        .bundle-card.featured .bundle-pill {
            background: rgba(255, 255, 255, 0.94);
            color: #EA580C;
        }
        .bundle-lift-chip {
            font-size: 0.73rem;
            font-weight: 700;
            color: #059669;
            background: #ECFDF5;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
        }
        .bundle-card.featured .bundle-lift-chip {
            background: rgba(255, 255, 255, 0.22);
            color: #FFFFFF;
        }
        .bundle-pair-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.38;
            margin-bottom: 0.65rem;
        }
        .bundle-card.featured .bundle-pair-title {
            color: #FFFFFF;
        }
        .bundle-plus {
            color: #EA580C;
            font-weight: 800;
            margin: 0 0.25rem;
        }
        .bundle-card.featured .bundle-plus {
            color: #FEF3C7;
        }
        .bundle-metrics-line {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #F8FAFC;
            border-radius: 12px;
            padding: 0.48rem 0.7rem;
            margin-bottom: 0.55rem;
            font-size: 0.78rem;
        }
        .bundle-card.featured .bundle-metrics-line {
            background: rgba(255, 255, 255, 0.16);
            color: #FFFFFF;
        }
        .bm-lbl {
            display: block;
            font-size: 0.68rem;
            color: #64748B;
        }
        .bundle-card.featured .bm-lbl {
            color: #FFEDD5;
        }
        .bm-val {
            font-weight: 800;
            color: #0F172A;
        }
        .bundle-card.featured .bm-val {
            color: #FFFFFF;
        }
        .bundle-action {
            font-size: 0.78rem;
            color: #64748B;
            margin: 0;
        }
        .bundle-card.featured .bundle-action {
            color: #FFEDD5;
        }

        /* ----------------------------------------------------------
         * 5. Right Dark Smoked Glass Panel (.st-key-sb_right_panel)
         * ---------------------------------------------------------- */
        .st-key-sb_right_panel {
            background: rgba(34, 37, 44, 0.84);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 24px;
            padding: 1.15rem;
            color: #F8FAFC;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.22);
        }
        .rp-profile {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding-bottom: 0.9rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.10);
            margin-bottom: 0.9rem;
        }
        .rp-avatar {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.94);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 6px;
            flex-shrink: 0;
        }
        .rp-avatar img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }
        .rp-name {
            font-size: 0.96rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0;
        }
        .rp-handle {
            font-size: 0.76rem;
            color: #94A3B8;
            margin: 0.08rem 0 0 0;
        }
        .rp-stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 0.7rem 0.5rem;
            text-align: center;
            margin-bottom: 1rem;
        }
        .rp-stat-num {
            font-size: 1rem;
            font-weight: 800;
            color: #FFFFFF;
            display: block;
        }
        .rp-stat-lbl {
            font-size: 0.69rem;
            color: #94A3B8;
        }
        .rp-sec-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #E2E8F0;
            margin: 0.25rem 0 0.55rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .rp-sec-sub {
            font-size: 0.72rem;
            color: #FB923C;
            font-weight: 600;
        }
        .rp-prod-row {
            margin-bottom: 0.55rem;
        }
        .rp-prod-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            color: #E2E8F0;
            margin-bottom: 0.2rem;
        }
        .rp-prod-track {
            width: 100%;
            height: 5px;
            background: rgba(255, 255, 255, 0.12);
            border-radius: 999px;
            overflow: hidden;
        }
        .rp-prod-fill {
            height: 100%;
            background: linear-gradient(90deg, #FB923C, #22C55E);
            border-radius: 999px;
        }
        .rp-sched-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 14px;
            padding: 0.65rem 0.75rem;
            margin-bottom: 0.55rem;
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .rp-sched-badge {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, #FB923C, #EA580C);
            color: #FFFFFF;
            font-weight: 800;
            font-size: 0.78rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .rp-sched-badge.alt {
            background: linear-gradient(135deg, #22C55E, #0D9488);
        }
        .rp-sched-title {
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.3;
        }
        .rp-sched-meta {
            font-size: 0.7rem;
            color: #CBD5E1;
            margin-top: 0.12rem;
        }

        /* Guide & Headings */
        .guide-card {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 16px;
            padding: 0.9rem 1rem;
            height: 100%;
            margin-bottom: 0.65rem;
            box-shadow: 0 4px 14px rgba(30, 41, 59, 0.04);
        }
        .guide-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.22rem;
        }
        .guide-desc {
            font-size: 0.8rem;
            color: #64748B;
            line-height: 1.45;
            margin: 0;
        }
        .section-heading {
            font-size: 1.04rem;
            font-weight: 800;
            color: #1E293B;
            margin: 0.15rem 0 0.1rem 0;
        }
        .section-caption {
            font-size: 0.82rem;
            color: #64748B;
            margin-bottom: 0.75rem;
        }

        /* ----------------------------------------------------------
         * 6. Isolated Floating AI Chatbot FAB (.st-key-sb_fab_chat)
         * ---------------------------------------------------------- */
        .st-key-sb_fab_chat {
            position: fixed !important;
            bottom: 66px !important;
            right: 24px !important;
            z-index: 9999 !important;
            width: auto !important;
        }
        .st-key-sb_fab_chat div[data-testid="stPopover"] > button {
            border-radius: 999px !important;
            padding: 0.68rem 1.3rem !important;
            background: linear-gradient(135deg, #FB923C 0%, #EA580C 100%) !important;
            color: #FFFFFF !important;
            border: 2px solid rgba(255, 255, 255, 0.9) !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            box-shadow: 0 10px 26px rgba(234, 88, 12, 0.36) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease !important;
        }
        .st-key-sb_fab_chat div[data-testid="stPopover"] > button:hover {
            transform: translateY(-2px) scale(1.03) !important;
            box-shadow: 0 14px 32px rgba(234, 88, 12, 0.45) !important;
        }
        div[data-testid="stPopoverBody"] {
            width: min(410px, 92vw) !important;
            border-radius: 18px !important;
            border: 1px solid #E2E8F0 !important;
            background-color: #FFFFFF !important;
            box-shadow: 0 18px 44px rgba(15, 23, 42, 0.18) !important;
        }
        .fab-chat-header {
            background: linear-gradient(120deg, #1E293B 0%, #EA580C 100%);
            color: #FFFFFF;
            border-radius: 12px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .fab-chat-title {
            font-size: 0.9rem;
            font-weight: 700;
            margin: 0 0 0.1rem 0;
        }
        .fab-chat-sub {
            font-size: 0.74rem;
            color: #FFEDD5;
            margin: 0;
        }
        @media (max-width: 900px) {
            .st-key-sb_shell {
                padding: 0.9rem;
                border-radius: 20px;
            }
            .sb-nav-status {
                justify-content: flex-start;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_currency(value: float | int, use_idr: bool) -> str:
    """Format numeric price cleanly for either IDR or international decimal currencies."""
    if pd.isna(value):
        return "-"
    if use_idr:
        formatted = f"{float(value):,.0f}".replace(",", ".")
        return f"Rp {formatted}"
    return f"{float(value):,.2f}"


@st.cache_data(show_spinner=False)
def get_sample_dataframe() -> pd.DataFrame:
    return generate_sample_ecommerce_data()


@st.cache_data(show_spinner=False)
def get_local_excel_dataframe(path_str: str) -> pd.DataFrame:
    return pd.read_excel(path_str)


@st.cache_data(show_spinner=False)
def run_cached_preprocessing(
    raw_df: pd.DataFrame,
    invoice_col: str,
    product_col: str,
    quantity_col: str,
    price_col: str,
    date_col: str,
    remove_cancelled: bool,
    remove_non_positive: bool,
):
    mapping = ColumnMapping(
        invoice=invoice_col,
        product=product_col,
        quantity=None if quantity_col == NONE_OPTION else quantity_col,
        unit_price=None if price_col == NONE_OPTION else price_col,
        invoice_date=None if date_col == NONE_OPTION else date_col,
    )
    clean_df, stats = preprocess_transactions(
        raw_df=raw_df,
        mapping=mapping,
        remove_cancelled=remove_cancelled,
        remove_non_positive=remove_non_positive,
    )
    basket_df, total_unique_before_cap = build_basket_matrix(clean_df)
    product_stats = compute_product_stats(clean_df)
    basket_profile = compute_basket_profile(basket_df, clean_df)
    return clean_df, stats, basket_df, total_unique_before_cap, product_stats, basket_profile


@st.cache_data(show_spinner=False)
def run_cached_fpgrowth(
    basket_df: pd.DataFrame,
    product_stats: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: int,
):
    return mine_association_rules(
        basket_df=basket_df,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        product_stats=product_stats,
    )


def _apply_chart_theme(fig: go.Figure, height: int = 355) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT_DARK, size=12),
        title_font=dict(size=14, color=TEXT_DARK),
        paper_bgcolor="rgba(255,255,255,0.92)",
        plot_bgcolor="rgba(255,255,255,0.92)",
        margin=dict(l=16, r=16, t=46, b=16),
        xaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0", tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0", tickfont=dict(color=TEXT_MUTED)),
    )
    return fig


def build_scatter_chart(rules_df: pd.DataFrame) -> go.Figure:
    """Create interactive Support vs Confidence scatter plot colored and sized by Lift."""
    plot_df = rules_df.copy()
    plot_df["Support (%)"] = plot_df["Support"] * 100
    plot_df["Confidence (%)"] = plot_df["Confidence"] * 100

    fig = px.scatter(
        plot_df,
        x="Support (%)",
        y="Confidence (%)",
        size="Lift",
        color="Lift",
        hover_name="Aturan",
        custom_data=["Kategori Strategi", "Lift", "Support (%)", "Confidence (%)", "Zhang Metric"],
        color_continuous_scale=BRAND_COLORSCALE,
        size_max=22,
        title="Peta Kekuatan Aturan: Support vs. Confidence",
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Kategori: %{customdata[0]}<br>"
            "Support: %{customdata[2]:.2f}%<br>"
            "Confidence: %{customdata[3]:.1f}%<br>"
            "Lift: %{customdata[1]:.2f}x<br>"
            "Zhang's Metric: %{customdata[4]:.2f}<extra></extra>"
        ),
        marker=dict(line=dict(width=1, color=TEXT_DARK), opacity=0.88),
    )
    _apply_chart_theme(fig, height=355)
    fig.update_layout(
        xaxis_title="Support (% Keranjang)",
        yaxis_title="Confidence (% Peluang Beli)",
        coloraxis_colorbar=dict(title="Lift"),
    )
    return fig


def build_top_lift_bar_chart(rules_df: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Create horizontal bar chart of top product pairs sorted by Lift."""
    top_df = rules_df.sort_values(by=["Lift", "Confidence"], ascending=[False, False]).head(top_n).copy()
    top_df["Label"] = top_df["Aturan"].apply(lambda s: s if len(s) <= 38 else f"{s[:35]}...")
    top_df["Confidence (%)"] = top_df["Confidence"] * 100
    top_df["Support (%)"] = top_df["Support"] * 100
    top_df = top_df.iloc[::-1]

    fig = px.bar(
        top_df,
        x="Lift",
        y="Label",
        orientation="h",
        color="Confidence (%)",
        custom_data=["Aturan", "Kategori Strategi", "Support (%)", "Confidence (%)", "Lift"],
        color_continuous_scale=BRAND_COLORSCALE,
        title=f"Top {len(top_df)} Pasangan Produk (Lift)",
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Strategi: %{customdata[1]}<br>"
            "Lift: %{customdata[4]:.2f}x<br>"
            "Confidence: %{customdata[3]:.1f}%<br>"
            "Support: %{customdata[2]:.2f}%<extra></extra>"
        ),
        marker_line_width=0,
    )
    _apply_chart_theme(fig, height=355)
    fig.update_layout(
        xaxis_title="Nilai Lift",
        yaxis_title="",
        coloraxis_colorbar=dict(title="Conf (%)"),
    )
    return fig


def build_network_graph(rules_df: pd.DataFrame, max_edges: int = 20) -> go.Figure:
    """Create an interactive circular Product Affinity Network graph using Plotly."""
    pair_rules = rules_df[
        (rules_df["antecedents_set"].str.len() == 1) & (rules_df["consequents_set"].str.len() == 1)
    ].head(max_edges)

    fig = go.Figure()
    if pair_rules.empty:
        _apply_chart_theme(fig, height=380)
        fig.update_layout(
            title="Jaringan Asosiasi Produk",
            annotations=[dict(text="Tidak ada aturan 1-ke-1 untuk ditampilkan.", showarrow=False, font=dict(color=TEXT_MUTED))],
        )
        return fig

    nodes = sorted(str(x) for x in set(pair_rules["Produk Awal"]).union(set(pair_rules["Produk Rekomendasi"])))
    n_nodes = len(nodes)
    pos = {
        node: (
            math.cos(2 * math.pi * idx / max(n_nodes, 1)),
            math.sin(2 * math.pi * idx / max(n_nodes, 1)),
        )
        for idx, node in enumerate(nodes)
    }

    degree: dict[str, int] = {node: 0 for node in nodes}
    for _, r in pair_rules.iterrows():
        src, dst = str(r["Produk Awal"]), str(r["Produk Rekomendasi"])
        degree[src] += 1
        degree[dst] += 1
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        lift_val = float(r["Lift"])
        width = min(max(1.4, lift_val * 0.42), 5.0)
        edge_color = "rgba(249, 115, 22, 0.55)" if lift_val >= 3.0 else "rgba(59, 130, 246, 0.34)"
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=edge_color),
                hoverinfo="text",
                text=f"{src} -> {dst}<br>Lift: {lift_val:.2f}x | Conf: {r['Confidence']*100:.1f}%",
                showlegend=False,
            )
        )

    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    node_sizes = [18 + degree[n] * 4 for n in nodes]
    max_deg = max(degree.values()) if degree else 1
    node_colors = [ORANGE_ACCENT if degree[n] >= max_deg * 0.65 else BLUE_ACCENT for n in nodes]
    short_labels = [n if len(n) <= 18 else f"{n[:16]}.." for n in nodes]
    hover_texts = [f"<b>{n}</b><br>Terhubung ke {degree[n]} aturan utama" for n in nodes]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=short_labels,
            textposition="top center",
            textfont=dict(size=10, color=TEXT_DARK),
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(size=node_sizes, color=node_colors, line=dict(width=2, color="#FFFFFF")),
            showlegend=False,
        )
    )
    _apply_chart_theme(fig, height=380)
    fig.update_layout(
        title=f"Jaringan Keterkaitan Produk (Top {len(pair_rules)})",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.42, 1.42]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.36, 1.36]),
    )
    return fig


def build_affinity_heatmap(matrix: pd.DataFrame) -> go.Figure:
    """Create a Lift heatmap matrix for top paired products."""
    fig = px.imshow(
        matrix.round(2),
        color_continuous_scale=BRAND_COLORSCALE,
        aspect="auto",
        labels=dict(x="Maka Beli", y="Jika Beli", color="Lift"),
        title="Heatmap Nilai Lift Antar Produk",
    )
    _apply_chart_theme(fig, height=380)
    return fig


def _svg_bars(color: str) -> str:
    heights = [18, 28, 22, 36, 30, 42, 26, 38]
    bars = "".join(
        f"<rect x='{idx * 12}' y='{44 - h}' width='6' height='{h}' rx='3' fill='{color}' opacity='{0.45 + (idx % 2) * 0.45:.2f}'/>"
        for idx, h in enumerate(heights)
    )
    return f"<svg width='92' height='46' viewBox='0 0 92 46' fill='none'>{bars}</svg>"


def _svg_wave(color: str) -> str:
    return (
        f"<svg width='110' height='44' viewBox='0 0 110 44' fill='none'>"
        f"<path d='M2 24 H22 L30 10 L38 36 L47 16 L55 30 L64 20 L74 24 H108' "
        f"stroke='{color}' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/>"
        f"</svg>"
    )


def _svg_ring(pct: float, color: str) -> str:
    clamped = max(0.0, min(pct, 100.0))
    radius = 19
    circ = 2 * math.pi * radius
    offset = circ * (1.0 - clamped / 100.0)
    return (
        f"<svg width='52' height='52' viewBox='0 0 52 52'>"
        f"<circle cx='26' cy='26' r='{radius}' stroke='#E2E8F0' stroke-width='5' fill='none'/>"
        f"<circle cx='26' cy='26' r='{radius}' stroke='{color}' stroke-width='5' fill='none' "
        f"stroke-linecap='round' stroke-dasharray='{circ:.1f}' stroke-dashoffset='{offset:.1f}' transform='rotate(-90 26 26)'/>"
        f"<text x='26' y='30' text-anchor='middle' font-size='11' font-weight='800' fill='#0F172A'>{clamped:.0f}%</text>"
        f"</svg>"
    )


def render_bento_kpi_row(
    stats: Any,
    basket_profile: dict[str, Any],
    filtered_rules: pd.DataFrame,
    basket_cols_count: int,
    use_idr: bool,
    avg_order_value: float,
) -> None:
    """Render 4-5 VisionOS-style bento KPI cards with mini SVG visuals."""
    avg_lift = float(filtered_rules["Lift"].mean()) if not filtered_rules.empty else 0.0
    multi_pct = float(basket_profile.get("multi_item_pct", 0.0))
    avg_uplift = (
        float(filtered_rules["Potensi Kenaikan AOV (%)"].mean())
        if (not filtered_rules.empty and filtered_rules["Potensi Kenaikan AOV (%)"].notna().any())
        else np.nan
    )

    cards = [
        {
            "label": "Total Transaksi",
            "icon": "🧾",
            "icon_bg": ORANGE_ACCENT,
            "viz": _svg_bars(ORANGE_ACCENT),
            "val": f"{stats.unique_invoices:,}",
            "unit": f"{multi_pct:.0f}% ≥2 item",
        },
        {
            "label": "Produk Unik",
            "icon": "📦",
            "icon_bg": ROSE_ACCENT,
            "viz": _svg_wave(ROSE_ACCENT),
            "val": f"{basket_cols_count:,}",
            "unit": f"{stats.unique_products:,} SKU",
        },
        {
            "label": "Aturan Asosiasi",
            "icon": "🔗",
            "icon_bg": GREEN_ACCENT,
            "viz": _svg_ring(min(100.0, len(filtered_rules) * 1.1) if len(filtered_rules) > 0 else 0.0, GREEN_ACCENT),
            "val": f"{len(filtered_rules):,}",
            "unit": f"Lift {avg_lift:.1f}x" if not filtered_rules.empty else "0 rules",
        },
    ]

    if stats.has_price:
        cards.append(
            {
                "label": "Rata-rata AOV",
                "icon": "💰",
                "icon_bg": BLUE_ACCENT,
                "viz": _svg_bars(BLUE_ACCENT),
                "val": format_currency(avg_order_value, use_idr),
                "unit": f"+{avg_uplift:.0f}% / bundle" if pd.notna(avg_uplift) else "keranjang",
            }
        )
    else:
        cards.append(
            {
                "label": "Rata-rata Lift",
                "icon": "📈",
                "icon_bg": BLUE_ACCENT,
                "viz": _svg_bars(BLUE_ACCENT),
                "val": f"{avg_lift:.2f}x" if not filtered_rules.empty else "-",
                "unit": "kekuatan",
            }
        )

    cols = st.columns(len(cards), gap="small")
    for col, c in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="bento-kpi">
                    <div class="bkpi-top">
                        <span class="bkpi-label">{c['label']}</span>
                        <span class="bkpi-icon" style="background:{c['icon_bg']};">{c['icon']}</span>
                    </div>
                    <div class="bkpi-viz">{c['viz']}</div>
                    <div class="bkpi-bottom">
                        <span class="bkpi-val">{c['val']}</span>
                        <span class="bkpi-unit">{c['unit']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_bundle_cards(filtered_rules: pd.DataFrame, has_price: bool, use_idr: bool) -> None:
    """Render bento bundle cards with featured #1 vibrant orange card (like Diet Plan reference)."""
    top_bundles = filtered_rules.head(6)
    cols_per_row = 3

    for start_idx in range(0, len(top_bundles), cols_per_row):
        chunk = top_bundles.iloc[start_idx : start_idx + cols_per_row]
        cols = st.columns(cols_per_row, gap="small")
        for offset, (col, (_, row)) in enumerate(zip(cols, chunk.iterrows()), start=1):
            rank_num = start_idx + offset
            is_featured = rank_num == 1
            card_cls = "bundle-card featured" if is_featured else "bundle-card"
            goal = str(row["Kategori Strategi"])
            short_goal = "Flagship" if goal == GOAL_FLAGSHIP else "Stok Pendamping"

            ant_safe = html.escape(str(row["Produk Awal"]))
            cons_safe = html.escape(str(row["Produk Rekomendasi"]))
            conf_pct = float(row["Confidence"]) * 100
            action_cue = (
                "Jadikan paket promo utama etalase."
                if goal == GOAL_FLAGSHIP
                else "Tawarkan sebagai add-on di checkout."
            )

            if has_price and pd.notna(row["Saran Harga Bundle"]):
                third_lbl = "Harga Paket"
                third_val = format_currency(row["Saran Harga Bundle"], use_idr)
            else:
                third_lbl = "Support"
                third_val = f"{row['Support']*100:.1f}%"

            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div>
                            <div class="bundle-top">
                                <span class="bundle-pill">Paket #{rank_num} &bull; {short_goal}</span>
                                <span class="bundle-lift-chip">Lift {row['Lift']:.1f}x</span>
                            </div>
                            <div class="bundle-pair-title">
                                {ant_safe}<span class="bundle-plus">+</span>{cons_safe}
                            </div>
                            <div class="bundle-metrics-line">
                                <div><span class="bm-lbl">Peluang</span><span class="bm-val">{conf_pct:.0f}%</span></div>
                                <div><span class="bm-lbl">Zhang</span><span class="bm-val">{row['Zhang Metric']:.2f}</span></div>
                                <div><span class="bm-lbl">{third_lbl}</span><span class="bm-val">{third_val}</span></div>
                            </div>
                        </div>
                        <p class="bundle-action">{action_cue}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_bundle_simulator(
    rules_df: pd.DataFrame,
    product_stats: pd.DataFrame,
    has_price: bool,
    use_idr: bool,
) -> None:
    """Interactive simulator allowing visitors to build & evaluate custom bundles for any product."""
    st.markdown("<div class='section-heading'>Simulator Paket Bundling</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-caption'>Pilih produk utama, pendamping, dan diskon untuk memperkirakan tambahan omzet bulanan.</div>",
        unsafe_allow_html=True,
    )

    candidate_anchors = sorted(
        {str(item) for tup in rules_df["antecedents_set"] for item in tup}
    )
    if not candidate_anchors:
        st.info("Belum ada produk utama dengan aturan asosiasi aktif.")
        return

    sim_col1, sim_col2, sim_col3 = st.columns([1.35, 0.85, 0.85])
    with sim_col1:
        anchor_product = st.selectbox(
            "1. Produk Utama (Anchor Product)",
            options=candidate_anchors,
            index=0,
        )

    matched = rules_df[
        rules_df["antecedents_set"].apply(lambda s: anchor_product in s)
    ].sort_values(by=["Confidence", "Lift"], ascending=[False, False]).reset_index(drop=True)

    if matched.empty:
        st.info(f"Tidak ada aturan asosiasi yang berawal dari '{anchor_product}' pada threshold saat ini.")
        return

    with sim_col2:
        discount_pct = st.slider(
            "2. Diskon Bundling (%)",
            min_value=0,
            max_value=30,
            value=10,
            step=1,
        )
    with sim_col3:
        monthly_buyers = st.number_input(
            "3. Pembeli / Bulan",
            min_value=10,
            max_value=10000,
            value=100,
            step=10,
        )

    companion_options = matched["Produk Rekomendasi"].tolist()
    chosen_comp = st.selectbox(
        "Pilih Produk Pendamping",
        options=companion_options,
        index=0,
    )
    top_match = matched[matched["Produk Rekomendasi"] == chosen_comp].iloc[0]

    conf_rate = float(top_match["Confidence"])
    est_bundle_buyers = int(round(monthly_buyers * conf_rate))

    price_lookup = (
        dict(zip(product_stats["Product"], product_stats["avg_price"]))
        if has_price and not product_stats.empty
        else {}
    )
    anchor_price = float(price_lookup.get(anchor_product, np.nan))
    comp_price = float(
        sum(price_lookup.get(i, np.nan) for i in top_match["consequents_set"])
    ) if price_lookup else np.nan

    if has_price and pd.notna(anchor_price) and pd.notna(comp_price):
        normal_sum = anchor_price + comp_price
        bundle_final_price = normal_sum * (1 - discount_pct / 100)
        extra_per_bundle = max(0.0, bundle_final_price - anchor_price)
        monthly_extra_rev = est_bundle_buyers * extra_per_bundle

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pendamping", chosen_comp if len(chosen_comp) <= 18 else f"{chosen_comp[:16]}..")
        m2.metric("Harga Paket", format_currency(bundle_final_price, use_idr), f"Normal {format_currency(normal_sum, use_idr)}", delta_color="off")
        m3.metric("Konversi Bundle", f"{est_bundle_buyers} order", f"Conf {conf_rate*100:.0f}%", delta_color="off")
        m4.metric("Tambahan Omzet", format_currency(monthly_extra_rev, use_idr), f"+{format_currency(extra_per_bundle, use_idr)}/order", delta_color="normal")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Pendamping", chosen_comp)
        m2.metric("Konversi Bundle", f"{est_bundle_buyers} dari {monthly_buyers}", f"Conf {conf_rate*100:.1f}%", delta_color="off")
        m3.metric("Lift Asosiasi", f"{top_match['Lift']:.2f}x", f"Zhang {top_match['Zhang Metric']:.2f}", delta_color="off")


def render_dm2_metric_guide() -> None:
    """Render concise educational guide for Data Mining 2 evaluation metrics."""
    st.markdown("<div class='section-heading'>Panduan Metrik Evaluasi (Data Mining 2)</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-caption'>Ringkasan arti tiap metrik untuk membaca kekuatan aturan FP-Growth.</div>",
        unsafe_allow_html=True,
    )
    guides = [
        ("1. Support", "Seberapa sering dua produk dibeli bersama dari total transaksi."),
        ("2. Confidence", "Peluang pembeli produk A ikut membeli produk B (ideal ≥ 30%)."),
        ("3. Lift", "Kekuatan asosiasi dibanding kebetulan (> 1.0 positif, ≥ 2.0 kuat)."),
        ("4. Leverage", "Selisih frekuensi bersama aktual terhadap kondisi independen."),
        ("5. Conviction", "Ketergantungan arah A → B (nilai > 1.5 berarti arah rekomendasi solid)."),
        ("6. Zhang's Metric", "Skor koreksi bias produk populer (-1 s/d +1, makin dekat +1 makin kuat)."),
    ]
    for idx in range(0, len(guides), 3):
        cols = st.columns(3)
        for col, (title, desc) in zip(cols, guides[idx : idx + 3]):
            with col:
                st.markdown(
                    f"""
                    <div class="guide-card">
                        <div class="guide-title">{title}</div>
                        <p class="guide-desc">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_right_dark_panel(
    icon_b64: str,
    source_label: str,
    stats: Any,
    product_stats: pd.DataFrame,
    filtered_rules: pd.DataFrame,
    has_price: bool,
    use_idr: bool,
) -> None:
    """Render right-hand dark smoked glass panel (matching reference layout)."""
    avg_lift = float(filtered_rules["Lift"].mean()) if not filtered_rules.empty else 0.0
    avatar_html = (
        f"<div class='rp-avatar'><img src='data:image/png;base64,{icon_b64}' alt='SmartBundle'/></div>"
        if icon_b64
        else "<div class='rp-avatar'>📦</div>"
    )
    st.markdown(
        f"""
        <div class="rp-profile">
            {avatar_html}
            <div>
                <div class="rp-name">SmartBundle Store</div>
                <div class="rp-handle">{html.escape(source_label)} &bull; {stats.clean_rows:,} baris</div>
            </div>
        </div>
        <div class="rp-stats-grid">
            <div><span class="rp-stat-num">{stats.unique_invoices:,}</span><span class="rp-stat-lbl">Invoice</span></div>
            <div><span class="rp-stat-num">{stats.unique_products:,}</span><span class="rp-stat-lbl">SKU Unik</span></div>
            <div><span class="rp-stat-num">{avg_lift:.1f}x</span><span class="rp-stat-lbl">Avg Lift</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Popular Products mini progress bars
    st.markdown(
        "<div class='rp-sec-title'><span>Produk Paling Laris</span><span class='rp-sec-sub'>Top 4</span></div>",
        unsafe_allow_html=True,
    )
    if not product_stats.empty:
        max_supp = max(float(product_stats["support_pct"].max()), 1.0)
        for _, prow in product_stats.head(4).iterrows():
            pname = str(prow["Product"])
            short_p = pname if len(pname) <= 24 else f"{pname[:22]}.."
            supp_val = float(prow["support_pct"])
            bar_w = min(100.0, (supp_val / max_supp) * 100.0)
            st.markdown(
                f"""
                <div class="rp-prod-row">
                    <div class="rp-prod-head">
                        <span>{html.escape(short_p)}</span>
                        <span><b>{supp_val:.0f}%</b></span>
                    </div>
                    <div class="rp-prod-track">
                        <div class="rp-prod-fill" style="width:{bar_w:.1f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Scheduled / Ready-to-Run Bundles list (like Scheduled panel in reference)
    st.markdown(
        "<div class='rp-sec-title' style='margin-top:0.85rem;'><span>Paket Siap Promo</span><span class='rp-sec-sub'>Prioritas</span></div>",
        unsafe_allow_html=True,
    )
    if filtered_rules.empty:
        st.caption("Belum ada paket lolos threshold saat ini.")
    else:
        for idx, (_, r) in enumerate(filtered_rules.head(3).iterrows(), start=1):
            ant = str(r["Produk Awal"])
            cons = str(r["Produk Rekomendasi"])
            pair_txt = f"{ant} + {cons}"
            if len(pair_txt) > 36:
                pair_txt = f"{pair_txt[:33]}..."
            badge_cls = "rp-sched-badge" if idx % 2 == 1 else "rp-sched-badge alt"
            price_meta = (
                format_currency(r["Saran Harga Bundle"], use_idr)
                if (has_price and pd.notna(r["Saran Harga Bundle"]))
                else f"Conf {r['Confidence']*100:.0f}%"
            )
            st.markdown(
                f"""
                <div class="rp-sched-card">
                    <div class="{badge_cls}">#{idx}</div>
                    <div>
                        <div class="rp-sched-title">{html.escape(pair_txt)}</div>
                        <div class="rp-sched-meta">Lift {r['Lift']:.1f}x &bull; {price_meta}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_floating_chatbot_fab(
    source_label: str,
    stats: Any,
    basket_profile: dict[str, Any],
    product_stats: pd.DataFrame,
    rules_df: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    use_idr: bool,
    avg_order_value: float,
) -> None:
    """Render isolated Floating Action Button (FAB) chatbot in bottom-right corner."""
    st.session_state.setdefault(
        "smartbundle_chat_history",
        [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **Asisten AI SmartBundle**. Tanya rekomendasi paket bundling, "
                    "produk terlaris, atau arti metrik FP-Growth langsung dari data aktif Anda."
                ),
            }
        ],
    )

    with st.container(key="sb_fab_chat"):
        with st.popover("✨ Tanya AI"):
            st.markdown(
                """
                <div class="fab-chat-header">
                    <div class="fab-chat-title">✨ Asisten AI SmartBundle</div>
                    <div class="fab-chat-sub">Konsultasi strategi bundling &amp; data aktif</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Pengaturan Gemini API Key (Opsional)", expanded=False):
                user_gemini_key = st.text_input(
                    "Google Gemini API Key",
                    type="password",
                    placeholder="Kosongkan untuk Analis Lokal gratis",
                    help="Isi API Key Google Gemini jika ingin jawaban AI generatif.",
                    key="gemini_api_key",
                )
            secrets_obj = st.secrets if hasattr(st, "secrets") else None
            api_key = get_configured_gemini_key(user_gemini_key, secrets_obj)
            st.caption("Mode: Gemini AI (gemini-2.5-flash)" if api_key else "Mode: Analis Lokal (Gratis Tanpa API Key)")

            quick_prompts = [
                ("Top 5 Bundle", "Apa 5 rekomendasi bundling terbaik untuk menaikkan AOV?"),
                ("Perputaran Stok", "Paket apa yang cocok untuk mempercepat perputaran stok?"),
                ("Produk Terlaris", "Produk apa yang paling laris di dataset ini?"),
                ("Arti Metrik", "Jelaskan arti Lift, Confidence, dan Zhang's Metric"),
            ]
            triggered_prompt: str | None = None
            row1_c1, row1_c2 = st.columns(2)
            if row1_c1.button(quick_prompts[0][0], width="stretch", key="qp_top_bundle"):
                triggered_prompt = quick_prompts[0][1]
            if row1_c2.button(quick_prompts[1][0], width="stretch", key="qp_stok"):
                triggered_prompt = quick_prompts[1][1]

            row2_c1, row2_c2 = st.columns(2)
            if row2_c1.button(quick_prompts[2][0], width="stretch", key="qp_laris"):
                triggered_prompt = quick_prompts[2][1]
            if row2_c2.button(quick_prompts[3][0], width="stretch", key="qp_metrik"):
                triggered_prompt = quick_prompts[3][1]

            with st.container(height=245):
                chat_placeholder = st.empty()

            with st.form("smartbundle_bubble_form", clear_on_submit=True):
                f_c1, f_c2 = st.columns([0.74, 0.26])
                typed_question = f_c1.text_input(
                    "Tanya SmartBundle",
                    placeholder="Ketik pertanyaan atau nama produk...",
                    label_visibility="collapsed",
                )
                submitted = f_c2.form_submit_button("Kirim", width="stretch")

            active_question = triggered_prompt or (
                typed_question.strip() if submitted and typed_question.strip() else None
            )
            if active_question:
                history_before = list(st.session_state["smartbundle_chat_history"])
                st.session_state["smartbundle_chat_history"].append({"role": "user", "content": active_question})
                reply_text, used_mode = generate_chat_reply(
                    question=active_question,
                    history=history_before,
                    source_label=source_label,
                    stats=stats,
                    basket_profile=basket_profile,
                    product_stats=product_stats,
                    rules_df=rules_df,
                    min_support=min_support,
                    min_confidence=min_confidence,
                    min_lift=min_lift,
                    use_idr=use_idr,
                    avg_order_value=avg_order_value,
                    api_key=api_key,
                )
                full_reply = f"{reply_text}\n\n*Sumber: {used_mode}*"
                st.session_state["smartbundle_chat_history"].append({"role": "assistant", "content": full_reply})

            with chat_placeholder.container():
                for msg in st.session_state["smartbundle_chat_history"]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            if st.button("Reset Percakapan", width="stretch", key="reset_bubble_chat_btn"):
                st.session_state["smartbundle_chat_history"] = [
                    {
                        "role": "assistant",
                        "content": "Riwayat percakapan direset. Silakan ajukan pertanyaan baru.",
                    }
                ]
                st.rerun()


def _init_threshold_state() -> None:
    st.session_state.setdefault("min_support_val", 0.020)
    st.session_state.setdefault("min_confidence_val", 0.30)
    st.session_state.setdefault("min_lift_val", 1.20)
    st.session_state.setdefault("max_len_val", 3)


def main() -> None:
    inject_custom_styles()
    _init_threshold_state()
    icon_b64 = _load_logo_base64(str(ICON_PATH))

    # ------------------------------------------------------------------
    # 1. Floating Frosted Top Navigation Pill
    # ------------------------------------------------------------------
    with st.container(key="sb_topnav"):
        nav_columns = st.columns([1.35, 0.72, 0.85, 0.80, 0.72, 1.55], gap="small", vertical_alignment="center")
        brand_nav, data_nav, mapping_nav, analysis_nav, filters_nav, status_nav = nav_columns

        with brand_nav:
            if icon_b64:
                st.markdown(
                    f"""
                    <div class="sb-navbar-brand">
                        <img src="data:image/png;base64,{icon_b64}" alt="SmartBundle"/>
                        <span class="sb-brand-title">Smart<span>Bundle</span></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='sb-navbar-brand'><span class='sb-brand-title'>Smart<span>Bundle</span></span></div>",
                    unsafe_allow_html=True,
                )

        with data_nav:
            with st.popover("Data", use_container_width=True):
                st.markdown("#### Sumber Data Transaksi")
                source_options = ["Dataset Sampel (Default)", "Upload File CSV / Excel"]
                if LOCAL_SAMPLE_XLSX.exists():
                    source_options.append("Dataset Lokal (dataset.xlsx)")

                data_source = st.radio(
                    "Pilih sumber data",
                    options=source_options,
                    index=0,
                    label_visibility="collapsed",
                    key="data_source",
                )

                st.download_button(
                    label="Unduh Template CSV",
                    data=generate_csv_template_bytes(),
                    file_name="template_transaksi_smartbundle.csv",
                    mime="text/csv",
                    width="stretch",
                    help="Acuan format kolom jika ingin mengunggah data transaksi toko Anda sendiri.",
                    key="download_template_csv",
                )

                raw_df: pd.DataFrame | None = None
                source_label = "Dataset Sampel"

                if data_source == "Dataset Sampel (Default)":
                    raw_df = get_sample_dataframe()
                elif data_source == "Dataset Lokal (dataset.xlsx)":
                    raw_df = get_local_excel_dataframe(str(LOCAL_SAMPLE_XLSX))
                    source_label = "dataset.xlsx"
                else:
                    uploaded_file = st.file_uploader(
                        "Unggah data transaksi (.csv / .xlsx)",
                        type=["csv", "xlsx", "xls"],
                        help="Minimal memiliki kolom ID Transaksi (InvoiceNo) dan Nama Produk.",
                        key="uploaded_transactions",
                    )
                    if uploaded_file is not None:
                        try:
                            raw_df = load_uploaded_file(uploaded_file)
                            source_label = uploaded_file.name
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Gagal memuat file: {exc}")
                            st.stop()
                    else:
                        st.info("Unggah file CSV/Excel atau pilih Dataset Sampel.")
                        st.stop()

                if raw_df is None or raw_df.empty:
                    st.warning("Dataset kosong atau tidak memiliki baris data.")
                    st.stop()

        cols = list(raw_df.columns)
        guessed = guess_column_mapping(raw_df)
        optional_cols = [NONE_OPTION] + cols

        with mapping_nav:
            with st.popover("Pemetaan", use_container_width=True):
                st.markdown("#### Pemetaan Kolom")
                invoice_col = st.selectbox(
                    "Kolom InvoiceNo (ID Keranjang) *",
                    options=cols,
                    index=cols.index(guessed["invoice"]) if guessed["invoice"] in cols else 0,
                    key="invoice_column",
                )
                product_col = st.selectbox(
                    "Kolom Produk / Description *",
                    options=cols,
                    index=cols.index(guessed["product"]) if guessed["product"] in cols else min(1, len(cols) - 1),
                    key="product_column",
                )
                quantity_col = st.selectbox(
                    "Kolom Quantity (Opsional)",
                    options=optional_cols,
                    index=optional_cols.index(guessed["quantity"]) if guessed["quantity"] in optional_cols else 0,
                    key="quantity_column",
                )
                price_col = st.selectbox(
                    "Kolom UnitPrice / Harga (Opsional)",
                    options=optional_cols,
                    index=optional_cols.index(guessed["unit_price"]) if guessed["unit_price"] in optional_cols else 0,
                    key="price_column",
                )
                date_col = st.selectbox(
                    "Kolom InvoiceDate / Tanggal (Opsional)",
                    options=optional_cols,
                    index=optional_cols.index(guessed["invoice_date"]) if guessed["invoice_date"] in optional_cols else 0,
                    key="date_column",
                )

                with st.expander("Opsi Pembersihan Data", expanded=False):
                    remove_cancelled = st.checkbox(
                        "Hapus invoice dibatalkan (awalan 'C')",
                        value=True,
                        key="remove_cancelled",
                    )
                    remove_non_positive = st.checkbox(
                        "Hapus Quantity / Harga <= 0",
                        value=True,
                        key="remove_non_positive",
                    )

        with analysis_nav:
            with st.popover("Analisis", use_container_width=True):
                st.markdown("#### Parameter FP-Growth")
                p1, p2, p3 = st.columns(3)
                if p1.button("Longgar", width="stretch", help="Support 0.010, Conf 0.20, Lift 1.05"):
                    st.session_state["min_support_val"] = 0.010
                    st.session_state["min_confidence_val"] = 0.20
                    st.session_state["min_lift_val"] = 1.05
                if p2.button("Seimbang", width="stretch", help="Support 0.020, Conf 0.30, Lift 1.20"):
                    st.session_state["min_support_val"] = 0.020
                    st.session_state["min_confidence_val"] = 0.30
                    st.session_state["min_lift_val"] = 1.20
                if p3.button("Ketat", width="stretch", help="Support 0.040, Conf 0.50, Lift 1.80"):
                    st.session_state["min_support_val"] = 0.040
                    st.session_state["min_confidence_val"] = 0.50
                    st.session_state["min_lift_val"] = 1.80

                min_support = st.slider(
                    "Minimum Support",
                    min_value=0.005,
                    max_value=0.200,
                    step=0.005,
                    format="%.3f",
                    key="min_support_val",
                )
                min_confidence = st.slider(
                    "Minimum Confidence",
                    min_value=0.10,
                    max_value=0.90,
                    step=0.05,
                    format="%.2f",
                    key="min_confidence_val",
                )
                min_lift = st.slider(
                    "Minimum Lift",
                    min_value=1.00,
                    max_value=5.00,
                    step=0.10,
                    format="%.2f",
                    key="min_lift_val",
                )
                max_len = st.slider(
                    "Maksimum Item per Paket",
                    min_value=2,
                    max_value=4,
                    step=1,
                    key="max_len_val",
                )

    # ------------------------------------------------------------------
    # Preprocessing & FP-Growth Execution
    # ------------------------------------------------------------------
    try:
        clean_df, stats, basket_df, total_unique_before_cap, product_stats, basket_profile = run_cached_preprocessing(
            raw_df=raw_df,
            invoice_col=invoice_col,
            product_col=product_col,
            quantity_col=quantity_col,
            price_col=price_col,
            date_col=date_col,
            remove_cancelled=remove_cancelled,
            remove_non_positive=remove_non_positive,
        )
    except ValueError as err:
        st.error(f"Validasi pemetaan kolom gagal: {err}")
        st.stop()

    if clean_df.empty or basket_df.empty:
        st.warning(
            "Tidak ada transaksi valid tersisa setelah pembersihan data. "
            "Periksa pemetaan kolom atau matikan opsi pembersihan data pada menu Pemetaan."
        )
        st.stop()

    with st.spinner("Menjalankan algoritma FP-Growth..."):
        frequent_itemsets, rules_df = run_cached_fpgrowth(
            basket_df=basket_df,
            product_stats=product_stats,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            max_len=max_len,
        )

    with filters_nav:
        with st.popover("Filter", use_container_width=True):
            st.markdown("#### Filter Hasil")
            dedup_pairs = st.checkbox(
                "1 arah terbaik per pasangan",
                value=True,
                help="Menghindari aturan bolak-balik (A->B dan B->A).",
                key="deduplicate_pairs",
            )
            available_products = sorted(str(p) for p in clean_df["Product"].dropna().unique())
            selected_products = st.multiselect(
                "Fokus Produk Tertentu",
                options=available_products,
                default=[],
                placeholder="Semua produk...",
                key="focused_products",
            )
            bundle_goal = st.radio(
                "Tujuan Strategi Bundling",
                options=[GOAL_ALL, GOAL_FLAGSHIP, GOAL_COMPANION],
                index=0,
                key="bundle_goal",
            )

    with status_nav:
        st.markdown(
            f"""
            <div class="sb-nav-status">
                <span class="sb-status-pill">
                    <span class="sb-status-dot"></span>
                    {html.escape(source_label)} &bull; {stats.unique_invoices:,} invoice
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Apply deduplication & business filters
    filtered_rules = deduplicate_symmetric_rules(rules_df) if (dedup_pairs and not rules_df.empty) else rules_df.copy()
    if not filtered_rules.empty:
        if selected_products:
            selected_set = set(selected_products)
            mask = filtered_rules.apply(
                lambda r: bool(selected_set & (set(r["antecedents_set"]) | set(r["consequents_set"]))),
                axis=1,
            )
            filtered_rules = filtered_rules.loc[mask].copy()

        if bundle_goal != GOAL_ALL:
            filtered_rules = filtered_rules[filtered_rules["Kategori Strategi"] == bundle_goal].copy()

    # Currency display style
    use_idr = False
    avg_order_value = np.nan
    if stats.has_price and "LineTotal" in clean_df.columns:
        median_price = float(clean_df["UnitPrice"].median())
        use_idr = median_price >= 500
        avg_order_value = float(clean_df.groupby("InvoiceNo")["LineTotal"].sum().mean())

    # ------------------------------------------------------------------
    # 2. Spatial Bento Shell: Left Main Workspace + Right Dark Glass Panel
    # ------------------------------------------------------------------
    with st.container(key="sb_shell"):
        left_col, right_col = st.columns([2.28, 1.0], gap="large")

        with left_col:
            st.markdown(
                f"""
                <div class="sb-greet-wrap">
                    <div>
                        <h1 class="sb-greet-title">Strategi Bundling &amp; Optimasi AOV</h1>
                        <p class="sb-greet-sub">Pantau peluang cross-selling toko online Anda secara real-time dengan FP-Growth.</p>
                    </div>
                    <div class="sb-quick-chip">
                        <span class="sb-status-dot"></span>
                        <span>{len(filtered_rules):,} Aturan Siap Pakai</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if total_unique_before_cap > basket_df.shape[1]:
                st.info(
                    f"Dataset memiliki {total_unique_before_cap:,} SKU unik. Analisis difokuskan pada "
                    f"{basket_df.shape[1]} produk terpopuler agar komputasi tetap cepat."
                )

            # Bento Visual KPI Cards
            render_bento_kpi_row(
                stats=stats,
                basket_profile=basket_profile,
                filtered_rules=filtered_rules,
                basket_cols_count=basket_df.shape[1],
                use_idr=use_idr,
                avg_order_value=avg_order_value,
            )

            if rules_df.empty:
                st.warning(
                    "### Belum Ada Aturan Asosiasi yang Lolos Threshold\n"
                    f"Pengaturan saat ini (**Min. Support = {min_support:.3f}**, **Min. Confidence = {min_confidence:.2f}**, "
                    f"**Min. Lift = {min_lift:.2f}**) menghasilkan **{len(frequent_itemsets)} frequent itemset**, namun **0 aturan bundling**.\n\n"
                    "Buka menu **Analisis** di atas lalu pilih preset **Longgar**, atau turunkan **Minimum Support / Confidence**."
                )

            # 4 Main Analytical Tabs
            tab_bundle, tab_visual, tab_eda, tab_rules = st.tabs(
                [
                    "Rekomendasi & Simulator",
                    "Peta Asosiasi & Jaringan",
                    "Eksplorasi Keranjang (EDA)",
                    "Tabel Aturan & Panduan",
                ]
            )

            with tab_bundle:
                if filtered_rules.empty:
                    st.info(
                        "Tidak ada aturan yang cocok dengan filter saat ini. "
                        "Pilih **Semua Rekomendasi** di menu **Filter** atau longgarkan threshold di menu **Analisis**."
                    )
                else:
                    render_bundle_cards(filtered_rules, has_price=stats.has_price, use_idr=use_idr)
                    st.divider()
                    render_bundle_simulator(
                        rules_df=filtered_rules,
                        product_stats=product_stats,
                        has_price=stats.has_price,
                        use_idr=use_idr,
                    )

            with tab_visual:
                if filtered_rules.empty:
                    st.info("Grafik asosiasi akan tampil setelah minimal 1 aturan asosiasi lolos filter.")
                else:
                    v1, v2 = st.columns([1.05, 0.95], gap="small")
                    with v1:
                        st.plotly_chart(build_scatter_chart(filtered_rules), width="stretch")
                    with v2:
                        st.plotly_chart(build_top_lift_bar_chart(filtered_rules, top_n=8), width="stretch")

                    n1, n2 = st.columns(2, gap="small")
                    with n1:
                        st.plotly_chart(build_network_graph(filtered_rules, max_edges=20), width="stretch")
                    with n2:
                        affinity_mat = build_affinity_matrix(filtered_rules, max_items=10)
                        if not affinity_mat.empty:
                            st.plotly_chart(build_affinity_heatmap(affinity_mat), width="stretch")
                        else:
                            st.info("Heatmap keterkaitan memerlukan aturan pasangan 1-ke-1.")

            with tab_eda:
                e1, e2, e3, e4 = st.columns(4, gap="small")
                e1.metric("Item / Keranjang", f"{basket_profile['avg_basket_size']:.2f}")
                e2.metric("Multi-Item", f"{basket_profile['multi_item_count']:,}", f"{basket_profile['multi_item_pct']:.0f}%", delta_color="off")
                e3.metric("1 Item Saja", f"{basket_profile['single_item_count']:,}")
                e4.metric("Itemsets", f"{len(frequent_itemsets):,}")

                eda_c1, eda_c2 = st.columns(2, gap="small")
                with eda_c1:
                    size_df = basket_profile["size_distribution"]
                    if not size_df.empty:
                        fig_size = px.bar(
                            size_df,
                            x="Ukuran Keranjang",
                            y="Jumlah Transaksi",
                            text="Jumlah Transaksi",
                            color_discrete_sequence=[ORANGE_ACCENT],
                            title="Distribusi Ukuran Keranjang",
                        )
                        fig_size.update_traces(textposition="outside", marker_line_width=0)
                        _apply_chart_theme(fig_size, height=340)
                        st.plotly_chart(fig_size, width="stretch")

                with eda_c2:
                    top_items_df = product_stats.head(10).iloc[::-1]
                    if not top_items_df.empty:
                        fig_top = px.bar(
                            top_items_df,
                            x="support_pct",
                            y="Product",
                            orientation="h",
                            color="support_pct",
                            color_continuous_scale=BRAND_COLORSCALE,
                            title="Top 10 Produk Terlaris (% Support)",
                            labels={"support_pct": "Support (%)", "Product": ""},
                        )
                        fig_top.update_traces(marker_line_width=0)
                        _apply_chart_theme(fig_top, height=340)
                        fig_top.update_layout(coloraxis_showscale=False)
                        st.plotly_chart(fig_top, width="stretch")

                daily_trend = basket_profile["daily_trend"]
                if isinstance(daily_trend, pd.DataFrame) and not daily_trend.empty and len(daily_trend) > 1:
                    fig_trend = px.area(
                        daily_trend,
                        x="Tanggal",
                        y="Transaksi",
                        line_shape="spline",
                        color_discrete_sequence=[ORANGE_ACCENT],
                        title="Tren Transaksi Harian",
                    )
                    _apply_chart_theme(fig_trend, height=280)
                    st.plotly_chart(fig_trend, width="stretch")

                with st.expander("Log Pembersihan Data & Pratinjau", expanded=False):
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Baris Mentah", f"{stats.raw_rows:,}")
                    q2.metric("Baris Kosong", f"{stats.dropped_missing:,}")
                    q3.metric("Invoice Batal", f"{stats.dropped_cancelled:,}")
                    q4.metric("Qty / Harga <= 0", f"{stats.dropped_non_positive:,}")
                    st.dataframe(clean_df.head(50), width="stretch", hide_index=True)

            with tab_rules:
                if filtered_rules.empty:
                    st.info("Belum ada aturan untuk ditampilkan di tabel.")
                else:
                    header_col, export_col = st.columns([0.76, 0.24])
                    with header_col:
                        st.markdown("<div class='section-heading'>Tabel Lengkap Aturan Asosiasi</div>", unsafe_allow_html=True)
                        st.markdown(
                            "<div class='section-caption'>Klik judul kolom untuk mengurutkan berdasarkan Lift, Confidence, atau Zhang's Metric.</div>",
                            unsafe_allow_html=True,
                        )

                    table_df = filtered_rules.copy()
                    table_df["Support (%)"] = table_df["Support"] * 100
                    table_df["Confidence (%)"] = table_df["Confidence"] * 100

                    ordered_cols = [
                        "Produk Awal",
                        "Produk Rekomendasi",
                        "Kategori Strategi",
                        "Kekuatan",
                        "Support (%)",
                        "Confidence (%)",
                        "Lift",
                        "Leverage",
                        "Conviction",
                        "Zhang Metric",
                    ]
                    if stats.has_price:
                        ordered_cols.append("Saran Harga Bundle")
                    ordered_cols.append("Interpretasi Bisnis")

                    with export_col:
                        csv_text = table_df[ordered_cols].to_csv(index=False) or ""
                        csv_bytes = csv_text.encode("utf-8-sig")
                        st.download_button(
                            label="Unduh Aturan (.csv)",
                            data=csv_bytes,
                            file_name="smartbundle_association_rules.csv",
                            mime="text/csv",
                            width="stretch",
                        )

                    col_config: dict[str, Any] = {
                        "Produk Awal": st.column_config.TextColumn("Produk Awal", width="medium"),
                        "Produk Rekomendasi": st.column_config.TextColumn("Rekomendasi", width="medium"),
                        "Kategori Strategi": st.column_config.TextColumn("Strategi", width="medium"),
                        "Kekuatan": st.column_config.TextColumn("Kekuatan", width="small"),
                        "Support (%)": st.column_config.NumberColumn("Support (%)", format="%.2f%%"),
                        "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", format="%.1f%%"),
                        "Lift": st.column_config.NumberColumn("Lift", format="%.2fx"),
                        "Leverage": st.column_config.NumberColumn("Leverage", format="%.4f"),
                        "Conviction": st.column_config.NumberColumn("Conviction", format="%.2f"),
                        "Zhang Metric": st.column_config.NumberColumn("Zhang's Metric", format="%.2f"),
                        "Interpretasi Bisnis": st.column_config.TextColumn("Interpretasi Bisnis", width="large"),
                    }
                    if stats.has_price:
                        col_config["Saran Harga Bundle"] = st.column_config.NumberColumn(
                            "Harga Paket",
                            format="Rp %,.0f" if use_idr else "%.2f",
                        )

                    st.dataframe(
                        table_df[ordered_cols],
                        width="stretch",
                        hide_index=True,
                        column_config=col_config,
                        height=380,
                    )

                st.divider()
                render_dm2_metric_guide()

        # Right Column: Dark Smoked Glass Panel
        with right_col:
            with st.container(key="sb_right_panel"):
                render_right_dark_panel(
                    icon_b64=icon_b64,
                    source_label=source_label,
                    stats=stats,
                    product_stats=product_stats,
                    filtered_rules=filtered_rules,
                    has_price=stats.has_price,
                    use_idr=use_idr,
                )

    # ------------------------------------------------------------------
    # 3. Isolated Floating AI Chatbot FAB (Bottom-Right Corner)
    # ------------------------------------------------------------------
    render_floating_chatbot_fab(
        source_label=source_label,
        stats=stats,
        basket_profile=basket_profile,
        product_stats=product_stats,
        rules_df=filtered_rules,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        use_idr=use_idr,
        avg_order_value=avg_order_value,
    )


if __name__ == "__main__":
    main()
