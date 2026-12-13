"""SmartBundle — Interactive E-Commerce Product Bundling Dashboard powered by FP-Growth."""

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
LOGO_PATH = ASSETS_DIR / "smartbundle_logo.png"
LOCAL_SAMPLE_XLSX = BASE_DIR / "dataset.xlsx"

# Warm Editorial Analytics Palette (aligned with SmartBundle Navy + Emerald logo)
BG_CANVAS = "#F7F6F2"
SURFACE_CARD = "#FFFFFF"
SURFACE_PLOT = "#FCFCFA"
BORDER_SUBTLE = "#E6E4DD"
TEXT_PRIMARY = "#1C2430"
TEXT_MUTED = "#5F6B7A"
NAVY_PRIMARY = "#1A2E4C"
SLATE_BLUE = "#3B6E8C"
EMERALD_PRIMARY = "#0E9F6E"
EMERALD_DARK = "#057A55"

BRAND_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#D9EFE6"),
    (0.38, "#6BC2A4"),
    (0.72, "#1A7F64"),
    (1.0, "#1A2E4C"),
]

_page_icon = str(ICON_PATH) if ICON_PATH.exists() else "📦"
st.set_page_config(
    page_title="SmartBundle | Strategi Bundling & Analitik E-Commerce",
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
    """Apply clean, warm editorial product-analytics styling without generic AI templates."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background-color: #F7F6F2;
            color: #1C2430;
        }
        .main .block-container {
            padding-top: 0.75rem;
            padding-bottom: 5.5rem;
            max-width: 1360px;
        }
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        /* ----------------------------------------------------------
         * 1. Isolated Sticky Top Navbar (.st-key-sb_topnav)
         * ---------------------------------------------------------- */
        .st-key-sb_topnav {
            position: sticky;
            top: 0.5rem;
            z-index: 900;
            background-color: #FFFFFF;
            border: 1px solid #E6E4DD;
            border-radius: 12px;
            padding: 0.35rem 0.9rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 10px rgba(28, 36, 48, 0.05);
        }
        .sb-navbar-brand {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            white-space: nowrap;
        }
        .sb-navbar-brand img {
            height: 32px;
            width: auto;
            display: block;
        }
        .sb-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #1A2E4C;
            letter-spacing: -0.02em;
        }
        .sb-brand-title span {
            color: #0E9F6E;
        }
        .st-key-sb_topnav div[data-testid="stPopover"] > button {
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 8px !important;
            color: #374151 !important;
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            padding: 0.4rem 0.75rem !important;
            box-shadow: none !important;
            transition: background-color 0.14s ease, color 0.14s ease !important;
        }
        .st-key-sb_topnav div[data-testid="stPopover"] > button:hover {
            background-color: #F3F2ED !important;
            color: #1A2E4C !important;
        }
        .sb-nav-status {
            display: flex;
            justify-content: flex-end;
            align-items: center;
        }
        .sb-status-text {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-size: 0.79rem;
            font-weight: 500;
            color: #4B5563;
            background-color: #F7F6F2;
            border: 1px solid #E6E4DD;
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            white-space: nowrap;
        }
        .sb-status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #0E9F6E;
            display: inline-block;
        }

        /* ----------------------------------------------------------
         * 2. Clean Editorial Page Header (No generic AI hero banner)
         * ---------------------------------------------------------- */
        .sb-page-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.5rem;
            flex-wrap: wrap;
            padding: 0.2rem 0.1rem 1rem 0.1rem;
            border-bottom: 1px solid #E6E4DD;
            margin-bottom: 1.15rem;
        }
        .sb-page-kicker {
            font-size: 0.76rem;
            font-weight: 600;
            color: #057A55;
            margin: 0 0 0.25rem 0;
        }
        h1.sb-page-title {
            font-size: clamp(1.45rem, 2.2vw, 1.85rem);
            font-weight: 700;
            color: #1A2E4C !important;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.025em;
            line-height: 1.2;
        }
        .sb-page-desc {
            font-size: 0.91rem;
            color: #5F6B7A;
            margin: 0;
            max-width: 680px;
            line-height: 1.5;
        }
        .sb-head-meta {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            font-size: 0.81rem;
            color: #5F6B7A;
            white-space: nowrap;
        }
        .sb-head-meta strong {
            color: #1C2430;
        }

        /* ----------------------------------------------------------
         * 3. Unified KPI Strip (.st-key-sb_kpi_strip)
         * ---------------------------------------------------------- */
        .st-key-sb_kpi_strip {
            background-color: #FFFFFF;
            border: 1px solid #E6E4DD;
            border-radius: 12px;
            padding: 0.45rem 0.75rem;
            margin-bottom: 0.85rem;
        }
        .st-key-sb_kpi_strip div[data-testid="column"]:not(:first-child) div[data-testid="stMetric"] {
            border-left: 1px solid #ECEAE3;
            padding-left: 1rem;
        }
        div[data-testid="stMetric"] {
            background: transparent;
            border: none;
            padding: 0.45rem 0.35rem;
            box-shadow: none;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            color: #5F6B7A;
            font-weight: 500;
            margin-bottom: 0.15rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: clamp(1.12rem, 1.45vw, 1.42rem);
            color: #1C2430;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            line-height: 1.25;
        }
        div[data-testid="stMetricValue"] > div {
            overflow: visible;
            text-overflow: clip;
            white-space: nowrap;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.77rem;
            font-weight: 500;
        }

        /* Quiet Natural Summary Note */
        .sb-summary-note {
            display: flex;
            align-items: baseline;
            gap: 0.6rem;
            padding: 0.55rem 0.85rem;
            background-color: #F1EFE9;
            border-radius: 8px;
            margin-bottom: 1.15rem;
            font-size: 0.86rem;
            color: #374151;
            line-height: 1.45;
        }
        .sb-summary-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #0E9F6E;
            flex-shrink: 0;
            position: relative;
            top: -1px;
        }

        /* Clean Underline Tabs */
        div[data-testid="stTabs"] [role="tablist"] {
            background: transparent;
            border-bottom: 1px solid #E6E4DD;
            gap: 0.5rem;
            padding: 0;
            margin-bottom: 1rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            padding: 0.55rem 0.85rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #5F6B7A;
            background: transparent;
            border: none;
            border-bottom: 2px solid transparent;
            border-radius: 0;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            color: #1A2E4C;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #1A2E4C;
            font-weight: 700;
            background: transparent;
            border-bottom: 2px solid #0E9F6E;
        }

        /* Editorial Bundle Cards */
        .bundle-card {
            background-color: #FFFFFF;
            border: 1px solid #E6E4DD;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.85rem;
            transition: border-color 0.15s ease;
        }
        .bundle-card:hover {
            border-color: #9CA3AF;
        }
        .bundle-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.65rem;
        }
        .bundle-rank {
            font-size: 0.74rem;
            font-weight: 700;
            color: #5F6B7A;
        }
        .tag-flagship {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 6px;
            background-color: #EEF2F7;
            color: #1A2E4C;
        }
        .tag-companion {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.14rem 0.5rem;
            border-radius: 6px;
            background-color: #ECFDF5;
            color: #057A55;
        }
        .bundle-pair-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: #1C2430;
            line-height: 1.4;
            margin-bottom: 0.65rem;
        }
        .bundle-plus {
            color: #0E9F6E;
            font-weight: 700;
            margin: 0 0.25rem;
        }
        .bundle-stats-row {
            display: flex;
            justify-content: space-between;
            padding: 0.5rem 0;
            border-top: 1px solid #F1EFE9;
            border-bottom: 1px solid #F1EFE9;
            margin-bottom: 0.55rem;
            font-size: 0.79rem;
        }
        .bstat-label {
            color: #6B7280;
            display: block;
            font-size: 0.71rem;
        }
        .bstat-val {
            color: #1C2430;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }
        .bstat-val.green {
            color: #057A55;
        }
        .bundle-action {
            font-size: 0.79rem;
            color: #5F6B7A;
            margin: 0;
        }

        /* Guide Cards */
        .guide-card {
            background-color: #FFFFFF;
            border: 1px solid #E6E4DD;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
            margin-bottom: 0.65rem;
        }
        .guide-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #1A2E4C;
            margin-bottom: 0.22rem;
        }
        .guide-desc {
            font-size: 0.81rem;
            color: #5F6B7A;
            line-height: 1.45;
            margin: 0;
        }
        .section-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1A2E4C;
            margin: 0.25rem 0 0.1rem 0;
        }
        .section-caption {
            font-size: 0.84rem;
            color: #5F6B7A;
            margin-bottom: 0.8rem;
        }

        /* ----------------------------------------------------------
         * 4. Isolated Floating AI Chatbot FAB (.st-key-sb_fab_chat)
         *    Positioned above Streamlit Cloud's bottom-right Manage App bar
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
            padding: 0.62rem 1.2rem !important;
            background-color: #1A2E4C !important;
            color: #FFFFFF !important;
            border: 1px solid #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            box-shadow: 0 8px 22px rgba(26, 46, 76, 0.26) !important;
        }
        .st-key-sb_fab_chat div[data-testid="stPopover"] > button:hover {
            background-color: #0E9F6E !important;
            border-color: #057A55 !important;
        }
        div[data-testid="stPopoverBody"] {
            width: min(410px, 92vw) !important;
            border-radius: 12px !important;
            border: 1px solid #E6E4DD !important;
            background-color: #FFFFFF !important;
            box-shadow: 0 14px 36px rgba(28, 36, 48, 0.16) !important;
        }
        .fab-chat-header {
            border-bottom: 1px solid #E6E4DD;
            padding-bottom: 0.5rem;
            margin-bottom: 0.55rem;
        }
        .fab-chat-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #1A2E4C;
            margin: 0 0 0.1rem 0;
        }
        .fab-chat-sub {
            font-size: 0.75rem;
            color: #5F6B7A;
            margin: 0;
        }
        @media (max-width: 768px) {
            .st-key-sb_kpi_strip div[data-testid="column"]:not(:first-child) div[data-testid="stMetric"] {
                border-left: none;
                padding-left: 0.35rem;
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


def _apply_chart_theme(fig: go.Figure, height: int = 385) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="DM Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        title_font=dict(size=14, color=NAVY_PRIMARY),
        paper_bgcolor=SURFACE_CARD,
        plot_bgcolor=SURFACE_PLOT,
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(gridcolor="#EFECE6", zerolinecolor="#E6E4DD", tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(gridcolor="#EFECE6", zerolinecolor="#E6E4DD", tickfont=dict(color=TEXT_MUTED)),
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
        size_max=24,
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
        marker=dict(line=dict(width=1, color=NAVY_PRIMARY), opacity=0.86),
    )
    _apply_chart_theme(fig, height=385)
    fig.update_layout(
        xaxis_title="Support (% Keranjang)",
        yaxis_title="Confidence (% Peluang Beli Lanjutan)",
        coloraxis_colorbar=dict(title="Lift"),
    )
    return fig


def build_top_lift_bar_chart(rules_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create horizontal bar chart of top product pairs sorted by Lift."""
    top_df = rules_df.sort_values(by=["Lift", "Confidence"], ascending=[False, False]).head(top_n).copy()
    top_df["Label"] = top_df["Aturan"].apply(lambda s: s if len(s) <= 44 else f"{s[:41]}...")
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
        title=f"Top {len(top_df)} Pasangan Produk berdasarkan Lift",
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
    _apply_chart_theme(fig, height=385)
    fig.update_layout(
        xaxis_title="Nilai Lift",
        yaxis_title="",
        coloraxis_colorbar=dict(title="Conf (%)"),
    )
    return fig


def build_network_graph(rules_df: pd.DataFrame, max_edges: int = 24) -> go.Figure:
    """Create an interactive circular Product Affinity Network graph using Plotly."""
    pair_rules = rules_df[
        (rules_df["antecedents_set"].str.len() == 1) & (rules_df["consequents_set"].str.len() == 1)
    ].head(max_edges)

    fig = go.Figure()
    if pair_rules.empty:
        _apply_chart_theme(fig, height=420)
        fig.update_layout(
            title="Jaringan Asosiasi Produk (Memerlukan aturan 1-ke-1)",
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
        edge_color = "rgba(14, 159, 110, 0.56)" if lift_val >= 3.0 else "rgba(26, 46, 76, 0.28)"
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
    node_colors = [EMERALD_PRIMARY if degree[n] >= max_deg * 0.65 else NAVY_PRIMARY for n in nodes]
    short_labels = [n if len(n) <= 20 else f"{n[:18]}.." for n in nodes]
    hover_texts = [f"<b>{n}</b><br>Terhubung ke {degree[n]} aturan utama" for n in nodes]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=short_labels,
            textposition="top center",
            textfont=dict(size=10, color=TEXT_PRIMARY),
            hovertext=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color="#FFFFFF"),
            ),
            showlegend=False,
        )
    )
    _apply_chart_theme(fig, height=420)
    fig.update_layout(
        title=f"Jaringan Keterkaitan Produk (Top {len(pair_rules)} Hubungan)",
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
        labels=dict(x="Produk Rekomendasi (Maka Beli)", y="Produk Awal (Jika Beli)", color="Lift"),
        title="Heatmap Nilai Lift Antar Produk (1-ke-1)",
    )
    _apply_chart_theme(fig, height=420)
    return fig


def render_bundle_cards(filtered_rules: pd.DataFrame, has_price: bool, use_idr: bool) -> None:
    """Render clean, editorial bundle recommendation cards in a 3-column grid."""
    top_bundles = filtered_rules.head(6)
    cols_per_row = 3

    for start_idx in range(0, len(top_bundles), cols_per_row):
        chunk = top_bundles.iloc[start_idx : start_idx + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, (col, (_, row)) in enumerate(zip(cols, chunk.iterrows()), start=1):
            rank_num = start_idx + offset
            goal = str(row["Kategori Strategi"])
            is_flagship = goal == GOAL_FLAGSHIP
            short_goal = "Flagship" if is_flagship else "Stok Pendamping"
            tag_cls = "tag-flagship" if is_flagship else "tag-companion"

            ant_safe = html.escape(str(row["Produk Awal"]))
            cons_safe = html.escape(str(row["Produk Rekomendasi"]))
            conf_pct = float(row["Confidence"]) * 100
            action_cue = (
                "Jadikan paket promo utama di etalase."
                if is_flagship
                else "Tawarkan sebagai add-on di keranjang."
            )

            price_block = ""
            if has_price and pd.notna(row["Saran Harga Bundle"]):
                bundle_txt = format_currency(row["Saran Harga Bundle"], use_idr)
                uplift_pct = row["Potensi Kenaikan AOV (%)"]
                uplift_txt = f"+{uplift_pct:.0f}%" if pd.notna(uplift_pct) else "-"
                price_block = (
                    f"<div><span class='bstat-label'>Harga Paket</span>"
                    f"<span class='bstat-val green'>{bundle_txt} ({uplift_txt})</span></div>"
                )
            else:
                price_block = (
                    f"<div><span class='bstat-label'>Support</span>"
                    f"<span class='bstat-val'>{row['Support'] * 100:.1f}%</span></div>"
                )

            with col:
                st.markdown(
                    f"""
                    <div class="bundle-card">
                        <div>
                            <div class="bundle-top">
                                <span class="bundle-rank">Rekomendasi #{rank_num}</span>
                                <span class="{tag_cls}">{short_goal}</span>
                            </div>
                            <div class="bundle-pair-title">
                                {ant_safe}<span class="bundle-plus">+</span>{cons_safe}
                            </div>
                            <div class="bundle-stats-row">
                                <div><span class="bstat-label">Peluang</span><span class="bstat-val">{conf_pct:.0f}%</span></div>
                                <div><span class="bstat-label">Lift</span><span class="bstat-val">{row['Lift']:.1f}x</span></div>
                                {price_block}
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
            "3. Pembeli Produk Utama / Bulan",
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
        m1.metric("Pendamping", chosen_comp if len(chosen_comp) <= 20 else f"{chosen_comp[:18]}..")
        m2.metric("Harga Paket", format_currency(bundle_final_price, use_idr), f"Normal {format_currency(normal_sum, use_idr)}", delta_color="off")
        m3.metric("Konversi Bundle", f"{est_bundle_buyers} order", f"Conf {conf_rate*100:.0f}% (Lift {top_match['Lift']:.1f}x)", delta_color="off")
        m4.metric("Tambahan Omzet", format_currency(monthly_extra_rev, use_idr), f"+{format_currency(extra_per_bundle, use_idr)}/order", delta_color="normal")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Pendamping", chosen_comp)
        m2.metric("Konversi Bundle", f"{est_bundle_buyers} dari {monthly_buyers}", f"Conf {conf_rate*100:.1f}%", delta_color="off")
        m3.metric("Lift Asosiasi", f"{top_match['Lift']:.2f}x", f"Zhang {top_match['Zhang Metric']:.2f}", delta_color="off")

    with st.expander(f"Lihat semua ({len(matched)}) kandidat pendamping untuk {anchor_product}", expanded=False):
        sim_view = matched[["Produk Awal", "Produk Rekomendasi", "Kategori Strategi", "Confidence", "Lift", "Zhang Metric"]].copy()
        sim_view["Confidence (%)"] = (sim_view["Confidence"] * 100).round(1)
        st.dataframe(
            sim_view[["Produk Awal", "Produk Rekomendasi", "Kategori Strategi", "Confidence (%)", "Lift", "Zhang Metric"]],
            width="stretch",
            hide_index=True,
        )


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
                    "Halo! Saya **Asisten SmartBundle**. Tanya rekomendasi paket bundling, "
                    "produk terlaris, atau arti metrik FP-Growth langsung dari data aktif Anda."
                ),
            }
        ],
    )

    with st.container(key="sb_fab_chat"):
        with st.popover("💬 Tanya AI"):
            st.markdown(
                """
                <div class="fab-chat-header">
                    <div class="fab-chat-title">Asisten Analitik SmartBundle</div>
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

            with st.container(height=250):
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
    # 1. Isolated Sticky Top Navigation Bar
    # ------------------------------------------------------------------
    with st.container(key="sb_topnav"):
        nav_columns = st.columns([1.45, 0.72, 0.82, 0.78, 0.72, 1.55], gap="small", vertical_alignment="center")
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
                <span class="sb-status-text">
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
    # 2. Clean Editorial Page Header
    # ------------------------------------------------------------------
    clean_rows_fmt = f"{stats.clean_rows:,}".replace(",", ".")
    st.markdown(
        f"""
        <div class="sb-page-head">
            <div>
                <div class="sb-page-kicker">Analitik Keranjang Belanja &bull; FP-Growth</div>
                <h1 class="sb-page-title">Strategi Bundling &amp; Optimasi AOV</h1>
                <p class="sb-page-desc">
                    Identifikasi pasangan produk yang sering dibeli bersamaan untuk menyusun paket promo
                    dan mempercepat perputaran stok.
                </p>
            </div>
            <div class="sb-head-meta">
                <span>Sumber: <strong>{html.escape(source_label)}</strong></span>
                <span>&bull;</span>
                <span><strong>{clean_rows_fmt}</strong> baris bersih</span>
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

    # ------------------------------------------------------------------
    # 3. Unified KPI Strip (.st-key-sb_kpi_strip)
    # ------------------------------------------------------------------
    with st.container(key="sb_kpi_strip"):
        kpi_cols = st.columns(5 if stats.has_price else 4, gap="small")
        with kpi_cols[0]:
            st.metric(
                label="Total Transaksi",
                value=f"{stats.unique_invoices:,}",
                delta=f"{basket_profile['multi_item_pct']:.0f}% ≥2 item",
                delta_color="off",
            )
        with kpi_cols[1]:
            st.metric(
                label="Produk Unik Dianalisis",
                value=f"{basket_df.shape[1]:,}",
                delta=f"{stats.unique_products:,} SKU bersih",
                delta_color="off",
            )
        with kpi_cols[2]:
            st.metric(
                label="Aturan Asosiasi",
                value=f"{len(filtered_rules):,}",
                delta=f"dari {len(rules_df):,} aturan" if len(filtered_rules) != len(rules_df) else "lolos filter",
                delta_color="off",
            )
        with kpi_cols[3]:
            avg_lift = float(filtered_rules["Lift"].mean()) if not filtered_rules.empty else 0.0
            max_lift = float(filtered_rules["Lift"].max()) if not filtered_rules.empty else 0.0
            st.metric(
                label="Rata-rata Lift",
                value=f"{avg_lift:.2f}x" if not filtered_rules.empty else "-",
                delta=f"Maks {max_lift:.2f}x" if not filtered_rules.empty else "0 aturan",
                delta_color="off",
            )
        if stats.has_price:
            with kpi_cols[4]:
                avg_uplift = (
                    float(filtered_rules["Potensi Kenaikan AOV (%)"].mean())
                    if (not filtered_rules.empty and filtered_rules["Potensi Kenaikan AOV (%)"].notna().any())
                    else np.nan
                )
                st.metric(
                    label="Rata-rata AOV",
                    value=format_currency(avg_order_value, use_idr),
                    delta=f"+{avg_uplift:.0f}% / bundle" if pd.notna(avg_uplift) else "Sesuaikan filter",
                    delta_color="normal" if pd.notna(avg_uplift) else "off",
                )

    if not filtered_rules.empty:
        best_rule = filtered_rules.iloc[0]
        top_prod_name = str(product_stats.iloc[0]["Product"]) if not product_stats.empty else "-"
        top_prod_supp = float(product_stats.iloc[0]["support_pct"]) if not product_stats.empty else 0.0
        st.markdown(
            f"""
            <div class="sb-summary-note">
                <span class="sb-summary-dot"></span>
                <span>
                    Sebanyak <strong>{basket_profile['multi_item_pct']:.0f}%</strong> transaksi memuat lebih dari satu item.
                    Produk paling sering dibeli adalah <strong>{html.escape(top_prod_name)}</strong> ({top_prod_supp:.0f}%),
                    dengan pasangan terkuat <strong>{html.escape(str(best_rule['Produk Awal']))} + {html.escape(str(best_rule['Produk Rekomendasi']))}</strong>
                    (Lift {best_rule['Lift']:.1f}x, peluang {best_rule['Confidence']*100:.0f}%).
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Graceful Empty-State Handling when Rules == 0
    if rules_df.empty:
        st.warning(
            "### Belum Ada Aturan Asosiasi yang Lolos Threshold\n"
            f"Pengaturan saat ini (**Min. Support = {min_support:.3f}**, **Min. Confidence = {min_confidence:.2f}**, "
            f"**Min. Lift = {min_lift:.2f}**) menghasilkan **{len(frequent_itemsets)} frequent itemset**, namun **0 aturan bundling**.\n\n"
            "**Panduan Penyesuaian Slider:**\n"
            "- Buka menu **Analisis** di navbar lalu pilih preset **Longgar**, atau turunkan **Minimum Support** (mis. ke `0.010` atau `0.005`).\n"
            "- Turunkan **Minimum Confidence** ke `0.15`–`0.25`.\n"
            "- Dekatkan **Minimum Lift** ke `1.00` agar pasangan dengan asosiasi positif moderat tetap muncul."
        )

    # ------------------------------------------------------------------
    # 4 Main Analytical Tabs
    # ------------------------------------------------------------------
    tab_bundle, tab_visual, tab_eda, tab_rules = st.tabs(
        [
            "Rekomendasi & Simulator Bundle",
            "Peta Asosiasi & Jaringan Produk",
            "Eksplorasi Pola Keranjang (EDA)",
            "Tabel Aturan & Panduan DM2",
        ]
    )

    with tab_bundle:
        if filtered_rules.empty:
            st.info(
                "Tidak ada aturan yang cocok dengan filter saat ini. "
                "Pilih **Semua Rekomendasi** di menu **Filter** atau longgarkan threshold di menu **Analisis**."
            )
        else:
            st.markdown("<div class='section-heading'>Rekomendasi Paket Bundling Prioritas</div>", unsafe_allow_html=True)
            st.markdown(
                "<div class='section-caption'>Diurutkan berdasarkan skor gabungan Lift, Confidence, Zhang's Metric, dan Support.</div>",
                unsafe_allow_html=True,
            )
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
            v1, v2 = st.columns([1.05, 0.95], gap="medium")
            with v1:
                st.plotly_chart(build_scatter_chart(filtered_rules), width="stretch")
            with v2:
                st.plotly_chart(build_top_lift_bar_chart(filtered_rules, top_n=10), width="stretch")

            st.divider()
            n1, n2 = st.columns(2, gap="medium")
            with n1:
                st.plotly_chart(build_network_graph(filtered_rules, max_edges=24), width="stretch")
            with n2:
                affinity_mat = build_affinity_matrix(filtered_rules, max_items=12)
                if not affinity_mat.empty:
                    st.plotly_chart(build_affinity_heatmap(affinity_mat), width="stretch")
                else:
                    st.info("Heatmap keterkaitan memerlukan aturan pasangan 1-ke-1.")

    with tab_eda:
        st.markdown("<div class='section-heading'>Profil Keranjang Belanja & Popularitas Produk</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-caption'>Eksplorasi distribusi transaksi sebelum menentukan batas Support dan Confidence.</div>",
            unsafe_allow_html=True,
        )
        e1, e2, e3, e4 = st.columns(4, gap="small")
        e1.metric("Rata-rata Item / Keranjang", f"{basket_profile['avg_basket_size']:.2f}")
        e2.metric("Keranjang Multi-Item", f"{basket_profile['multi_item_count']:,}", f"{basket_profile['multi_item_pct']:.1f}% total", delta_color="off")
        e3.metric("Keranjang 1 Item", f"{basket_profile['single_item_count']:,}")
        e4.metric("Frequent Itemsets", f"{len(frequent_itemsets):,}")

        eda_c1, eda_c2 = st.columns(2, gap="medium")
        with eda_c1:
            size_df = basket_profile["size_distribution"]
            if not size_df.empty:
                fig_size = px.bar(
                    size_df,
                    x="Ukuran Keranjang",
                    y="Jumlah Transaksi",
                    text="Jumlah Transaksi",
                    color_discrete_sequence=[NAVY_PRIMARY],
                    title="Distribusi Ukuran Keranjang (Basket Size)",
                )
                fig_size.update_traces(textposition="outside", marker_line_width=0)
                _apply_chart_theme(fig_size, height=360)
                st.plotly_chart(fig_size, width="stretch")

        with eda_c2:
            top_items_df = product_stats.head(12).iloc[::-1]
            if not top_items_df.empty:
                fig_top = px.bar(
                    top_items_df,
                    x="support_pct",
                    y="Product",
                    orientation="h",
                    color="support_pct",
                    color_continuous_scale=BRAND_COLORSCALE,
                    title="Top 12 Produk Terlaris (% Support Individu)",
                    labels={"support_pct": "Support (% Transaksi)", "Product": ""},
                )
                fig_top.update_traces(marker_line_width=0)
                _apply_chart_theme(fig_top, height=360)
                fig_top.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_top, width="stretch")

        daily_trend = basket_profile["daily_trend"]
        if isinstance(daily_trend, pd.DataFrame) and not daily_trend.empty and len(daily_trend) > 1:
            fig_trend = px.area(
                daily_trend,
                x="Tanggal",
                y="Transaksi",
                color_discrete_sequence=[EMERALD_PRIMARY],
                title="Tren Jumlah Transaksi Harian",
            )
            _apply_chart_theme(fig_trend, height=300)
            st.plotly_chart(fig_trend, width="stretch")

        with st.expander("Log Kualitas Pembersihan Data & Pratinjau Transaksi Bersih", expanded=False):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Baris Mentah", f"{stats.raw_rows:,}")
            q2.metric("Baris Kosong Dihapus", f"{stats.dropped_missing:,}")
            q3.metric("Invoice Batal ('C')", f"{stats.dropped_cancelled:,}")
            q4.metric("Qty / Harga <= 0", f"{stats.dropped_non_positive:,}")
            st.dataframe(clean_df.head(50), width="stretch", hide_index=True)

    with tab_rules:
        if filtered_rules.empty:
            st.info("Belum ada aturan untuk ditampilkan di tabel.")
        else:
            header_col, export_col = st.columns([0.78, 0.22])
            with header_col:
                st.markdown("<div class='section-heading'>Tabel Lengkap Aturan Asosiasi (Metrik Data Mining 2)</div>", unsafe_allow_html=True)
                st.markdown(
                    "<div class='section-caption'>Klik judul kolom untuk mengurutkan berdasarkan Lift, Confidence, Conviction, atau Zhang's Metric.</div>",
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
                st.markdown("<div style='height: 0.35rem'></div>", unsafe_allow_html=True)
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
                "Produk Awal": st.column_config.TextColumn("Produk Awal (Jika Beli)", width="medium"),
                "Produk Rekomendasi": st.column_config.TextColumn("Produk Rekomendasi (Maka Beli)", width="medium"),
                "Kategori Strategi": st.column_config.TextColumn("Tujuan Strategi", width="medium"),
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
                    "Saran Harga Bundle",
                    format="Rp %,.0f" if use_idr else "%.2f",
                )

            st.dataframe(
                table_df[ordered_cols],
                width="stretch",
                hide_index=True,
                column_config=col_config,
                height=420,
            )

        st.divider()
        render_dm2_metric_guide()

    # ------------------------------------------------------------------
    # 4. Isolated Floating AI Chatbot FAB (Bottom-Right Corner)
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
