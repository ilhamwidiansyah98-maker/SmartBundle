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
LOGO_PATH = ASSETS_DIR / "smartbundle_logo.png"
ICON_PATH = ASSETS_DIR / "smartbundle_icon.png"
LOCAL_SAMPLE_XLSX = BASE_DIR / "dataset.xlsx"

# Light Lavender + Royal Purple + Orchid Violet brand palette
BG_CANVAS = "#F4F0FD"
SURFACE_CARD = "#FFFFFF"
SURFACE_ELEVATED = "#FAF8FF"
BORDER_SUBTLE = "#DDD6FE"
TEXT_PRIMARY = "#1E1B4B"
TEXT_MUTED = "#6B7280"
VIOLET_ACCENT = "#7C3AED"
PURPLE_DEEP = "#5B21B6"
EMERALD = "#10B981"
ORCHID_BRIGHT = "#A855F7"

BRAND_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#DDD6FE"),
    (0.35, "#A78BFA"),
    (0.70, "#7C3AED"),
    (1.0, "#4C1D95"),
]

_page_icon = str(ICON_PATH) if ICON_PATH.exists() else "📦"
st.set_page_config(
    page_title="SmartBundle | E-commerce Analytics & Bundling FP-Growth",
    page_icon=_page_icon,
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_logo_base64(path_str: str) -> str:
    path = Path(path_str)
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def inject_custom_styles() -> None:
    """Apply fresh Light Lavender + Royal Purple SaaS analytics styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 12% 0%, #EDE7FE 0%, #F4F0FD 52%, #EFEAFC 100%);
            color: #1E1B4B;
        }
        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.75rem;
            max-width: 1420px;
        }
        /* Sidebar surface & logo showcase */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ECE5FD 0%, #E4DBFA 100%);
            border-right: 1px solid #D4C8FA;
        }
        .sb-sidebar-brand {
            background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%);
            border: 1px solid #DDD6FE;
            border-bottom: 3px solid #7C3AED;
            border-radius: 14px;
            padding: 0.8rem 0.75rem 0.65rem 0.75rem;
            text-align: center;
            margin-bottom: 0.85rem;
            box-shadow: 0 6px 18px rgba(91, 33, 182, 0.08);
        }
        .sb-sidebar-brand img {
            max-width: 185px;
            width: 100%;
            height: auto;
            display: block;
            margin: 0 auto 0.3rem auto;
        }
        .sb-sidebar-caption {
            font-size: 0.72rem;
            color: #5B21B6;
            font-weight: 700;
            margin: 0;
            letter-spacing: 0.01em;
        }
        /* Hero header card */
        .sb-hero {
            background: linear-gradient(125deg, #FFFFFF 0%, #F7F4FF 55%, #EDE9FE 100%);
            border: 1px solid #DDD6FE;
            border-radius: 16px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 26px rgba(91, 33, 182, 0.08);
            position: relative;
            overflow: hidden;
        }
        .sb-hero::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 4px;
            background: linear-gradient(90deg, #5B21B6 0%, #7C3AED 48%, #10B981 100%);
        }
        .sb-hero-grid {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.35rem;
            flex-wrap: wrap;
        }
        .sb-hero-left {
            display: flex;
            align-items: center;
            gap: 1.25rem;
            flex-wrap: wrap;
        }
        .sb-hero-logo-wrap {
            background: #FFFFFF;
            border: 1px solid #E5DEFF;
            border-radius: 13px;
            padding: 0.5rem 0.95rem;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(124, 58, 237, 0.12);
        }
        .sb-hero-logo-wrap img {
            height: 62px;
            width: auto;
            display: block;
        }
        .sb-hero-title {
            font-size: 1.38rem;
            font-weight: 800;
            color: #2E1065;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .sb-hero-sub {
            font-size: 0.89rem;
            color: #4C1D95;
            margin: 0;
            line-height: 1.48;
            max-width: 660px;
        }
        .sb-hero-badges {
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            gap: 0.45rem;
        }
        .pill-emerald {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
        }
        .pill-navy {
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.26rem 0.8rem;
            border-radius: 999px;
            background: #EDE9FE;
            color: #5B21B6;
            border: 1px solid #C4B5FD;
        }
        /* KPI cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%);
            border: 1px solid #DDD6FE;
            border-top: 3px solid #7C3AED;
            border-radius: 14px;
            padding: 0.88rem 1rem;
            box-shadow: 0 4px 16px rgba(91, 33, 182, 0.06);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.75rem;
            color: #6D28D9;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.52rem;
            color: #1E1B4B;
            font-weight: 800;
        }
        /* Executive insight banner */
        .insight-banner {
            background: linear-gradient(90deg, #EDE9FE 0%, #F5F3FF 58%, #ECFDF5 100%);
            border: 1px solid #C4B5FD;
            border-left: 4px solid #7C3AED;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin: 0.75rem 0 1.05rem 0;
            color: #2E1065;
            font-size: 0.89rem;
            line-height: 1.55;
            box-shadow: 0 3px 12px rgba(91, 33, 182, 0.06);
        }
        .insight-pill {
            display: inline-block;
            background: #7C3AED;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 0.72rem;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            margin-right: 0.5rem;
            letter-spacing: 0.03em;
        }
        /* Pill Tabs */
        div[data-testid="stTabs"] [role="tablist"] {
            background: #E9E2FC;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #D4C8FA;
            gap: 0.35rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            border-radius: 9px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            color: #5B21B6;
            background: transparent;
            border: none;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            color: #2E1065;
            background: rgba(255, 255, 255, 0.55);
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #FFFFFF;
            font-weight: 700;
            background: linear-gradient(90deg, #6D28D9 0%, #8B5CF6 100%);
            box-shadow: 0 3px 12px rgba(109, 40, 217, 0.25);
        }
        /* Actionable Bundle Cards */
        .bundle-card {
            background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%);
            border: 1px solid #DDD6FE;
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            height: 100%;
            box-shadow: 0 5px 18px rgba(91, 33, 182, 0.06);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.85rem;
            position: relative;
            overflow: hidden;
            transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
        }
        .bundle-card:hover {
            transform: translateY(-2px);
            border-color: #7C3AED;
            box-shadow: 0 8px 24px rgba(109, 40, 217, 0.12);
        }
        .bundle-accent-flagship {
            position: absolute;
            top: 0; left: 0; right: 0; height: 4px;
            background: linear-gradient(90deg, #6D28D9, #A855F7, #10B981);
        }
        .bundle-accent-companion {
            position: absolute;
            top: 0; left: 0; right: 0; height: 4px;
            background: linear-gradient(90deg, #D97706, #F59E0B);
        }
        .badge-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            flex-wrap: wrap;
            margin-top: 0.2rem;
        }
        .bundle-tag-flagship {
            font-size: 0.71rem;
            font-weight: 700;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            background: #F3E8FF;
            color: #6B21A8;
            border: 1px solid #D8B4FE;
        }
        .bundle-tag-companion {
            font-size: 0.71rem;
            font-weight: 700;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            background: #FEF3C7;
            color: #B45309;
            border: 1px solid #FDE68A;
        }
        .strength-pill {
            font-size: 0.7rem;
            font-weight: 700;
            color: #047857;
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
        }
        .bundle-flow {
            margin: 0.65rem 0 0.5rem 0;
            display: flex;
            flex-direction: column;
            gap: 0.32rem;
        }
        .prod-anchor {
            background: #F5F3FF;
            color: #2E1065;
            font-size: 0.85rem;
            font-weight: 700;
            padding: 0.34rem 0.65rem;
            border-radius: 8px;
            border-left: 3px solid #7C3AED;
        }
        .prod-target {
            background: #ECFDF5;
            color: #065F46;
            font-size: 0.85rem;
            font-weight: 700;
            padding: 0.34rem 0.65rem;
            border-radius: 8px;
            border-left: 3px solid #10B981;
        }
        .conf-bar-wrap {
            margin: 0.45rem 0;
        }
        .conf-bar-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            font-weight: 600;
            color: #4C1D95;
            margin-bottom: 0.22rem;
        }
        .conf-bar-track {
            width: 100%;
            height: 6px;
            background: #EDE9FE;
            border-radius: 999px;
            overflow: hidden;
        }
        .conf-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #6D28D9, #A855F7, #10B981);
            border-radius: 999px;
        }
        .bundle-metrics {
            display: flex;
            gap: 0.38rem;
            flex-wrap: wrap;
            margin: 0.4rem 0 0.55rem 0;
        }
        .metric-chip {
            font-size: 0.72rem;
            font-weight: 700;
            color: #3B0764;
            background: #F5F3FF;
            border: 1px solid #DDD6FE;
            border-radius: 6px;
            padding: 0.16rem 0.48rem;
        }
        .bundle-price-box {
            background: linear-gradient(90deg, #FAF5FF 0%, #ECFDF5 100%);
            border: 1px solid #C4B5FD;
            border-radius: 9px;
            padding: 0.52rem 0.75rem;
            margin-bottom: 0.55rem;
            font-size: 0.8rem;
            color: #1E1B4B;
        }
        .bundle-tip {
            font-size: 0.81rem;
            color: #4B5563;
            line-height: 1.48;
            margin: 0;
        }
        .guide-card {
            background: linear-gradient(180deg, #FFFFFF 0%, #FAF8FF 100%);
            border: 1px solid #DDD6FE;
            border-left: 4px solid #7C3AED;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            margin-bottom: 0.65rem;
            box-shadow: 0 3px 12px rgba(91, 33, 182, 0.05);
        }
        .guide-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: #5B21B6;
            margin-bottom: 0.28rem;
        }
        .guide-desc {
            font-size: 0.82rem;
            color: #374151;
            line-height: 1.48;
            margin: 0;
        }
        .section-heading {
            font-size: 1.14rem;
            font-weight: 800;
            color: #2E1065;
            margin: 0.3rem 0 0.15rem 0;
            letter-spacing: -0.01em;
        }
        .section-caption {
            font-size: 0.85rem;
            color: #6B7280;
            margin-bottom: 0.8rem;
        }
        /* Floating Nav Bubble Chatbot */
        div[data-testid="stPopover"] {
            position: fixed;
            bottom: 22px;
            right: 26px;
            z-index: 9999;
            width: auto !important;
        }
        div[data-testid="stPopover"] > button {
            border-radius: 999px !important;
            padding: 0.65rem 1.25rem !important;
            background: linear-gradient(135deg, #5B21B6 0%, #7C3AED 62%, #10B981 100%) !important;
            color: #FFFFFF !important;
            border: 2px solid #FFFFFF !important;
            font-weight: 700 !important;
            font-size: 0.9rem !important;
            box-shadow: 0 10px 28px rgba(91, 33, 182, 0.34) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease !important;
        }
        div[data-testid="stPopover"] > button:hover {
            transform: translateY(-2px) scale(1.02) !important;
            box-shadow: 0 14px 32px rgba(109, 40, 217, 0.44) !important;
        }
        div[data-testid="stPopoverBody"] {
            width: min(415px, 92vw) !important;
            border-radius: 16px !important;
            border: 1px solid #DDD6FE !important;
            background: #FFFFFF !important;
            box-shadow: 0 18px 46px rgba(46, 16, 101, 0.22) !important;
        }
        .bubble-mode-pill {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            background: #F3E8FF;
            color: #5B21B6;
            border: 1px solid #DDD6FE;
            margin-bottom: 0.45rem;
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


def _apply_chart_theme(fig: go.Figure, height: int = 395) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        title_font=dict(size=14, color="#2E1065"),
        paper_bgcolor=SURFACE_CARD,
        plot_bgcolor=SURFACE_ELEVATED,
        margin=dict(l=18, r=18, t=52, b=18),
        xaxis=dict(gridcolor="#EDE9FE", zerolinecolor="#DDD6FE", tickfont=dict(color="#4C1D95")),
        yaxis=dict(gridcolor="#EDE9FE", zerolinecolor="#DDD6FE", tickfont=dict(color="#4C1D95")),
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
        size_max=26,
        title="Peta Kekuatan Aturan: Support vs. Confidence (Warna & Ukuran = Lift)",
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
        marker=dict(line=dict(width=1.1, color="#2E1065"), opacity=0.88),
    )
    _apply_chart_theme(fig, height=395)
    fig.update_layout(
        xaxis_title="Support (% Keranjang Mengandung Kombinasi)",
        yaxis_title="Confidence (% Peluang Pembelian Lanjutan)",
        coloraxis_colorbar=dict(title="Lift"),
    )
    return fig


def build_top_lift_bar_chart(rules_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Create horizontal bar chart of top product pairs sorted by Lift."""
    top_df = rules_df.sort_values(by=["Lift", "Confidence"], ascending=[False, False]).head(top_n).copy()
    top_df["Label"] = top_df["Aturan"].apply(lambda s: s if len(s) <= 46 else f"{s[:43]}...")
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
    _apply_chart_theme(fig, height=395)
    fig.update_layout(
        xaxis_title="Nilai Lift (Semakin Tinggi = Asosiasi Semakin Kuat)",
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
        _apply_chart_theme(fig, height=430)
        fig.update_layout(
            title="Peta Jaringan Asosiasi Produk (Memerlukan aturan 1-ke-1)",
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
        width = min(max(1.5, lift_val * 0.45), 5.5)
        edge_color = "rgba(16, 185, 129, 0.58)" if lift_val >= 3.0 else "rgba(124, 58, 237, 0.36)"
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
    node_colors = [EMERALD if degree[n] >= max_deg * 0.65 else VIOLET_ACCENT for n in nodes]
    short_labels = [n if len(n) <= 20 else f"{n[:18]}.." for n in nodes]
    hover_texts = [f"<b>{n}</b><br>Terhubung ke {degree[n]} aturan utama" for n in nodes]

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=short_labels,
            textposition="top center",
            textfont=dict(size=10, color="#2E1065"),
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
    _apply_chart_theme(fig, height=430)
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
    _apply_chart_theme(fig, height=430)
    return fig


def render_bundle_cards(filtered_rules: pd.DataFrame, has_price: bool, use_idr: bool) -> None:
    """Render top actionable product bundle cards in a responsive 3-column grid."""
    top_bundles = filtered_rules.head(6)
    cols_per_row = 3

    for start_idx in range(0, len(top_bundles), cols_per_row):
        chunk = top_bundles.iloc[start_idx : start_idx + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (_, row) in zip(cols, chunk.iterrows()):
            goal = str(row["Kategori Strategi"])
            strength = str(row["Kekuatan"])
            is_flagship = goal == GOAL_FLAGSHIP
            tag_cls = "bundle-tag-flagship" if is_flagship else "bundle-tag-companion"
            accent_cls = "bundle-accent-flagship" if is_flagship else "bundle-accent-companion"

            ant_safe = html.escape(str(row["Produk Awal"]))
            cons_safe = html.escape(str(row["Produk Rekomendasi"]))
            tip_safe = html.escape(str(row["Strategi Eksekusi"]))
            conf_pct = float(row["Confidence"]) * 100
            conv_val = row["Conviction"]
            conv_txt = "∞" if pd.notna(conv_val) and conv_val >= 99.0 else f"{conv_val:.2f}"

            price_html = ""
            if has_price and pd.notna(row["Saran Harga Bundle"]):
                normal_txt = format_currency(row["Harga Normal Paket"], use_idr)
                bundle_txt = format_currency(row["Saran Harga Bundle"], use_idr)
                uplift_pct = row["Potensi Kenaikan AOV (%)"]
                uplift_txt = f"+{uplift_pct:.0f}%" if pd.notna(uplift_pct) else "-"
                price_html = (
                    f"<div class='bundle-price-box'>"
                    f"<b>Harga Paket (-8%):</b> {bundle_txt} "
                    f"<span style='color:#6B7280; text-decoration:line-through;'>{normal_txt}</span><br>"
                    f"<b>Dampak AOV:</b> <span style='color:#059669; font-weight:800;'>{uplift_txt}</span>"
                    f"</div>"
                )

            with col:
                st.markdown(
                    f"""
                    <div class="bundle-card">
                        <div class="{accent_cls}"></div>
                        <div>
                            <div class="badge-row">
                                <span class="{tag_cls}">{html.escape(goal)}</span>
                                <span class="strength-pill">{html.escape(strength)}</span>
                            </div>
                            <div class="bundle-flow">
                                <div class="prod-anchor">Jika beli: {ant_safe}</div>
                                <div class="prod-target">Tawarkan: {cons_safe}</div>
                            </div>
                            <div class="conf-bar-wrap">
                                <div class="conf-bar-label">
                                    <span>Peluang Pembelian Lanjutan (Confidence)</span>
                                    <span>{conf_pct:.1f}%</span>
                                </div>
                                <div class="conf-bar-track">
                                    <div class="conf-bar-fill" style="width:{min(conf_pct, 100.0):.1f}%;"></div>
                                </div>
                            </div>
                            <div class="bundle-metrics">
                                <span class="metric-chip">Lift {row['Lift']:.2f}x</span>
                                <span class="metric-chip">Supp {row['Support'] * 100:.2f}%</span>
                                <span class="metric-chip">Conv {conv_txt}</span>
                                <span class="metric-chip">Zhang {row['Zhang Metric']:.2f}</span>
                            </div>
                            {price_html}
                        </div>
                        <p class="bundle-tip">{tip_safe}</p>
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
    st.markdown("<div class='section-heading'>Simulator Buat Paket Bundling Sendiri</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-caption'>Pilih produk utama di toko Anda, tentukan target pasangan, atur diskon paket, dan lihat proyeksi kenaikan omzet.</div>",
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
            "1. Pilih Produk Utama (Anchor Product)",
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
        "Pilih Produk Pendamping yang Ingin Disimulasikan",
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
        m1.metric("Produk Pendamping", chosen_comp if len(chosen_comp) <= 22 else f"{chosen_comp[:20]}..")
        m2.metric("Harga Paket Diskon", format_currency(bundle_final_price, use_idr), f"Normal {format_currency(normal_sum, use_idr)}", delta_color="off")
        m3.metric("Estimasi Konversi Bundle", f"{est_bundle_buyers} transaksi", f"Confidence {conf_rate*100:.1f}% (Lift {top_match['Lift']:.2f}x)", delta_color="off")
        m4.metric("Tambahan Omzet / Bulan", format_currency(monthly_extra_rev, use_idr), f"+{format_currency(extra_per_bundle, use_idr)} / order", delta_color="normal")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Produk Pendamping", chosen_comp)
        m2.metric("Estimasi Konversi Bundle", f"{est_bundle_buyers} dari {monthly_buyers}", f"Confidence {conf_rate*100:.1f}%", delta_color="off")
        m3.metric("Kekuatan Asosiasi (Lift)", f"{top_match['Lift']:.2f}x", f"Zhang {top_match['Zhang Metric']:.2f}", delta_color="off")

    with st.expander(f"Lihat semua ({len(matched)}) kandidat pendamping untuk {anchor_product}", expanded=False):
        sim_view = matched[["Produk Awal", "Produk Rekomendasi", "Kategori Strategi", "Confidence", "Lift", "Zhang Metric"]].copy()
        sim_view["Confidence (%)"] = (sim_view["Confidence"] * 100).round(1)
        st.dataframe(
            sim_view[["Produk Awal", "Produk Rekomendasi", "Kategori Strategi", "Confidence (%)", "Lift", "Zhang Metric"]],
            width="stretch",
            hide_index=True,
        )


def render_dm2_metric_guide() -> None:
    """Render plain-language educational guide for Data Mining 2 evaluation metrics."""
    st.markdown("<div class='section-heading'>Panduan Membaca Metrik Evaluasi (Data Mining 2)</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-caption'>Ringkasan arti setiap metrik agar analisis FP-Growth mudah dipahami oleh mahasiswa maupun pelaku bisnis digital.</div>",
        unsafe_allow_html=True,
    )
    guides = [
        ("1. Support", "Seberapa sering pasangan produk muncul bersama di seluruh transaksi. Support 5% berarti 5 dari 100 keranjang belanja membeli keduanya. Nilai terlalu tinggi bisa melewatkan produk niche."),
        ("2. Confidence", "Peluang pelanggan membeli produk B setelah mereka memasukkan produk A ke keranjang. Ideal untuk menilai keandalan rekomendasi cross-sell (umumnya ≥ 30%)."),
        ("3. Lift", "Mengukur apakah pembelian bersama terjadi karena ketertarikan nyata atau sekadar kebetulan. Lift > 1.0 berarti asosiasi positif; Lift ≥ 2.0 menandakan daya tarik paket yang kuat."),
        ("4. Leverage", "Selisih antara frekuensi munculnya A & B bersama dibanding jika keduanya independen (rentang -0.25 s/d +0.25). Nilai positif tinggi berarti kombinasi berdampak besar pada volume transaksi."),
        ("5. Conviction", "Mengukur ketergantungan arah aturan (A → B) dan seberapa sering aturan ini gagal jika A dan B independen. Conviction > 1.5 menandakan arah rekomendasi yang solid; ∞ berarti Confidence 100%."),
        ("6. Zhang's Metric", "Metrik seimbang (-1 hingga +1) yang mengoreksi bias produk populer pada Confidence & Lift. Nilai mendekati +1 membuktikan asosiasi positif yang benar-benar kuat dan tidak bias."),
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


def render_chatbot_bubble(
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
    api_key: str,
) -> None:
    """Render a floating Nav Bubble chatbot popover accessible from every tab."""
    st.session_state.setdefault(
        "smartbundle_chat_history",
        [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **Asisten SmartBundle**. Tanya rekomendasi bundle, produk terlaris, "
                    "atau arti metrik FP-Growth langsung dari data aktif Anda."
                ),
            }
        ],
    )

    with st.popover("💬 Tanya AI SmartBundle"):
        st.markdown("**Asisten Analitik SmartBundle**")
        mode_badge = (
            "✨ Gemini AI (gemini-2.5-flash)"
            if api_key
            else "🧠 Analis Lokal Aktif (Gratis Tanpa API Key)"
        )
        st.markdown(f"<span class='bubble-mode-pill'>{html.escape(mode_badge)}</span>", unsafe_allow_html=True)

        quick_prompts = [
            ("🏆 Top 5 Bundle", "Apa 5 rekomendasi bundling terbaik untuk menaikkan AOV?"),
            ("📦 Perputaran Stok", "Paket apa yang cocok untuk mempercepat perputaran stok?"),
            ("🔥 Produk Terlaris", "Produk apa yang paling laris di dataset ini?"),
            ("📐 Arti Metrik", "Jelaskan arti Lift, Confidence, dan Zhang's Metric"),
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

        with st.form("smartbundle_bubble_form", clear_on_submit=True):
            f_c1, f_c2 = st.columns([0.74, 0.26])
            typed_question = f_c1.text_input(
                "Tanya SmartBundle",
                placeholder="Ketik pertanyaan atau nama produk...",
                label_visibility="collapsed",
            )
            submitted = f_c2.form_submit_button("Kirim", width="stretch")

        active_question = triggered_prompt or (typed_question.strip() if submitted and typed_question.strip() else None)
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

        with st.container(height=275):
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
    logo_b64 = _load_logo_base64(str(LOGO_PATH))

    # ------------------------------------------------------------------
    # Sidebar: Brand Logo, Data Source, Column Mapping, Presets & Filters
    # ------------------------------------------------------------------
    with st.sidebar:
        if logo_b64:
            st.markdown(
                f"""
                <div class="sb-sidebar-brand">
                    <img src="data:image/png;base64,{logo_b64}" alt="SmartBundle Logo"/>
                    <p class="sb-sidebar-caption">FP-Growth Bundling &amp; AOV Analytics</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("## 📦 SmartBundle")

        st.subheader("1. Sumber Data Transaksi")
        source_options = ["Dataset Sampel (Default)", "Upload File CSV / Excel"]
        if LOCAL_SAMPLE_XLSX.exists():
            source_options.append("Dataset Lokal (dataset.xlsx)")

        data_source = st.radio(
            "Pilih sumber data",
            options=source_options,
            index=0,
            label_visibility="collapsed",
        )

        st.download_button(
            label="📥 Unduh Template CSV Data Sendiri",
            data=generate_csv_template_bytes(),
            file_name="template_transaksi_smartbundle.csv",
            mime="text/csv",
            width="stretch",
            help="Gunakan template ini sebagai acuan format kolom jika ingin mengunggah data toko Anda sendiri.",
        )

        raw_df: pd.DataFrame | None = None
        source_label = "Dataset Sampel E-Commerce (Built-in)"

        if data_source == "Dataset Sampel (Default)":
            raw_df = get_sample_dataframe()
        elif data_source == "Dataset Lokal (dataset.xlsx)":
            raw_df = get_local_excel_dataframe(str(LOCAL_SAMPLE_XLSX))
            source_label = "Dataset Lokal (dataset.xlsx)"
        else:
            uploaded_file = st.file_uploader(
                "Unggah data transaksi (.csv atau .xlsx)",
                type=["csv", "xlsx", "xls"],
                help="Minimal memiliki kolom ID Transaksi (InvoiceNo) dan Nama Produk.",
            )
            if uploaded_file is not None:
                try:
                    raw_df = load_uploaded_file(uploaded_file)
                    source_label = f"File Unggahan: {uploaded_file.name}"
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Gagal memuat file: {exc}")
                    st.stop()
            else:
                st.info("Unggah file CSV/Excel Anda atau gunakan Dataset Sampel untuk mulai eksplorasi.")
                st.stop()

        if raw_df is None or raw_df.empty:
            st.warning("Dataset kosong atau tidak memiliki baris data.")
            st.stop()

        # Flexible Column Mapping
        st.subheader("2. Pemetaan Kolom")
        cols = list(raw_df.columns)
        guessed = guess_column_mapping(raw_df)
        optional_cols = [NONE_OPTION] + cols

        invoice_col = st.selectbox(
            "Kolom InvoiceNo (ID Keranjang) *",
            options=cols,
            index=cols.index(guessed["invoice"]) if guessed["invoice"] in cols else 0,
        )
        product_col = st.selectbox(
            "Kolom Produk / Description *",
            options=cols,
            index=cols.index(guessed["product"]) if guessed["product"] in cols else min(1, len(cols) - 1),
        )
        quantity_col = st.selectbox(
            "Kolom Quantity (Opsional)",
            options=optional_cols,
            index=optional_cols.index(guessed["quantity"]) if guessed["quantity"] in optional_cols else 0,
        )
        price_col = st.selectbox(
            "Kolom UnitPrice / Harga (Opsional)",
            options=optional_cols,
            index=optional_cols.index(guessed["unit_price"]) if guessed["unit_price"] in optional_cols else 0,
        )
        date_col = st.selectbox(
            "Kolom InvoiceDate / Tanggal (Opsional)",
            options=optional_cols,
            index=optional_cols.index(guessed["invoice_date"]) if guessed["invoice_date"] in optional_cols else 0,
        )

        with st.expander("Opsi Pembersihan Data", expanded=False):
            remove_cancelled = st.checkbox("Hapus invoice dibatalkan (awalan 'C')", value=True)
            remove_non_positive = st.checkbox("Hapus Quantity / Harga <= 0", value=True)

        st.divider()
        st.subheader("3. Parameter FP-Growth")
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
            help="Proporsi minimal keranjang yang mengandung kombinasi produk.",
        )
        min_confidence = st.slider(
            "Minimum Confidence",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            format="%.2f",
            key="min_confidence_val",
            help="Peluang minimal produk B dibeli saat produk A sudah masuk keranjang.",
        )
        min_lift = st.slider(
            "Minimum Lift",
            min_value=1.00,
            max_value=5.00,
            step=0.10,
            format="%.2f",
            key="min_lift_val",
            help="Lift > 1.0 menandakan hubungan pembelian positif (bukan kebetulan).",
        )
        max_len = st.slider(
            "Maksimum Item per Paket",
            min_value=2,
            max_value=4,
            step=1,
            key="max_len_val",
            help="Jumlah maksimum produk dalam satu kombinasi aturan asosiasi.",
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
            "Periksa pemetaan kolom atau matikan filter pembersihan data di sidebar."
        )
        st.stop()

    with st.spinner("Menjalankan algoritma FP-Growth dan mengevaluasi aturan asosiasi..."):
        frequent_itemsets, rules_df = run_cached_fpgrowth(
            basket_df=basket_df,
            product_stats=product_stats,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            max_len=max_len,
        )

    # Sidebar Section 4: Business Filters
    with st.sidebar:
        st.divider()
        st.subheader("4. Filter Bisnis & Kualitas")
        dedup_pairs = st.checkbox(
            "Tampilkan 1 arah terbaik per pasangan",
            value=True,
            help="Menghindari aturan bolak-balik (A->B dan B->A) agar daftar paket bundling lebih ringkas.",
        )
        available_products = sorted(str(p) for p in clean_df["Product"].dropna().unique())
        selected_products = st.multiselect(
            "Fokus Produk Tertentu",
            options=available_products,
            default=[],
            placeholder="Semua produk...",
            help="Tampilkan aturan yang melibatkan salah satu produk terpilih.",
        )
        bundle_goal = st.radio(
            "Tujuan Strategi Bundling",
            options=[GOAL_ALL, GOAL_FLAGSHIP, GOAL_COMPANION],
            index=0,
        )

        st.divider()
        with st.expander("5. Pengaturan AI Chatbot (Opsional)", expanded=False):
            user_gemini_key = st.text_input(
                "Google Gemini API Key",
                type="password",
                placeholder="AIza... (opsional)",
                help="Kosongkan untuk menggunakan Analis Lokal gratis. Isi API Key Gemini (aistudio.google.com) untuk jawaban AI generatif.",
            )
            secrets_obj = st.secrets if hasattr(st, "secrets") else None
            resolved_gemini_key = get_configured_gemini_key(user_gemini_key, secrets_obj)
            if resolved_gemini_key:
                st.caption("Status: Gemini API Key aktif.")
            else:
                st.caption("Status: Mode Analis Lokal aktif (tanpa API Key).")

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
    # Main Hero Header with Embedded Brand Logo
    # ------------------------------------------------------------------
    logo_html = (
        f"<div class='sb-hero-logo-wrap'><img src='data:image/png;base64,{logo_b64}' alt='SmartBundle'/></div>"
        if logo_b64
        else ""
    )
    st.markdown(
        f"""
        <div class="sb-hero">
            <div class="sb-hero-grid">
                <div class="sb-hero-left">
                    {logo_html}
                    <div>
                        <h1 class="sb-hero-title">Dashboard Strategi Bundling &amp; Optimasi AOV</h1>
                        <p class="sb-hero-sub">
                            Analisis pola belanja pelanggan berbasis <b>FP-Growth</b> untuk merancang paket produk bernilai tinggi
                            dan mempercepat perputaran stok toko online Anda.
                        </p>
                    </div>
                </div>
                <div class="sb-hero-badges">
                    <span class="pill-emerald">● FP-Growth Engine Aktif</span>
                    <span class="pill-navy">{html.escape(source_label)} &bull; {stats.clean_rows:,} baris bersih</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if total_unique_before_cap > basket_df.shape[1]:
        st.info(
            f"Dataset memiliki {total_unique_before_cap:,} SKU unik. Untuk menjaga performa komputasi tetap responsif, "
            f"analisis difokuskan pada {basket_df.shape[1]} produk dengan frekuensi transaksi tertinggi."
        )

    # ------------------------------------------------------------------
    # KPI Summary Row
    # ------------------------------------------------------------------
    kpi_cols = st.columns(5 if stats.has_price else 4)
    with kpi_cols[0]:
        st.metric(
            label="Total Transaksi (InvoiceNo)",
            value=f"{stats.unique_invoices:,}",
            delta=f"{basket_profile['multi_item_pct']:.0f}% keranjang ≥2 item",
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
            label="Aturan Asosiasi (Rules)",
            value=f"{len(filtered_rules):,}",
            delta=f"dari {len(rules_df):,} aturan mentah" if len(filtered_rules) != len(rules_df) else "lolos threshold",
            delta_color="off",
        )
    with kpi_cols[3]:
        avg_lift = float(filtered_rules["Lift"].mean()) if not filtered_rules.empty else 0.0
        max_lift = float(filtered_rules["Lift"].max()) if not filtered_rules.empty else 0.0
        st.metric(
            label="Rata-rata Lift",
            value=f"{avg_lift:.2f}x" if not filtered_rules.empty else "-",
            delta=f"Maks {max_lift:.2f}x" if not filtered_rules.empty else "Belum ada aturan",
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
                label="Rata-rata AOV Keranjang",
                value=format_currency(avg_order_value, use_idr),
                delta=f"Peluang +{avg_uplift:.0f}% / bundle" if pd.notna(avg_uplift) else "Sesuaikan filter",
                delta_color="normal" if pd.notna(avg_uplift) else "off",
            )

    # ------------------------------------------------------------------
    # Executive Auto-Insight Banner
    # ------------------------------------------------------------------
    if not filtered_rules.empty:
        best_rule = filtered_rules.iloc[0]
        top_prod_name = str(product_stats.iloc[0]["Product"]) if not product_stats.empty else "-"
        top_prod_supp = float(product_stats.iloc[0]["support_pct"]) if not product_stats.empty else 0.0
        st.markdown(
            f"""
            <div class="insight-banner">
                <span class="insight-pill">INSIGHT OTOMATIS</span>
                Sebanyak <b>{basket_profile['multi_item_pct']:.1f}%</b> transaksi berisi 2 produk atau lebih (rata-rata <b>{basket_profile['avg_basket_size']:.2f}</b> item/keranjang).
                Produk paling populer adalah <b>{html.escape(top_prod_name)}</b> ({top_prod_supp:.1f}% transaksi),
                dan rekomendasi paket terkuat saat ini adalah <b>{html.escape(str(best_rule['Produk Awal']))} → {html.escape(str(best_rule['Produk Rekomendasi']))}</b>
                (<b>Lift {best_rule['Lift']:.2f}x</b> &bull; <b>Confidence {best_rule['Confidence']*100:.1f}%</b> &bull; <b>Zhang {best_rule['Zhang Metric']:.2f}</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Graceful Empty-State Handling
    # ------------------------------------------------------------------
    if rules_df.empty:
        st.warning(
            "### Belum Ada Aturan Asosiasi yang Memenuhi Threshold\n"
            f"Dengan pengaturan saat ini (**Min. Support = {min_support:.3f}**, "
            f"**Min. Confidence = {min_confidence:.2f}**, **Min. Lift = {min_lift:.2f}**), "
            f"algoritma menemukan **{len(frequent_itemsets)} frequent itemset**, namun belum menghasilkan aturan bundling.\n\n"
            "**Saran Penyesuaian:**\n"
            "- Klik preset **Longgar** di sidebar atau turunkan **Minimum Support** ke `0.010` / `0.005`.\n"
            "- Turunkan **Minimum Confidence** ke `0.15`–`0.25` atau dekatkan **Minimum Lift** ke `1.00`."
        )

    # ------------------------------------------------------------------
    # 4-Tab Structured Dashboard
    # ------------------------------------------------------------------
    tab_bundle, tab_visual, tab_eda, tab_rules = st.tabs(
        [
            "🎁 Rekomendasi & Simulator Bundle",
            "📊 Peta Asosiasi & Jaringan Produk",
            "🔍 Eksplorasi Pola Keranjang (EDA)",
            "📋 Tabel Aturan & Panduan DM2",
        ]
    )

    with tab_bundle:
        if filtered_rules.empty:
            st.info(
                "Tidak ada aturan yang cocok dengan kombinasi filter di sidebar. "
                "Coba pilih **Semua Rekomendasi** atau hapus sebagian filter produk."
            )
        else:
            st.markdown("<div class='section-heading'>Rekomendasi Paket Bundling Prioritas</div>", unsafe_allow_html=True)
            st.markdown(
                "<div class='section-caption'>Diurutkan berdasarkan skor gabungan Lift, Confidence, Zhang's Metric, dan Support agar siap dieksekusi oleh bisnis.</div>",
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
            v1, v2 = st.columns([1.06, 0.94], gap="medium")
            with v1:
                st.plotly_chart(build_scatter_chart(filtered_rules), width="stretch")
            with v2:
                st.plotly_chart(build_top_lift_bar_chart(filtered_rules, top_n=10), width="stretch")

            st.divider()
            n1, n2 = st.columns([1.0, 1.0], gap="medium")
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
            "<div class='section-caption'>Tahap eksplorasi Data Mining 2 untuk memahami distribusi item sebelum menentukan batas Support & Confidence.</div>",
            unsafe_allow_html=True,
        )
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Rata-rata Item / Keranjang", f"{basket_profile['avg_basket_size']:.2f}")
        e2.metric("Keranjang Multi-Item (≥2)", f"{basket_profile['multi_item_count']:,}", f"{basket_profile['multi_item_pct']:.1f}% dari total", delta_color="off")
        e3.metric("Keranjang 1 Item Saja", f"{basket_profile['single_item_count']:,}")
        e4.metric("Frequent Itemsets Ditemukan", f"{len(frequent_itemsets):,}")

        eda_c1, eda_c2 = st.columns(2, gap="medium")
        with eda_c1:
            size_df = basket_profile["size_distribution"]
            if not size_df.empty:
                fig_size = px.bar(
                    size_df,
                    x="Ukuran Keranjang",
                    y="Jumlah Transaksi",
                    text="Jumlah Transaksi",
                    color_discrete_sequence=[VIOLET_ACCENT],
                    title="Distribusi Jumlah Produk per Transaksi (Basket Size)",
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
                color_discrete_sequence=[EMERALD],
                title="Tren Jumlah Transaksi Harian",
            )
            _apply_chart_theme(fig_trend, height=300)
            st.plotly_chart(fig_trend, width="stretch")

        with st.expander("Log Kualitas Pembersihan Data & Pratinjau Transaksi Bersih", expanded=False):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Baris Mentah", f"{stats.raw_rows:,}")
            q2.metric("Baris Kosong Dihapus", f"{stats.dropped_missing:,}")
            q3.metric("Invoice Batal ('C') Dihapus", f"{stats.dropped_cancelled:,}")
            q4.metric("Qty / Harga <= 0 Dihapus", f"{stats.dropped_non_positive:,}")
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
                st.markdown("<div style='height: 0.45rem'></div>", unsafe_allow_html=True)
                csv_text = table_df[ordered_cols].to_csv(index=False) or ""
                csv_bytes = csv_text.encode("utf-8-sig")
                st.download_button(
                    label="📥 Unduh Aturan (.csv)",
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

    # Floating Nav Bubble Chatbot (selalu tampil di pojok kanan bawah di semua tab)
    render_chatbot_bubble(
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
        api_key=resolved_gemini_key,
    )


if __name__ == "__main__":
    main()
