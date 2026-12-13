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
LOCAL_SAMPLE_XLSX = BASE_DIR / "dataset.xlsx"

# Soft sage surfaces with teal accents.
BG_CANVAS = "#E7F1EA"
SURFACE_CARD = "#F0F7F2"
SURFACE_PLOT = "#E4EFE8"
BORDER_SUBTLE = "#C5D8CC"
TEXT_PRIMARY = "#263B34"
TEXT_MUTED = "#61766D"
ROSE_PRIMARY = "#16856B"
BLUSH_ACCENT = "#62B89A"
PLUM_DARK = "#244F47"

BRAND_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#DDEDE3"),
    (0.38, "#A9D3BB"),
    (0.72, "#55A985"),
    (1.0, "#176B58"),
]

_page_icon = str(ICON_PATH) if ICON_PATH.exists() else "📦"
st.set_page_config(
    page_title="SmartBundle | E-commerce Analytics & Bundling FP-Growth",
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
    """Apply a calm neutral dashboard style with teal accents."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background-color: #F6F3FA;
            color: #1E1B4B;
        }
        .main .block-container {
            padding-top: 1.25rem;
            padding-bottom: 3rem;
            max-width: 1380px;
        }
        /* Sidebar — calm soft lilac */
        section[data-testid="stSidebar"] {
            background-color: #EFEAF8;
            border-right: 1px solid #DDD6FE;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        .sb-sidebar-brand {
            padding: 0.2rem 0.25rem 0.85rem 0.25rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #D8B4FE;
            text-align: center;
        }
        .sb-sidebar-brand img {
            max-width: 168px;
            width: 100%;
            height: auto;
            display: block;
            margin: 0 auto 0.35rem auto;
        }
        .sb-sidebar-caption {
            font-size: 0.74rem;
            color: #5B4B7A;
            font-weight: 500;
            margin: 0;
        }
        /* Compact Top Header */
        .sb-header {
            background-color: #FDFBFF;
            border: 1px solid #DDD6FE;
            border-radius: 12px;
            padding: 0.9rem 1.25rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .sb-header-left {
            display: flex;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .sb-header-logo {
            height: 46px;
            width: auto;
            display: block;
        }
        .sb-header-divider {
            width: 1px;
            height: 36px;
            background-color: #DDD6FE;
        }
        .sb-header-title {
            font-size: 1.2rem;
            font-weight: 700;
            color: #1E1B4B;
            margin: 0 0 0.12rem 0;
            letter-spacing: -0.015em;
            line-height: 1.25;
        }
        .sb-header-sub {
            font-size: 0.84rem;
            color: #5B4B7A;
            margin: 0;
            line-height: 1.35;
        }
        .sb-header-badges {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .badge-emerald {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            background-color: #ECFDF5;
            color: #059669;
            border: 1px solid #A7F3D0;
            white-space: nowrap;
        }
        .badge-plum {
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            background-color: #EDE9FE;
            color: #6D28D9;
            border: 1px solid #D8B4FE;
            white-space: nowrap;
        }
        /* KPI Metric Cards — crisp, proportional, anti-ellipsis */
        div[data-testid="stMetric"] {
            background-color: #FDFBFF;
            border: 1px solid #DDD6FE;
            border-top: 3px solid #6D28D9;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: clamp(0.68rem, 0.82vw, 0.74rem);
            color: #5B4B7A;
            font-weight: 600;
            white-space: nowrap;
        }
        div[data-testid="stMetricValue"] {
            font-size: clamp(1.02rem, 1.35vw, 1.3rem);
            color: #1E1B4B;
            font-weight: 700;
            line-height: 1.25;
        }
        div[data-testid="stMetricValue"] > div {
            overflow: visible;
            text-overflow: clip;
            white-space: nowrap;
        }
        /* Compact Insight Callout */
        .insight-bar {
            background-color: #FDFBFF;
            border: 1px solid #DDD6FE;
            border-left: 4px solid #7C3AED;
            border-radius: 8px;
            padding: 0.72rem 1rem;
            margin: 0.75rem 0 1rem 0;
            font-size: 0.86rem;
            color: #3B0764;
            line-height: 1.45;
        }
        .insight-tag {
            display: inline-block;
            background-color: #EDE9FE;
            color: #6D28D9;
            font-weight: 700;
            font-size: 0.72rem;
            padding: 0.12rem 0.5rem;
            border-radius: 4px;
            margin-right: 0.45rem;
            border: 1px solid #D8B4FE;
        }
        /* Clean Analytical Tabs */
        div[data-testid="stTabs"] [role="tablist"] {
            border-bottom: 1px solid #DDD6FE;
            gap: 0.25rem;
            margin-bottom: 0.75rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            padding: 0.5rem 0.9rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #5B4B7A;
            border-radius: 8px 8px 0 0;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            color: #1E1B4B;
            background-color: #EDE7F6;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #6D28D9;
            font-weight: 700;
            background-color: #FDFBFF;
            border-bottom: 2px solid #7C3AED;
        }
        /* Bundle Recommendation Cards */
        .bundle-card {
            background-color: #FDFBFF;
            border: 1px solid #DDD6FE;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.75rem;
            border-top: 3px solid #6D28D9;
        }
        .bundle-card.companion {
            border-top-color: #059669;
        }
        .bundle-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.4rem;
            margin-bottom: 0.55rem;
        }
        .tag-flagship {
            font-size: 0.71rem;
            font-weight: 600;
            padding: 0.16rem 0.52rem;
            border-radius: 999px;
            background-color: #EDE9FE;
            color: #6D28D9;
            border: 1px solid #D8B4FE;
        }
        .tag-companion {
            font-size: 0.71rem;
            font-weight: 600;
            padding: 0.16rem 0.52rem;
            border-radius: 999px;
            background-color: #ECFDF5;
            color: #059669;
            border: 1px solid #A7F3D0;
        }
        .lift-badge {
            font-size: 0.72rem;
            font-weight: 700;
            color: #3B0764;
            background-color: #F3EEFA;
            padding: 0.16rem 0.5rem;
            border-radius: 6px;
        }
        .bundle-flow {
            display: flex;
            flex-direction: column;
            gap: 0.28rem;
            margin-bottom: 0.55rem;
        }
        .item-anchor {
            background-color: #F6F3FA;
            border: 1px solid #E9D5FF;
            border-left: 3px solid #6D28D9;
            border-radius: 6px;
            padding: 0.3rem 0.55rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: #1E1B4B;
        }
        .item-target {
            background-color: #F0FDF4;
            border: 1px solid #DCFCE7;
            border-left: 3px solid #10B981;
            border-radius: 6px;
            padding: 0.3rem 0.55rem;
            font-size: 0.84rem;
            font-weight: 600;
            color: #065F46;
        }
        .conf-wrap {
            margin: 0.45rem 0;
        }
        .conf-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.74rem;
            color: #5B4B7A;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .conf-track {
            width: 100%;
            height: 6px;
            background-color: #EDE9FE;
            border-radius: 999px;
            overflow: hidden;
        }
        .conf-fill {
            height: 100%;
            background: linear-gradient(90deg, #6D28D9, #A855F7);
            border-radius: 999px;
        }
        .bundle-price-row {
            background-color: #F6F3FA;
            border: 1px solid #DDD6FE;
            border-radius: 6px;
            padding: 0.42rem 0.65rem;
            font-size: 0.79rem;
            color: #1E1B4B;
            margin: 0.45rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .bundle-action {
            font-size: 0.79rem;
            color: #5B4B7A;
            margin: 0.25rem 0 0 0;
        }
        /* Metric Guide Cards */
        .guide-card {
            background-color: #FDFBFF;
            border: 1px solid #DDD6FE;
            border-left: 3px solid #6D28D9;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            height: 100%;
            margin-bottom: 0.6rem;
        }
        .guide-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #3B0764;
            margin-bottom: 0.22rem;
        }
        .guide-desc {
            font-size: 0.81rem;
            color: #5B4B7A;
            line-height: 1.45;
            margin: 0;
        }
        .section-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1E1B4B;
            margin: 0.2rem 0 0.1rem 0;
        }
        .section-caption {
            font-size: 0.83rem;
            color: #5B4B7A;
            margin-bottom: 0.75rem;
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
            padding: 0.6rem 1.15rem !important;
            background-color: #6D28D9 !important;
            color: #FFFFFF !important;
            border: 2px solid #FDFBFF !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            box-shadow: 0 6px 18px rgba(59, 7, 100, 0.22) !important;
        }
        div[data-testid="stPopover"] > button:hover {
            background-color: #7C3AED !important;
        }
        div[data-testid="stPopoverBody"] {
            width: min(410px, 92vw) !important;
            border-radius: 12px !important;
            border: 1px solid #DDD6FE !important;
            background-color: #FDFBFF !important;
            box-shadow: 0 12px 32px rgba(59, 7, 100, 0.14) !important;
        }
        .bubble-mode-pill {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background-color: #EDE9FE;
            color: #6D28D9;
            border: 1px solid #D8B4FE;
            margin-bottom: 0.45rem;
        }
        /* Muted rose with berry and plum accents */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background: #E8CDD6;
            color: #40313A;
        }
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        section[data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }
        .sb-navbar-brand {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            color: #674257;
            font-size: 1rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .sb-navbar-brand img {
            width: 38px;
            height: 38px;
            object-fit: contain;
        }
        .sb-nav-divider {
            height: 1px;
            background: #D6B6C1;
            margin: 0.25rem 0 1.1rem;
        }
        div[data-testid="stPopover"] {
            position: relative;
            bottom: auto;
            right: auto;
            z-index: 20;
            width: auto !important;
        }
        div[data-testid="stPopover"] > button {
            width: 100%;
            border: 0 !important;
            border-radius: 4px !important;
            padding: 0.55rem 0.65rem !important;
            background: transparent !important;
            color: #674257 !important;
            box-shadow: none !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stPopover"] > button:hover {
            background: #E1C8D2 !important;
        }
        .sb-header {
            background: linear-gradient(112deg, #674257 0%, #89506A 58%, #A95773 100%);
            border: 0;
            border-radius: 8px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 1.15rem;
            box-shadow: none;
        }
        h1.sb-header-title {
            color: #FFFFFF !important;
            font-size: clamp(1.35rem, 2.2vw, 1.8rem);
            letter-spacing: -0.025em;
            line-height: 1.2;
        }
        .sb-header-highlight {
            color: #F0C7BD;
        }
        .sb-header-sub {
            color: #F3E4E9;
        }
        .sb-header-divider {
            background: rgba(255, 255, 255, 0.35);
        }
        .sb-header-logo {
            background: rgba(241, 222, 230, 0.95);
            padding: 0.2rem;
            border-radius: 4px;
        }
        .badge-emerald,
        .badge-plum {
            padding: 0.25rem 0.55rem;
            border-radius: 3px;
            font-weight: 500;
        }
        .badge-emerald {
            color: #F9E8ED;
            background: rgba(215, 131, 156, 0.2);
            border: 1px solid rgba(249, 218, 228, 0.38);
        }
        .badge-plum {
            color: #F5DCCF;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }
        div[data-testid="stMetric"] {
            background: transparent;
            border: 0;
            border-left: 1px solid #D6B6C1;
            border-radius: 0;
            padding: 0.65rem 0.8rem;
            box-shadow: none;
        }
        div[data-testid="stMetricLabel"] {
            color: #796771;
            font-size: clamp(0.65rem, 0.75vw, 0.75rem);
            white-space: normal;
            line-height: 1.25;
        }
        div[data-testid="stMetricValue"] {
            color: #674257;
            font-size: clamp(0.85rem, 1.25vw, 1.2rem);
        }
        div[data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow-wrap: anywhere;
            text-overflow: clip;
        }
        div[data-testid="stMetricDelta"] {
            color: #A44D6B;
        }
        .insight-bar {
            background: #E0C6D0;
            border: 0;
            border-left: 2px solid #E8B89A;
            border-radius: 0;
            color: #59434D;
            box-shadow: none;
        }
        .insight-tag {
            background: transparent;
            color: #A44D6B;
            border: 0;
            border-radius: 0;
            padding-left: 0;
        }
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 0.4rem;
            border-bottom: 1px solid #D6B6C1;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            color: #796771;
            border-radius: 0;
        }
        div[data-testid="stTabs"] button[role="tab"]:hover {
            color: #674257;
            background: #E1C8D2;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #A44D6B;
            background: transparent;
            border-bottom-color: #D7839C;
        }
        .bundle-card {
            background: transparent;
            border: 0;
            border-top: 1px solid #D6B6C1;
            border-radius: 0;
            box-shadow: none;
            padding: 0.85rem 0.4rem;
        }
        .bundle-card.companion {
            border-top-color: #E7B8C6;
        }
        .tag-flagship,
        .lift-badge,
        .bubble-mode-pill {
            background: #E1C8D2;
            color: #674257;
            border: 0;
            border-radius: 3px;
        }
        .tag-companion {
            background: #F1E1DA;
            color: #80594F;
            border: 0;
            border-radius: 3px;
        }
        .item-anchor,
        .bundle-price-row {
            background: #EAD5DE;
            border: 0;
            border-radius: 2px;
            color: #674257;
        }
        .item-anchor {
            border-left: 2px solid #A44D6B;
        }
        .item-target {
            background: #EAD2DC;
            border: 0;
            border-left: 2px solid #D7839C;
            border-radius: 2px;
            color: #774657;
        }
        .conf-label,
        .bundle-action,
        .section-caption,
        .guide-desc {
            color: #796771;
        }
        .conf-track {
            background: #E7D1D9;
        }
        .conf-fill {
            background: #D7839C;
        }
        .guide-card {
            background: #EAD5DE;
            border: 0;
            border-left: 2px solid #E8B89A;
            border-radius: 0;
            box-shadow: none;
        }
        .guide-title,
        .section-heading {
            color: #674257;
        }
        div[data-testid="stPopover"] > button {
            background: transparent !important;
            color: #674257 !important;
            border: 0 !important;
            border-radius: 4px !important;
            box-shadow: none !important;
        }
        div[data-testid="stPopover"] > button:hover {
            background: #E1C8D2 !important;
        }
        div[data-testid="stPopoverBody"] {
            border-color: #D6B6C1 !important;
            border-radius: 4px !important;
            background: #F0E0E7 !important;
            box-shadow: none !important;
        }
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {
            border-radius: 4px;
            font-weight: 600;
            transition: border-color 120ms ease, background-color 120ms ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: #A44D6B;
            color: #783D55;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            border-radius: 4px;
        }
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {
            border: 1px solid #D6B6C1;
            border-radius: 2px;
            overflow: hidden;
        }
        /* Textured sage canvas with tinted surfaces and teal accents. */
        .stApp {
            background:
                radial-gradient(ellipse at 8% 8%, rgba(116, 173, 143, 0.30), transparent 34%),
                radial-gradient(ellipse at 92% 18%, rgba(91, 157, 132, 0.22), transparent 31%),
                linear-gradient(135deg, #E7F1EA 0%, #DDEBE2 52%, #EAF2ED 100%);
            background-attachment: fixed;
            color: #263B34;
        }
        .main .block-container {
            position: relative;
            z-index: 1;
        }
        .sb-navbar-brand,
        .guide-title,
        .section-heading {
            color: #244F47;
        }
        .sb-nav-divider,
        div[data-testid="stTabs"] [role="tablist"] {
            border-color: #C5D8CC;
        }
        .sb-nav-divider {
            background: #C5D8CC;
        }
        .sb-header {
            background: linear-gradient(112deg, #244F47 0%, #187B65 58%, #249477 100%);
            box-shadow: 0 12px 30px rgba(36, 79, 71, 0.16);
        }
        div[data-testid="stMetric"],
        .bundle-card,
        .guide-card,
        div[data-testid="stPopoverBody"] {
            background-color: rgba(240, 247, 242, 0.88) !important;
            border-color: #C5D8CC !important;
        }
        div[data-testid="stMetric"] {
            border: 1px solid #C5D8CC;
            border-top: 3px solid #16856B;
            border-radius: 10px;
            box-shadow: 0 5px 16px rgba(36, 79, 71, 0.06);
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricLabel"],
        .section-caption,
        .conf-label,
        .bundle-action,
        .guide-desc {
            color: #61766D;
        }
        div[data-testid="stMetricValue"] {
            color: #244F47;
        }
        .insight-bar,
        .item-anchor,
        .bundle-price-row,
        .guide-card {
            background: #E4EFE8;
            border-color: #C5D8CC;
        }
        .insight-bar {
            border-left-color: #16856B;
            color: #31574A;
        }
        .insight-tag,
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: #14765F;
        }
        .item-anchor {
            border-left-color: #16856B;
            color: #244F47;
        }
        .item-target {
            background: #E0F0E6;
            border-left-color: #55A985;
            color: #315F4D;
        }
        .tag-flagship,
        .lift-badge,
        .bubble-mode-pill {
            background: #DCECE2;
            color: #28644F;
        }
        .tag-companion {
            background: #E4EFE8;
            color: #315F4D;
        }
        .conf-track {
            background: #D6E8DC;
        }
        .conf-fill {
            background: linear-gradient(90deg, #16856B, #62B89A);
        }
        div[data-testid="stTabs"] button[role="tab"]:hover,
        div[data-testid="stPopover"] > button:hover {
            background: #DCECE2;
        }
        div[data-testid="stPopover"] > button {
            color: #315F4D !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: #16856B;
            color: #176B58;
        }
        div[data-testid="stDataFrame"],
        div[data-testid="stTable"] {
            border-color: #C5D8CC;
        }
        @media (max-width: 768px) {
            .main .block-container {
                padding: 1rem 1rem 2rem;
            }
            .sb-header {
                padding: 1rem;
            }
            .sb-header-left {
                align-items: flex-start;
                gap: 0.7rem;
            }
            .sb-header-logo {
                height: 38px;
            }
            .sb-header-badges {
                width: 100%;
            }
            div[data-testid="stMetric"] {
                padding: 0.55rem 0.4rem;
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
        font=dict(family="Inter, sans-serif", color=TEXT_PRIMARY, size=12),
        title_font=dict(size=14, color=TEXT_PRIMARY),
        paper_bgcolor=SURFACE_CARD,
        plot_bgcolor=SURFACE_PLOT,
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER_SUBTLE, tickfont=dict(color=TEXT_MUTED)),
        yaxis=dict(gridcolor=BORDER_SUBTLE, zerolinecolor=BORDER_SUBTLE, tickfont=dict(color=TEXT_MUTED)),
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
        title="Peta Kekuatan Aturan: Support vs. Confidence (Ukuran & Warna = Lift)",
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
        marker=dict(line=dict(width=1, color=TEXT_PRIMARY), opacity=0.86),
    )
    _apply_chart_theme(fig, height=385)
    fig.update_layout(
        xaxis_title="Support (% Keranjang Mengandung Kombinasi)",
        yaxis_title="Confidence (% Peluang Pembelian Lanjutan)",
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
        _apply_chart_theme(fig, height=420)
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
        width = min(max(1.4, lift_val * 0.42), 5.0)
        edge_color = "rgba(82, 199, 211, 0.62)" if lift_val >= 3.0 else "rgba(36, 74, 99, 0.38)"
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
    node_colors = [BLUSH_ACCENT if degree[n] >= max_deg * 0.65 else PLUM_DARK for n in nodes]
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
                line=dict(width=2, color=SURFACE_CARD),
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
    """Render clean, scannable bundle cards in a responsive 3-column grid."""
    top_bundles = filtered_rules.head(6)
    cols_per_row = 3

    for start_idx in range(0, len(top_bundles), cols_per_row):
        chunk = top_bundles.iloc[start_idx : start_idx + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (_, row) in zip(cols, chunk.iterrows()):
            goal = str(row["Kategori Strategi"])
            is_flagship = goal == GOAL_FLAGSHIP
            short_goal = "Produk Unggulan" if is_flagship else "Perputaran Stok"
            tag_cls = "tag-flagship" if is_flagship else "tag-companion"
            card_cls = "bundle-card" if is_flagship else "bundle-card companion"

            ant_safe = html.escape(str(row["Produk Awal"]))
            cons_safe = html.escape(str(row["Produk Rekomendasi"]))
            conf_pct = float(row["Confidence"]) * 100
            action_cue = (
                "Jadikan SKU Paket Hemat utama"
                if is_flagship
                else "Pasang sebagai add-on di checkout"
            )

            price_html = ""
            if has_price and pd.notna(row["Saran Harga Bundle"]):
                bundle_txt = format_currency(row["Saran Harga Bundle"], use_idr)
                uplift_pct = row["Potensi Kenaikan AOV (%)"]
                uplift_txt = f"+{uplift_pct:.0f}% AOV" if pd.notna(uplift_pct) else ""
                price_html = (
                    f"<div class='bundle-price-row'>"
                    f"<span><b>Saran Paket:</b> {bundle_txt}</span>"
                    f"<span style='color:#A44D6B; font-weight:700;'>{uplift_txt}</span>"
                    f"</div>"
                )

            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div>
                            <div class="bundle-top">
                                <span class="{tag_cls}">{short_goal}</span>
                                <span class="lift-badge">Lift {row['Lift']:.1f}x</span>
                            </div>
                            <div class="bundle-flow">
                                <div class="item-anchor">{ant_safe}</div>
                                <div class="item-target">+ {cons_safe}</div>
                            </div>
                            <div class="conf-wrap">
                                <div class="conf-label">
                                    <span>Peluang Beli Bersama</span>
                                    <span>{conf_pct:.0f}%</span>
                                </div>
                                <div class="conf-track">
                                    <div class="conf-fill" style="width:{min(conf_pct, 100.0):.1f}%;"></div>
                                </div>
                            </div>
                            {price_html}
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
    st.markdown("<div class='section-heading'>Simulator Buat Paket Bundling Sendiri</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-caption'>Pilih produk utama, tentukan pendamping dan diskon untuk menghitung estimasi kenaikan omzet.</div>",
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
) -> None:
    """Render the assistant popover in the top navigation."""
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

    with st.popover("Asisten", use_container_width=True):
        st.markdown("**Asisten Analitik SmartBundle**")
        user_gemini_key = st.text_input(
            "Google Gemini API Key (Opsional)",
            type="password",
            placeholder="Kosongkan untuk Analis Lokal",
            help="Isi jika ingin menggunakan Gemini AI.",
            key="gemini_api_key",
        )
        secrets_obj = st.secrets if hasattr(st, "secrets") else None
        api_key = get_configured_gemini_key(user_gemini_key, secrets_obj)
        st.caption("Gemini AI aktif." if api_key else "Mode Analis Lokal aktif.")
        mode_badge = (
            "Gemini AI (gemini-2.5-flash)"
            if api_key
            else "Analis Lokal Aktif"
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
    icon_b64 = _load_logo_base64(str(ICON_PATH))

    # ------------------------------------------------------------------
    # Top navigation: Data, Mapping, Analysis, Filters and Assistant
    # ------------------------------------------------------------------
    nav_columns = st.columns([1.25, 0.9, 0.9, 1, 0.8, 0.9], gap="small", vertical_alignment="center")
    brand_nav, data_nav, mapping_nav, analysis_nav, filters_nav, assistant_nav = nav_columns

    with brand_nav:
        if icon_b64:
            st.markdown(
                f"""
                <div class="sb-navbar-brand">
                    <img src="data:image/png;base64,{icon_b64}" alt="SmartBundle"/>
                    <span>SmartBundle</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### SmartBundle")

    with data_nav:
        with st.popover("Data", use_container_width=True):
            st.markdown("#### Sumber Data")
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
                label="📥 Unduh Template CSV",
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

    st.markdown("<div class='sb-nav-divider'></div>", unsafe_allow_html=True)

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

    # Fill the filters and assistant slots after analysis data is available.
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

    with assistant_nav:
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
        )

    # ------------------------------------------------------------------
    # Dashboard Hero
    # ------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="sb-header">
            <div class="sb-header-left">
                <div>
                    <h1 class="sb-header-title">Dashboard Strategi Bundling &amp; <span class="sb-header-highlight">Optimasi AOV</span></h1>
                    <p class="sb-header-sub">Analisis pola keranjang belanja berbasis FP-Growth untuk rekomendasi paket produk.</p>
                </div>
            </div>
            <div class="sb-header-badges">
                <span class="badge-emerald">&#9679; FP-Growth Aktif</span>
                <span class="badge-plum">{html.escape(source_label)} &bull; {stats.clean_rows:,} baris</span>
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
    # KPI Summary Row
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Compact Auto-Insight Bar
    # ------------------------------------------------------------------
    if not filtered_rules.empty:
        best_rule = filtered_rules.iloc[0]
        top_prod_name = str(product_stats.iloc[0]["Product"]) if not product_stats.empty else "-"
        top_prod_supp = float(product_stats.iloc[0]["support_pct"]) if not product_stats.empty else 0.0
        st.markdown(
            f"""
            <div class="insight-bar">
                <span class="insight-tag">RINGKASAN</span>
                <b>{basket_profile['multi_item_pct']:.0f}%</b> transaksi berisi ≥2 item &bull;
                Produk terlaris: <b>{html.escape(top_prod_name)}</b> ({top_prod_supp:.0f}%) &bull;
                Pasangan terkuat: <b>{html.escape(str(best_rule['Produk Awal']))} + {html.escape(str(best_rule['Produk Rekomendasi']))}</b>
                (Lift {best_rule['Lift']:.1f}x, Conf {best_rule['Confidence']*100:.0f}%).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Graceful Empty-State Handling when Rules == 0
    # ------------------------------------------------------------------
    if rules_df.empty:
        st.warning(
            "### Belum Ada Aturan Asosiasi yang Lolos Threshold\n"
            f"Pengaturan saat ini (**Min. Support = {min_support:.3f}**, **Min. Confidence = {min_confidence:.2f}**, "
            f"**Min. Lift = {min_lift:.2f}**) menghasilkan **{len(frequent_itemsets)} frequent itemset**, namun **0 aturan bundling**.\n\n"
            "**Panduan Penyesuaian Slider:**\n"
            "- Buka menu **Analisis** lalu pilih preset **Longgar**, atau turunkan **Minimum Support** (mis. ke `0.010` atau `0.005`).\n"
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
                "Pilih **Semua Rekomendasi** atau longgarkan threshold Support/Confidence/Lift di menu **Analisis**."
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
                    color_discrete_sequence=[ROSE_PRIMARY],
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
                color_discrete_sequence=[BLUSH_ACCENT],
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

if __name__ == "__main__":
    main()
