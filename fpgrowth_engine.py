"""FP-Growth frequent itemset mining, Data Mining 2 metrics, and EDA helpers for SmartBundle."""

from __future__ import annotations

import inspect
from typing import Any
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth


GOAL_ALL = "Semua Rekomendasi"
GOAL_FLAGSHIP = "Produk Unggulan / Flagship"
GOAL_COMPANION = "Perputaran Stok / Companion"


def _format_itemset(items: frozenset[str] | set[str]) -> str:
    return " + ".join(sorted(str(x) for x in items))


def _call_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float,
    num_itemsets: int,
) -> pd.DataFrame:
    """Call mlxtend.association_rules safely across mlxtend versions."""
    sig = inspect.signature(association_rules)
    kwargs: dict[str, Any] = {
        "metric": "confidence",
        "min_threshold": min_confidence,
    }
    if "num_itemsets" in sig.parameters:
        kwargs["num_itemsets"] = num_itemsets
    return association_rules(frequent_itemsets, **kwargs)


def compute_product_stats(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-product transaction frequency, unit volume, and average price."""
    if clean_df.empty:
        return pd.DataFrame(columns=["Product", "tx_count", "total_qty", "avg_price", "support_pct"])

    agg_spec: dict[str, tuple[str, str]] = {
        "tx_count": ("InvoiceNo", "nunique"),
        "total_qty": ("Quantity", "sum"),
    }
    if "UnitPrice" in clean_df.columns:
        agg_spec["avg_price"] = ("UnitPrice", "mean")

    stats = clean_df.groupby("Product", as_index=False).agg(**agg_spec)
    if "avg_price" not in stats.columns:
        stats["avg_price"] = np.nan
    total_invoices = max(int(clean_df["InvoiceNo"].nunique()), 1)
    stats["support_pct"] = (stats["tx_count"] / total_invoices) * 100
    return stats.sort_values("tx_count", ascending=False).reset_index(drop=True)


def compute_basket_profile(basket_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict[str, Any]:
    """Compute basket-size distribution and optional daily transaction trend for EDA."""
    if basket_df.empty:
        return {
            "avg_basket_size": 0.0,
            "multi_item_pct": 0.0,
            "single_item_count": 0,
            "multi_item_count": 0,
            "size_distribution": pd.DataFrame(columns=["Ukuran Keranjang", "Jumlah Transaksi"]),
            "daily_trend": pd.DataFrame(),
        }

    basket_sizes = basket_df.sum(axis=1)
    single_count = int((basket_sizes == 1).sum())
    multi_count = int((basket_sizes >= 2).sum())
    total_baskets = max(len(basket_sizes), 1)

    capped_sizes = basket_sizes.clip(upper=6).astype(int)
    dist_series = capped_sizes.value_counts().sort_index()
    dist_rows = []
    for size_val, cnt in dist_series.items():
        label = f"{size_val} item" if size_val < 6 else "6+ item"
        dist_rows.append({"Ukuran Keranjang": label, "Jumlah Transaksi": int(cnt)})

    daily_trend = pd.DataFrame()
    if "InvoiceDate" in clean_df.columns and clean_df["InvoiceDate"].notna().any():
        dated = clean_df.dropna(subset=["InvoiceDate"]).copy()
        dated["Tanggal"] = dated["InvoiceDate"].dt.date
        agg_map: dict[str, tuple[str, str]] = {"Transaksi": ("InvoiceNo", "nunique")}
        if "LineTotal" in dated.columns:
            agg_map["Omzet"] = ("LineTotal", "sum")
        daily_trend = dated.groupby("Tanggal", as_index=False).agg(**agg_map).sort_values("Tanggal")

    return {
        "avg_basket_size": float(basket_sizes.mean()),
        "multi_item_pct": (multi_count / total_baskets) * 100,
        "single_item_count": single_count,
        "multi_item_count": multi_count,
        "size_distribution": pd.DataFrame(dist_rows),
        "daily_trend": daily_trend,
    }


def _classify_bundle_goal(
    ant_support: float,
    cons_support: float,
    median_support: float,
) -> str:
    """Classify rule into Flagship vs Companion inventory-turnover strategy."""
    ratio = cons_support / max(ant_support, 1e-9)
    if cons_support <= median_support or ratio < 0.85:
        return GOAL_COMPANION
    return GOAL_FLAGSHIP


def _classify_strength(lift: float, zhang: float) -> str:
    """Categorize association strength using both Lift and Zhang's Metric."""
    if lift >= 3.0 and zhang >= 0.50:
        return "Sangat Kuat"
    if lift >= 1.5 and zhang >= 0.25:
        return "Kuat"
    return "Moderat"


def _build_interpretation(
    antecedent: str,
    consequent: str,
    confidence: float,
    lift: float,
    goal: str,
) -> str:
    """Create concise Indonesian business interpretation for a rule."""
    pct = confidence * 100
    base = (
        f"Pembeli {antecedent} berpeluang {pct:.1f}% ikut membeli {consequent} "
        f"(asosiasi {lift:.2f}x lebih tinggi dari pembelian acak)."
    )
    if goal == GOAL_COMPANION:
        return f"{base} Cocok dijadikan add-on/paket pendamping untuk mempercepat perputaran stok {consequent}."
    return f"{base} Ideal sebagai paket bundling unggulan untuk mendorong kenaikan AOV."


def _build_strategy_tip(
    antecedent: str,
    consequent: str,
    goal: str,
    confidence: float,
    lift: float,
) -> str:
    """Create actionable execution advice for digital entrepreneurs."""
    if goal == GOAL_COMPANION:
        return (
            f"Jadikan {antecedent} sebagai produk pancingan (traffic driver) dan tawarkan {consequent} "
            f"sebagai add-on diskon di halaman keranjang/checkout untuk menghabiskan stok lebih cepat "
            f"(tingkat konversi historis {confidence * 100:.0f}%, Lift {lift:.2f}x)."
        )
    return (
        f"Gabungkan {antecedent} + {consequent} ke dalam satu SKU 'Paket Hemat Unggulan' di etalase utama "
        f"dan iklan agar nilai transaksi rata-rata (AOV) meningkat secara konsisten."
    )


def mine_association_rules(
    basket_df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.30,
    min_lift: float = 1.10,
    max_len: int = 3,
    product_stats: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run FP-Growth on a boolean basket matrix and return (frequent_itemsets, rules_df)."""
    if basket_df is None or basket_df.empty or basket_df.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()

    frequent_itemsets = fpgrowth(
        basket_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()

    if not (frequent_itemsets["itemsets"].str.len() >= 2).any():
        return frequent_itemsets, pd.DataFrame()

    rules = _call_association_rules(
        frequent_itemsets=frequent_itemsets,
        min_confidence=min_confidence,
        num_itemsets=len(basket_df),
    )
    if rules.empty:
        return frequent_itemsets, pd.DataFrame()

    rules = rules[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return frequent_itemsets, pd.DataFrame()

    item_supports = basket_df.mean(axis=0).to_dict()
    median_support = float(np.median(list(item_supports.values()))) if item_supports else 0.0

    price_map: dict[str, float] = {}
    if product_stats is not None and not product_stats.empty and "avg_price" in product_stats.columns:
        valid_prices = product_stats.dropna(subset=["avg_price"])
        price_map = dict(zip(valid_prices["Product"], valid_prices["avg_price"]))

    records: list[dict[str, object]] = []
    for _, row in rules.iterrows():
        ant_set = row["antecedents"]
        cons_set = row["consequents"]
        ant_str = _format_itemset(ant_set)
        cons_str = _format_itemset(cons_set)

        ant_supp = float(np.mean([item_supports.get(i, 0.0) for i in ant_set]))
        cons_supp = float(np.mean([item_supports.get(i, 0.0) for i in cons_set]))

        goal = _classify_bundle_goal(ant_supp, cons_supp, median_support)
        support_val = float(row["support"])
        conf_val = float(row["confidence"])
        lift_val = float(row["lift"])
        leverage_val = float(row["leverage"]) if "leverage" in row else np.nan
        conviction_raw = float(row["conviction"]) if "conviction" in row else np.nan
        conviction_capped = 99.9 if (pd.notna(conviction_raw) and np.isinf(conviction_raw)) else conviction_raw
        zhang_val = float(row["zhangs_metric"]) if "zhangs_metric" in row and pd.notna(row["zhangs_metric"]) else 0.0

        strength_label = _classify_strength(lift_val, zhang_val)

        ant_price = float(sum(price_map.get(str(i), np.nan) for i in ant_set)) if price_map else np.nan
        cons_price = float(sum(price_map.get(str(i), np.nan) for i in cons_set)) if price_map else np.nan
        has_valid_price = not (np.isnan(ant_price) or np.isnan(cons_price))

        normal_total = (ant_price + cons_price) if has_valid_price else np.nan
        if has_valid_price:
            discounted = normal_total * 0.92
            bundle_price = round(discounted, -2) if normal_total >= 1000 else round(discounted, 2)
            aov_uplift_amt = max(0.0, bundle_price - ant_price)
            aov_uplift_pct = ((aov_uplift_amt / ant_price) * 100) if ant_price > 0 else np.nan
        else:
            bundle_price = np.nan
            aov_uplift_amt = np.nan
            aov_uplift_pct = np.nan

        pair_signature = tuple(sorted(str(x) for x in (set(ant_set) | set(cons_set))))

        records.append(
            {
                "antecedents_set": tuple(sorted(str(x) for x in ant_set)),
                "consequents_set": tuple(sorted(str(x) for x in cons_set)),
                "_pair_signature": pair_signature,
                "Produk Awal": ant_str,
                "Produk Rekomendasi": cons_str,
                "Aturan": f"{ant_str}  ->  {cons_str}",
                "Kategori Strategi": goal,
                "Kekuatan": strength_label,
                "Support": support_val,
                "Confidence": conf_val,
                "Lift": lift_val,
                "Leverage": leverage_val,
                "Conviction": conviction_capped,
                "Zhang Metric": zhang_val,
                "Antecedent Support": ant_supp,
                "Consequent Support": cons_supp,
                "Harga Awal": ant_price,
                "Harga Rekomendasi": cons_price,
                "Harga Normal Paket": normal_total,
                "Saran Harga Bundle": bundle_price,
                "Estimasi Tambahan AOV": aov_uplift_amt,
                "Potensi Kenaikan AOV (%)": aov_uplift_pct,
                "Interpretasi Bisnis": _build_interpretation(ant_str, cons_str, conf_val, lift_val, goal),
                "Strategi Eksekusi": _build_strategy_tip(ant_str, cons_str, goal, conf_val, lift_val),
                "_score": (lift_val * 0.40) + (conf_val * 3.0 * 0.30) + (zhang_val * 2.5 * 0.15) + (support_val * 10.0 * 0.15),
            }
        )

    result_df = (
        pd.DataFrame(records)
        .sort_values(by=["_score", "Lift", "Confidence"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return frequent_itemsets, result_df


def deduplicate_symmetric_rules(rules_df: pd.DataFrame) -> pd.DataFrame:
    """Keep the strongest directional rule per unique product combination."""
    if rules_df.empty or "_pair_signature" not in rules_df.columns:
        return rules_df
    dedup = (
        rules_df.sort_values(by=["Confidence", "Conviction", "Lift"], ascending=[False, False, False])
        .drop_duplicates(subset=["_pair_signature"], keep="first")
        .sort_values(by=["_score", "Lift", "Confidence"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return dedup


def build_affinity_matrix(rules_df: pd.DataFrame, max_items: int = 12) -> pd.DataFrame:
    """Build a 1-to-1 Lift matrix across top connected products for heatmap visualization."""
    if rules_df.empty:
        return pd.DataFrame()

    pair_rules = rules_df[
        (rules_df["antecedents_set"].str.len() == 1) & (rules_df["consequents_set"].str.len() == 1)
    ].copy()
    if pair_rules.empty:
        return pd.DataFrame()

    pair_rules["ant"] = pair_rules["Produk Awal"]
    pair_rules["cons"] = pair_rules["Produk Rekomendasi"]

    # Choose top products appearing most often in strong rules
    top_items = (
        pd.concat([pair_rules["ant"], pair_rules["cons"]])
        .value_counts()
        .head(max_items)
        .index.tolist()
    )
    sub = pair_rules[pair_rules["ant"].isin(top_items) & pair_rules["cons"].isin(top_items)]
    matrix = sub.pivot_table(index="ant", columns="cons", values="Lift", aggfunc="max")
    return matrix
