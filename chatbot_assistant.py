"""AI & Rule-Based Analytics Chatbot Assistant for SmartBundle."""

from __future__ import annotations

import os
from typing import Any
import numpy as np
import pandas as pd
import requests

from fpgrowth_engine import GOAL_COMPANION, GOAL_FLAGSHIP


GEMINI_MODEL_DEFAULT = "gemini-2.5-flash"


def _fmt_price(val: float | int, use_idr: bool) -> str:
    if pd.isna(val):
        return "-"
    if use_idr:
        return f"Rp {float(val):,.0f}".replace(",", ".")
    return f"{float(val):,.2f}"


def get_configured_gemini_key(user_input_key: str = "", secrets_obj: Any = None) -> str:
    """Resolve Gemini API key from user input, Streamlit secrets, or environment."""
    if user_input_key and user_input_key.strip():
        return user_input_key.strip()
    if secrets_obj is not None:
        try:
            sec_key = secrets_obj.get("GEMINI_API_KEY", "")
            if sec_key:
                return str(sec_key).strip()
        except Exception:  # noqa: BLE001
            pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def build_data_context(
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
) -> str:
    """Summarize the live dashboard state into structured text for LLM grounding."""
    lines = [
        f"Sumber Data: {source_label}",
        f"Transaksi Unik (InvoiceNo): {stats.unique_invoices:,}",
        f"Produk Unik: {stats.unique_products:,}",
        f"Baris Transaksi Bersih: {stats.clean_rows:,} (Dihapus kosong={stats.dropped_missing}, batal={stats.dropped_cancelled}, non-positif={stats.dropped_non_positive})",
        f"Rata-rata Item/Keranjang: {basket_profile.get('avg_basket_size', 0.0):.2f} | Keranjang >=2 item: {basket_profile.get('multi_item_pct', 0.0):.1f}%",
        f"Threshold FP-Growth: min_support={min_support:.3f}, min_confidence={min_confidence:.2f}, min_lift={min_lift:.2f}",
    ]
    if stats.has_price and not np.isnan(avg_order_value):
        lines.append(f"Rata-rata AOV Keranjang: {_fmt_price(avg_order_value, use_idr)}")

    if not product_stats.empty:
        lines.append("\nTop 8 Produk Terlaris:")
        for _, row in product_stats.head(8).iterrows():
            price_txt = f" | Harga rata2 {_fmt_price(row['avg_price'], use_idr)}" if stats.has_price else ""
            lines.append(
                f"- {row['Product']}: {int(row['tx_count'])} transaksi ({row['support_pct']:.1f}%){price_txt}"
            )

    if rules_df.empty:
        lines.append("\nAturan Asosiasi: 0 aturan lolos filter/threshold saat ini.")
    else:
        lines.append(f"\nTotal Aturan Lolos Filter: {len(rules_df)}. Top 12 Rekomendasi Bundling:")
        for idx, row in rules_df.head(12).iterrows():
            price_note = ""
            if stats.has_price and pd.notna(row.get("Saran Harga Bundle")):
                price_note = f", Saran Harga Bundle={_fmt_price(row['Saran Harga Bundle'], use_idr)}"
            lines.append(
                f"{idx + 1}. {row['Produk Awal']} -> {row['Produk Rekomendasi']} "
                f"[{row['Kategori Strategi']} | {row['Kekuatan']}] "
                f"(Supp={row['Support']*100:.2f}%, Conf={row['Confidence']*100:.1f}%, "
                f"Lift={row['Lift']:.2f}x, Zhang={row['Zhang Metric']:.2f}{price_note})"
            )

    return "\n".join(lines)


def ask_gemini_api(
    question: str,
    history: list[dict[str, str]],
    context_text: str,
    api_key: str,
    model: str = GEMINI_MODEL_DEFAULT,
) -> str:
    """Query Google Gemini REST API with live SmartBundle analytics context."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    system_instruction = (
        "Kamu adalah Asisten Analitik SmartBundle untuk Digital Entrepreneur dan mahasiswa Data Mining 2. "
        "Jawab dalam Bahasa Indonesia yang jelas, ramah, ringkas, dan praktis. "
        "Gunakan HANYA angka dan fakta dari KONTEKS DATA DASHBOARD di bawah ini—jangan mengarang produk atau metrik baru. "
        "Jika pengguna bertanya soal strategi bisnis atau metrik FP-Growth (Support, Confidence, Lift, Leverage, Conviction, Zhang's Metric), "
        "berikan penjelasan yang mudah dipahami disertai contoh nyata dari konteks data aktif.\n\n"
        f"=== KONTEKS DATA DASHBOARD ===\n{context_text}"
    )

    contents: list[dict[str, Any]] = []
    for msg in history[-6:]:
        role = "user" if msg.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": str(msg.get("content", ""))}]})
    contents.append({"role": "user", "parts": [{"text": question}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 700},
    }

    resp = requests.post(url, json=payload, timeout=25)
    if resp.status_code != 200:
        detail = resp.text[:250]
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {detail}")

    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini API tidak mengembalikan kandidat jawaban.")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(str(p.get("text", "")) for p in parts).strip()
    if not text:
        raise RuntimeError("Respons Gemini API kosong.")
    return text


def answer_locally(
    question: str,
    stats: Any,
    basket_profile: dict[str, Any],
    product_stats: pd.DataFrame,
    rules_df: pd.DataFrame,
    use_idr: bool,
    avg_order_value: float,
) -> str:
    """Built-in data-aware assistant that works offline with zero API keys."""
    q = question.strip().lower()

    # 1. Check if user asks about a specific product present in the catalog
    if not product_stats.empty:
        matched_products = [
            str(p) for p in product_stats["Product"]
            if len(str(p)) >= 4 and any(tok in str(p).lower() for tok in q.split() if len(tok) >= 4)
        ]
        # Prefer exact substring match first
        exact_subs = [str(p) for p in product_stats["Product"] if str(p).lower() in q]
        target_prods = exact_subs or matched_products
        if target_prods and not any(kw in q for kw in ("metrik", "apa itu", "arti", "rumus")):
            prod = target_prods[0]
            p_row = product_stats[product_stats["Product"] == prod].iloc[0]
            lines = [
                f"**Analisis Produk: {prod}**",
                f"- Muncul di **{int(p_row['tx_count']):,} transaksi** ({p_row['support_pct']:.1f}% dari seluruh keranjang).",
            ]
            if stats.has_price and pd.notna(p_row.get("avg_price")):
                lines.append(f"- Harga rata-rata: **{_fmt_price(p_row['avg_price'], use_idr)}**.")

            if not rules_df.empty:
                rel = rules_df[
                    rules_df["antecedents_set"].apply(lambda s: prod in s)
                    | rules_df["consequents_set"].apply(lambda s: prod in s)
                ].head(4)
                if not rel.empty:
                    lines.append("\n**Rekomendasi Pasangan Bundling Terkait:**")
                    for _, r in rel.iterrows():
                        lines.append(
                            f"- **{r['Produk Awal']} → {r['Produk Rekomendasi']}** "
                            f"(Confidence **{r['Confidence']*100:.1f}%**, Lift **{r['Lift']:.2f}x**, *{r['Kategori Strategi']}*)"
                        )
                else:
                    lines.append("\nBelum ada aturan asosiasi yang melibatkan produk ini pada threshold saat ini. Coba turunkan `Minimum Support` atau `Minimum Confidence` di sidebar.")
            return "\n".join(lines)

    # 2. Data Mining 2 metric explanations
    if any(kw in q for kw in ("support", "confidence", "lift", "leverage", "conviction", "zhang", "fp-growth", "fpgrowth", "metrik")):
        avg_lift_txt = f"{rules_df['Lift'].mean():.2f}x" if not rules_df.empty else "-"
        max_lift_txt = f"{rules_df['Lift'].max():.2f}x" if not rules_df.empty else "-"
        return (
            "**Panduan Ringkas Metrik FP-Growth (Data Mining 2):**\n"
            "- **Support:** Seberapa sering paket muncul di seluruh transaksi (misal 5% = 5 dari 100 invoice).\n"
            "- **Confidence:** Peluang pembeli produk A ikut membeli produk B (ideal ≥ 30%).\n"
            "- **Lift:** Kekuatan keterkaitan nyata dibanding kebetulan (`> 1.0` positif, `≥ 2.0` kuat).\n"
            "- **Leverage:** Selisih frekuensi aktual terhadap ekspektasi independen.\n"
            "- **Conviction & Zhang's Metric:** Mengukur arah sebab-akibat aturan dan mengoreksi bias produk populer.\n\n"
            f"Pada dataset aktif Anda saat ini, rata-rata Lift aturan yang lolos adalah **{avg_lift_txt}** (maksimum **{max_lift_txt}**)."
        )

    # 3. Stock turnover / companion queries
    if any(kw in q for kw in ("stok", "lambat", "companion", "pendamping", "habis", "clear")):
        if rules_df.empty:
            return "Belum ada aturan yang lolos filter saat ini. Turunkan threshold di sidebar (coba preset **Longgar**) untuk melihat kandidat paket perputaran stok."
        comp_rules = rules_df[rules_df["Kategori Strategi"] == GOAL_COMPANION].head(5)
        if comp_rules.empty:
            return "Saat ini tidak ada aturan berkategori **Perputaran Stok / Companion** pada filter aktif. Coba pilih tujuan **Semua Rekomendasi** di sidebar."
        lines = ["**Top Rekomendasi Paket Perputaran Stok (Companion):**"]
        for _, r in comp_rules.iterrows():
            lines.append(
                f"- Jadikan **{r['Produk Awal']}** sebagai pancingan untuk mendorong **{r['Produk Rekomendasi']}** "
                f"(Confidence **{r['Confidence']*100:.1f}%**, Lift **{r['Lift']:.2f}x**)."
            )
        return "\n".join(lines)

    # 4. Best bundles / AOV / recommendations
    if any(kw in q for kw in ("bundle", "bundling", "paket", "rekomendasi", "aov", "omzet", "promo", "terbaik", "unggulan", "flagship")):
        if rules_df.empty:
            return (
                "Belum ada aturan asosiasi yang lolos threshold saat ini. "
                "Klik preset **Longgar** di sidebar atau turunkan *Minimum Support* / *Minimum Confidence*."
            )
        top_r = rules_df.head(5)
        lines = ["**Top 5 Rekomendasi Paket Bundling Prioritas:**"]
        for idx, r in top_r.iterrows():
            price_info = ""
            if stats.has_price and pd.notna(r.get("Saran Harga Bundle")):
                price_info = f" | Saran Harga Paket: **{_fmt_price(r['Saran Harga Bundle'], use_idr)}** (+{r['Potensi Kenaikan AOV (%)']:.0f}% AOV)"
            lines.append(
                f"{idx + 1}. **{r['Produk Awal']} → {r['Produk Rekomendasi']}** "
                f"(Lift **{r['Lift']:.2f}x**, Conf **{r['Confidence']*100:.1f}%**, {r['Kategori Strategi']}{price_info})"
            )
        return "\n".join(lines)

    # 5. Top products / data overview / basket profile
    if any(kw in q for kw in ("laris", "populer", "top", "produk", "data", "transaksi", "keranjang", "ringkasan", "summary")):
        lines = [
            "**Ringkasan Dataset Aktif:**",
            f"- Total transaksi bersih: **{stats.unique_invoices:,} invoice** ({stats.clean_rows:,} baris item) dengan **{stats.unique_products:,} SKU unik**.",
            f"- Rata-rata isi keranjang: **{basket_profile.get('avg_basket_size', 0.0):.2f} item/invoice** (**{basket_profile.get('multi_item_pct', 0.0):.1f}%** berisi ≥ 2 produk).",
        ]
        if stats.has_price and not np.isnan(avg_order_value):
            lines.append(f"- Rata-rata nilai keranjang (AOV): **{_fmt_price(avg_order_value, use_idr)}**.")
        if not product_stats.empty:
            lines.append("\n**5 Produk Paling Sering Dibeli:**")
            for _, p in product_stats.head(5).iterrows():
                lines.append(f"- **{p['Product']}**: {int(p['tx_count']):,} transaksi ({p['support_pct']:.1f}%)")
        return "\n".join(lines)

    # Default helpful response
    top_pair = (
        f"**{rules_df.iloc[0]['Produk Awal']} → {rules_df.iloc[0]['Produk Rekomendasi']}** (Lift {rules_df.iloc[0]['Lift']:.2f}x)"
        if not rules_df.empty
        else "belum ada aturan pada threshold saat ini"
    )
    return (
        f"Halo! Saya **SmartBundle Assistant**. Saat ini saya membaca **{stats.unique_invoices:,} transaksi** "
        f"dan **{len(rules_df):,} aturan bundling** (rekomendasi terkuat: {top_pair}).\n\n"
        "Anda bisa menanyakan hal-hal seperti:\n"
        "- *\"Apa 5 rekomendasi bundling terbaik untuk menaikkan AOV?\"*\n"
        "- *\"Paket apa yang cocok untuk mempercepat perputaran stok?\"*\n"
        "- *\"Produk apa yang paling laris di data ini?\"*\n"
        "- *\"Jelaskan arti Lift, Confidence, dan Zhang's Metric\"*\n"
        "- Atau sebutkan nama produk tertentu untuk melihat pasangan bundling-nya!"
    )


def generate_chat_reply(
    question: str,
    history: list[dict[str, str]],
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
    api_key: str = "",
) -> tuple[str, str]:
    """Return (reply_markdown, mode_badge) using Gemini API if key is present, else local engine."""
    if api_key:
        context_text = build_data_context(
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
        )
        try:
            reply = ask_gemini_api(
                question=question,
                history=history,
                context_text=context_text,
                api_key=api_key,
            )
            return reply, "Gemini AI"
        except Exception as exc:  # noqa: BLE001
            fallback = answer_locally(
                question=question,
                stats=stats,
                basket_profile=basket_profile,
                product_stats=product_stats,
                rules_df=rules_df,
                use_idr=use_idr,
                avg_order_value=avg_order_value,
            )
            return (
                f"*(Catatan: Koneksi Gemini API gagal: `{exc}`. Beralih otomatis ke Analis Lokal SmartBundle.)*\n\n{fallback}",
                "Analis Lokal (Fallback)",
            )

    reply = answer_locally(
        question=question,
        stats=stats,
        basket_profile=basket_profile,
        product_stats=product_stats,
        rules_df=rules_df,
        use_idr=use_idr,
        avg_order_value=avg_order_value,
    )
    return reply, "Analis Lokal (Gratis Tanpa API Key)"
