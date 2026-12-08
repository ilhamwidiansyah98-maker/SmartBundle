"""Data loading, flexible column mapping, cleaning, and basket matrix builder."""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any
import pandas as pd


NONE_OPTION = "(Tidak digunakan)"


@dataclass(frozen=True)
class ColumnMapping:
    """User-selected column mapping from raw transaction data."""

    invoice: str
    product: str
    quantity: str | None = None
    unit_price: str | None = None
    invoice_date: str | None = None


@dataclass(frozen=True)
class CleaningStats:
    """Summary of preprocessing and data quality checks."""

    raw_rows: int
    clean_rows: int
    dropped_missing: int
    dropped_cancelled: int
    dropped_non_positive: int
    unique_invoices: int
    unique_products: int
    has_quantity: bool
    has_price: bool
    has_date: bool


def load_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame with encoding fallback."""
    filename = getattr(uploaded_file, "name", "").lower()
    raw_bytes = uploaded_file.getvalue()

    if filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw_bytes))

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            text_stream = io.StringIO(raw_bytes.decode(encoding))
            df = pd.read_csv(text_stream, sep=None, engine="python")
            if df.shape[1] >= 1:
                return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    raise ValueError(f"Gagal membaca file CSV: {last_error}")


def _find_matching_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        col_low = col.strip().lower()
        if any(cand in col_low for cand in candidates):
            return col
    return None


def guess_column_mapping(df: pd.DataFrame) -> dict[str, str]:
    """Guess reasonable default column names for transaction datasets."""
    cols = list(df.columns)

    invoice = _find_matching_column(
        cols,
        ["invoiceno", "invoice_no", "invoice", "transaction_id", "order_id", "no_faktur", "nota", "id_transaksi"],
    ) or (cols[0] if cols else "")

    remaining = [c for c in cols if c != invoice]
    product = _find_matching_column(
        remaining,
        ["description", "product", "product_name", "item", "item_name", "nama_produk", "produk", "stockname"],
    ) or (remaining[0] if remaining else invoice)

    quantity = _find_matching_column(
        cols,
        ["quantity", "qty", "jumlah", "count", "units"],
    ) or NONE_OPTION

    unit_price = _find_matching_column(
        cols,
        ["unitprice", "unit_price", "price", "harga", "harga_satuan", "amount"],
    ) or NONE_OPTION

    invoice_date = _find_matching_column(
        cols,
        ["invoicedate", "invoice_date", "order_date", "date", "tanggal", "timestamp"],
    ) or NONE_OPTION

    return {
        "invoice": invoice,
        "product": product,
        "quantity": quantity,
        "unit_price": unit_price,
        "invoice_date": invoice_date,
    }


def preprocess_transactions(
    raw_df: pd.DataFrame,
    mapping: ColumnMapping,
    remove_cancelled: bool = True,
    remove_non_positive: bool = True,
) -> tuple[pd.DataFrame, CleaningStats]:
    """Clean transaction rows and return standardized DataFrame + cleaning telemetry."""
    if raw_df is None or raw_df.empty:
        raise ValueError("Dataset kosong. Mohon unggah file dengan minimal satu baris transaksi.")

    if mapping.invoice == mapping.product:
        raise ValueError("Kolom InvoiceNo dan Kolom Produk tidak boleh sama.")

    for req_col in (mapping.invoice, mapping.product):
        if req_col not in raw_df.columns:
            raise ValueError(f"Kolom wajib '{req_col}' tidak ditemukan dalam dataset.")

    raw_rows = len(raw_df)
    work = pd.DataFrame(
        {
            "InvoiceNo": raw_df[mapping.invoice],
            "Product": raw_df[mapping.product],
        }
    )

    has_quantity = bool(mapping.quantity and mapping.quantity != NONE_OPTION and mapping.quantity in raw_df.columns)
    has_price = bool(mapping.unit_price and mapping.unit_price != NONE_OPTION and mapping.unit_price in raw_df.columns)
    has_date = bool(mapping.invoice_date and mapping.invoice_date != NONE_OPTION and mapping.invoice_date in raw_df.columns)

    if has_quantity:
        work["Quantity"] = pd.to_numeric(raw_df[mapping.quantity], errors="coerce")
    else:
        work["Quantity"] = 1

    if has_price:
        cleaned_price = (
            raw_df[mapping.unit_price]
            .fillna("")
            .map(str)
            .str.replace(r"[^\d.,-]", "", regex=True)
            .str.replace(",", "", regex=False)
        )
        work["UnitPrice"] = pd.to_numeric(cleaned_price, errors="coerce")

    if has_date:
        work["InvoiceDate"] = pd.to_datetime(raw_df[mapping.invoice_date], errors="coerce")

    # 1. Remove missing or whitespace-only InvoiceNo / Product (safe for both pandas 2.x and 3.x)
    invoice_not_na = work["InvoiceNo"].notna()
    product_not_na = work["Product"].notna()
    work["InvoiceNo"] = work["InvoiceNo"].where(invoice_not_na, "").map(str).str.strip()
    work["Product"] = work["Product"].where(product_not_na, "").map(str).str.strip()

    invalid_strings = {"", "nan", "none", "null", "na", "<na>"}
    valid_mask = (
        invoice_not_na
        & product_not_na
        & ~work["InvoiceNo"].str.lower().isin(invalid_strings)
        & ~work["Product"].str.lower().isin(invalid_strings)
    )
    if has_quantity:
        valid_mask &= work["Quantity"].notna()
    if has_price:
        valid_mask &= work["UnitPrice"].notna()

    dropped_missing = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()

    # 2. Filter cancelled invoices (commonly prefixed with 'C' in retail datasets)
    dropped_cancelled = 0
    if remove_cancelled and not work.empty:
        cancelled_mask = work["InvoiceNo"].str.upper().str.startswith("C", na=False)
        dropped_cancelled = int(cancelled_mask.sum())
        work = work.loc[~cancelled_mask].copy()

    # 3. Filter non-positive quantities / prices
    dropped_non_positive = 0
    if remove_non_positive and not work.empty:
        non_pos_mask = pd.Series(False, index=work.index)
        if has_quantity:
            non_pos_mask |= work["Quantity"] <= 0
        if has_price:
            non_pos_mask |= work["UnitPrice"] <= 0
        dropped_non_positive = int(non_pos_mask.sum())
        work = work.loc[~non_pos_mask].copy()

    if has_price:
        work["LineTotal"] = work["Quantity"] * work["UnitPrice"]

    stats = CleaningStats(
        raw_rows=raw_rows,
        clean_rows=len(work),
        dropped_missing=dropped_missing,
        dropped_cancelled=dropped_cancelled,
        dropped_non_positive=dropped_non_positive,
        unique_invoices=int(work["InvoiceNo"].nunique()) if not work.empty else 0,
        unique_products=int(work["Product"].nunique()) if not work.empty else 0,
        has_quantity=has_quantity,
        has_price=has_price,
        has_date=has_date,
    )
    return work, stats


def build_basket_matrix(
    clean_df: pd.DataFrame,
    max_products: int = 250,
) -> tuple[pd.DataFrame, int]:
    """Pivot cleaned transactions into a boolean one-hot encoded basket matrix.

    Returns (basket_df, total_unique_products_before_cap).
    """
    if clean_df.empty:
        return pd.DataFrame(), 0

    total_unique = int(clean_df["Product"].nunique())
    filtered_df = clean_df

    # Guard against extreme wide matrices in large arbitrary CSVs
    if total_unique > max_products:
        top_products = (
            clean_df.groupby("Product")["InvoiceNo"]
            .nunique()
            .nlargest(max_products)
            .index
        )
        filtered_df = clean_df[clean_df["Product"].isin(top_products)]

    basket = (
        filtered_df.assign(_present=True)
        .groupby(["InvoiceNo", "Product"], sort=False)["_present"]
        .any()
        .unstack(fill_value=False)
        .astype(bool)
    )
    return basket, total_unique


def generate_csv_template_bytes() -> bytes:
    """Create a minimal clean CSV template for users preparing their own transaction data."""
    template = pd.DataFrame(
        [
            {"InvoiceNo": "INV-1001", "Description": "Kopi Arabika 250g", "Quantity": 1, "UnitPrice": 115000, "InvoiceDate": "2026-11-01 09:30:00"},
            {"InvoiceNo": "INV-1001", "Description": "Paper Filter V60", "Quantity": 2, "UnitPrice": 42000, "InvoiceDate": "2026-11-01 09:30:00"},
            {"InvoiceNo": "INV-1002", "Description": "Kopi Arabika 250g", "Quantity": 1, "UnitPrice": 115000, "InvoiceDate": "2026-11-01 10:15:00"},
            {"InvoiceNo": "INV-1002", "Description": "Pour Over Dripper V60", "Quantity": 1, "UnitPrice": 145000, "InvoiceDate": "2026-11-01 10:15:00"},
            {"InvoiceNo": "INV-1003", "Description": "Keyboard Mechanical", "Quantity": 1, "UnitPrice": 549000, "InvoiceDate": "2026-11-02 14:20:00"},
            {"InvoiceNo": "INV-1003", "Description": "Desk Mat Kulit", "Quantity": 1, "UnitPrice": 135000, "InvoiceDate": "2026-11-02 14:20:00"},
        ]
    )
    csv_text = template.to_csv(index=False) or ""
    return csv_text.encode("utf-8-sig")
