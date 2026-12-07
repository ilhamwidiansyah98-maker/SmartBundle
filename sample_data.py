"""Built-in realistic e-commerce transaction dataset generator for SmartBundle."""

from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd


PRODUCT_CATALOG: dict[str, dict[str, int | str]] = {
    # Workspace & Productivity
    "Keyboard Mechanical Wireless": {"price": 549000, "category": "Workspace"},
    "Mouse Ergonomis Silent": {"price": 229000, "category": "Workspace"},
    "Desk Mat Kulit Sintetis": {"price": 135000, "category": "Workspace"},
    "Stand Laptop Aluminium": {"price": 185000, "category": "Workspace"},
    "USB-C Hub 7-in-1": {"price": 275000, "category": "Workspace"},
    "Cleaning Kit Layar & Keyboard": {"price": 49000, "category": "Workspace"},
    # Coffee & Home Barista
    "Kopi Arabika Single Origin 250g": {"price": 115000, "category": "Beverage"},
    "Pour Over Dripper V60": {"price": 145000, "category": "Beverage"},
    "Paper Filter V60 (100 pcs)": {"price": 42000, "category": "Beverage"},
    "Timbangan Kopi Digital": {"price": 195000, "category": "Beverage"},
    "Milk Frother Elektrik": {"price": 89000, "category": "Beverage"},
    # Mobile & Creator Gear
    "Charger GaN 65W Fast Charging": {"price": 299000, "category": "Gadget"},
    "Kabel Type-C Braided 2m": {"price": 69000, "category": "Gadget"},
    "Powerbank Slim 10000mAh": {"price": 249000, "category": "Gadget"},
    "Phone Stand MagSafe": {"price": 119000, "category": "Gadget"},
    "Ring Light Mini Clip": {"price": 79000, "category": "Gadget"},
    # Skincare Essentials
    "Facial Wash Gentle 100ml": {"price": 75000, "category": "Skincare"},
    "Niacinamide Serum 30ml": {"price": 129000, "category": "Skincare"},
    "Sunscreen SPF 50 PA++++": {"price": 98000, "category": "Skincare"},
    "Moisturizer Barrier Gel": {"price": 112000, "category": "Skincare"},
    "Kapas Wajah Organik": {"price": 32000, "category": "Skincare"},
    # Wellness & Tumbler
    "Botol Tumbler Insulated 600ml": {"price": 165000, "category": "Lifestyle"},
    "Bubuk Matcha Ceremonial 100g": {"price": 139000, "category": "Lifestyle"},
    "Sikat Pembersih Tumbler": {"price": 28000, "category": "Lifestyle"},
}


def generate_sample_ecommerce_data(n_invoices: int = 1150, seed: int = 42) -> pd.DataFrame:
    """Generate realistic online retail transactions (~3,400+ rows) with co-purchase patterns.

    Includes a small fraction of cancelled invoices ('C...') and noisy rows so the
    preprocessing pipeline demonstrates real-world cleaning behavior.
    """
    rng = np.random.default_rng(seed)
    start_date = datetime(2026, 8, 1, 8, 0)
    all_products = list(PRODUCT_CATALOG.keys())

    rows: list[dict[str, object]] = []

    archetypes = [
        ("workspace", 0.23),
        ("coffee", 0.21),
        ("gadget", 0.22),
        ("skincare", 0.20),
        ("matcha_lifestyle", 0.14),
    ]
    archetype_names = [a[0] for a in archetypes]
    archetype_probs = [a[1] for a in archetypes]

    for idx in range(1, n_invoices + 1):
        invoice_num = 500000 + idx
        is_cancelled = rng.random() < 0.015
        invoice_no = f"C{invoice_num}" if is_cancelled else f"INV-{invoice_num}"

        tx_time = start_date + timedelta(
            days=int(rng.integers(0, 90)),
            hours=int(rng.integers(0, 14)),
            minutes=int(rng.integers(0, 60)),
        )
        invoice_date = tx_time.strftime("%Y-%m-%d %H:%M:%S")

        archetype = rng.choice(archetype_names, p=archetype_probs)
        basket: set[str] = set()

        if archetype == "workspace":
            # Core workspace items with strong co-purchase affinity
            if rng.random() < 0.68:
                basket.add("Keyboard Mechanical Wireless")
                if rng.random() < 0.65:
                    basket.add("Desk Mat Kulit Sintetis")
                if rng.random() < 0.52:
                    basket.add("Mouse Ergonomis Silent")
                if rng.random() < 0.35:
                    basket.add("Cleaning Kit Layar & Keyboard")
            else:
                basket.add("Stand Laptop Aluminium")
                if rng.random() < 0.68:
                    basket.add("USB-C Hub 7-in-1")
                if rng.random() < 0.50:
                    basket.add("Mouse Ergonomis Silent")
                if rng.random() < 0.38:
                    basket.add("Keyboard Mechanical Wireless")

            if rng.random() < 0.22:
                basket.add("Botol Tumbler Insulated 600ml")

        elif archetype == "coffee":
            basket.add("Kopi Arabika Single Origin 250g")
            if rng.random() < 0.66:
                basket.add("Pour Over Dripper V60")
                if rng.random() < 0.78:
                    basket.add("Paper Filter V60 (100 pcs)")
                if rng.random() < 0.42:
                    basket.add("Timbangan Kopi Digital")
            if rng.random() < 0.36:
                basket.add("Milk Frother Elektrik")
            if rng.random() < 0.20:
                basket.add("Botol Tumbler Insulated 600ml")

        elif archetype == "gadget":
            if rng.random() < 0.72:
                basket.add("Charger GaN 65W Fast Charging")
                if rng.random() < 0.74:
                    basket.add("Kabel Type-C Braided 2m")
                if rng.random() < 0.44:
                    basket.add("Powerbank Slim 10000mAh")
            else:
                basket.add("Phone Stand MagSafe")
                if rng.random() < 0.64:
                    basket.add("Ring Light Mini Clip")
                if rng.random() < 0.52:
                    basket.add("Kabel Type-C Braided 2m")
            if rng.random() < 0.18:
                basket.add("Cleaning Kit Layar & Keyboard")

        elif archetype == "skincare":
            basket.add("Facial Wash Gentle 100ml")
            if rng.random() < 0.68:
                basket.add("Niacinamide Serum 30ml")
            if rng.random() < 0.72:
                basket.add("Sunscreen SPF 50 PA++++")
            if rng.random() < 0.54:
                basket.add("Moisturizer Barrier Gel")
            if rng.random() < 0.46:
                basket.add("Kapas Wajah Organik")

        else:  # matcha_lifestyle
            basket.add("Bubuk Matcha Ceremonial 100g")
            if rng.random() < 0.68:
                basket.add("Milk Frother Elektrik")
            if rng.random() < 0.56:
                basket.add("Botol Tumbler Insulated 600ml")
                if rng.random() < 0.60:
                    basket.add("Sikat Pembersih Tumbler")
            if rng.random() < 0.25:
                basket.add("Kopi Arabika Single Origin 250g")

        # Small random cross-sell noise (10% chance of 1 extra item)
        if rng.random() < 0.10:
            basket.add(str(rng.choice(all_products)))

        # Ensure at least 2 items in most baskets for meaningful association discovery
        if len(basket) == 1 and rng.random() < 0.60:
            basket.add(str(rng.choice(all_products)))

        for product in sorted(basket):
            base_price = int(PRODUCT_CATALOG[product]["price"])
            # Slight realistic promo variation (+/- 5%)
            unit_price = int(round(base_price * rng.choice([0.95, 1.0, 1.0, 1.0, 1.05]), -2))
            qty = int(rng.choice([1, 1, 1, 2, 2, 3], p=[0.48, 0.20, 0.10, 0.12, 0.06, 0.04]))

            if is_cancelled:
                qty = -qty

            rows.append(
                {
                    "InvoiceNo": invoice_no,
                    "Description": product,
                    "Quantity": qty,
                    "UnitPrice": unit_price,
                    "InvoiceDate": invoice_date,
                    "Category": PRODUCT_CATALOG[product]["category"],
                }
            )

    # Inject a handful of dirty rows (missing Description / zero Quantity) to test cleaning
    dirty_samples = [
        {"InvoiceNo": "INV-599901", "Description": None, "Quantity": 1, "UnitPrice": 50000, "InvoiceDate": "2026-09-15 10:15:00", "Category": "Workspace"},
        {"InvoiceNo": "INV-599902", "Description": "   ", "Quantity": 2, "UnitPrice": 75000, "InvoiceDate": "2026-09-16 11:20:00", "Category": "Skincare"},
        {"InvoiceNo": "INV-599903", "Description": "Mouse Ergonomis Silent", "Quantity": 0, "UnitPrice": 229000, "InvoiceDate": "2026-09-17 14:05:00", "Category": "Workspace"},
        {"InvoiceNo": None, "Description": "Paper Filter V60 (100 pcs)", "Quantity": 1, "UnitPrice": 42000, "InvoiceDate": "2026-09-18 09:40:00", "Category": "Beverage"},
    ]
    rows.extend(dirty_samples)

    return pd.DataFrame(rows)
