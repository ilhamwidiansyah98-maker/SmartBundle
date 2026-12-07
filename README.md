# SmartBundle — E-commerce Analytics & Bundling FP-Growth

Aplikasi dashboard analitik interaktif berbasis **Python & Streamlit** untuk menganalisis data keranjang belanja (*Market Basket Analysis*) menggunakan algoritma **FP-Growth** (`mlxtend`) guna menghasilkan rekomendasi bundling produk, mempercepat perputaran stok, dan meningkatkan **Average Order Value (AOV)**.

## Fitur Utama
- **Sumber Data Fleksibel**: Dataset sampel e-commerce bawaan (~3.400+ transaksi), upload file CSV/Excel sendiri (tersedia tombol unduh template CSV), atau dataset lokal `dataset.xlsx`.
- **Pemetaan Kolom & Pembersihan Otomatis**: Pemetaan fleksibel `InvoiceNo`, `Product/Description`, `Quantity`, `UnitPrice`, dan `InvoiceDate`, serta penghapusan invoice batal/non-positif.
- **Evaluasi Data Mining 2 Lengkap**: *Support*, *Confidence*, *Lift*, *Leverage*, *Conviction*, *Zhang's Metric*, dan deduplikasi aturan simetris.
- **Visualisasi & Simulator Interaktif**: Kartu rekomendasi bundling, Simulator Buat Paket Bundling Sendiri, *Scatter Support vs Confidence*, *Top Lift Bar*, *Network Graph*, *Heatmap*, serta Eksplorasi Pola Keranjang (EDA).

## Menjalankan Secara Lokal
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Push seluruh isi folder ini ke repository GitHub (pastikan `.streamlit/config.toml`, `assets/`, dan `requirements.txt` ikut ter-push).
2. Buka [share.streamlit.io](https://share.streamlit.io) -> **Create app** -> pilih repository dan branch `main`.
3. Isi **Main file path** dengan `app.py`.
4. Pada **Advanced settings**, pilih **Python 3.12** (disarankan) lalu klik **Deploy**.
