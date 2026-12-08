# Dokumentasi Dashboard SmartBundle

**SmartBundle** adalah aplikasi web analitik interaktif berbasis **Python** dan **Streamlit** yang dirancang untuk membantu pelaku **Digital Entrepreneur** (toko online / UMKM e-commerce) menemukan kombinasi produk bundling terbaik dari data riwayat transaksi menggunakan algoritma **FP-Growth (*Frequent Pattern Growth*)**.

---

## 1. Tujuan & Manfaat Bisnis

Dalam bisnis e-commerce, dua tantangan utama adalah meningkatkan nilai belanja per transaksi dan menjaga perputaran stok barang pendamping. SmartBundle menjawab keduanya melalui *Market Basket Analysis*:

- **Menaikkan Average Order Value (AOV):** Menggabungkan produk-produk yang terbukti sering dibeli bersamaan menjadi paket promo (*Produk Unggulan / Flagship*).
- **Mempercepat Perputaran Stok:** Memanfaatkan produk terlaris sebagai pancingan (*traffic driver*) untuk mendorong penjualan produk pendamping yang lebih jarang dibeli (*Perputaran Stok / Companion*).
- **Simulasi Bisnis Langsung:** Menghitung perkiraan harga paket diskon dan proyeksi tambahan omzet bulanan sebelum promo dijalankan.

---

## 2. Alur Kerja Sistem (Pipeline Data Mining)

```mermaid
flowchart LR
    A["1. Input Data<br/>(Sampel / CSV / Excel)"] --> B["2. Pemetaan Kolom &<br/>Pembersihan Data"]
    B --> C["3. Matriks Basket<br/>One-Hot Boolean"]
    C --> D["4. Algoritma FP-Growth<br/>(Frequent Itemsets)"]
    D --> E["5. Aturan Asosiasi &<br/>Metrik Evaluasi DM2"]
    E --> F["6. Rekomendasi Paket,<br/>Visualisasi & Simulator"]
```

1. **Input Data:** Mendukung 3 sumber data di sidebar: **Dataset Sampel (Default)** (±3.462 baris transaksi e-commerce dengan 24 produk), **Upload File CSV / Excel**, dan **Dataset Lokal (`dataset.xlsx`)**. Tersedia tombol **Unduh Template CSV** untuk acuan format.
2. **Pemetaan Kolom & Pembersihan Data (`data_loader.py`):**
   - Kolom wajib: `InvoiceNo` (ID keranjang/transaksi) dan `Product / Description` (nama produk).
   - Kolom opsional: `Quantity`, `UnitPrice`, dan `InvoiceDate`.
   - Menghapus baris kosong/`NaN`, invoice yang dibatalkan (awalan `C`), serta transaksi dengan `Quantity` atau `UnitPrice <= 0`.
3. **Pembentukan Matriks Keranjang (`build_basket_matrix`):** Mengubah baris transaksi menjadi tabel matriks biner (`True`/`False`) dengan `InvoiceNo` sebagai baris dan produk sebagai kolom (dibatasi otomatis pada 250 produk teratas apabila katalog sangat besar demi menjaga kecepatan).
4. **Penambangan Pola dengan FP-Growth (`fpgrowth_engine.py`):** Menggunakan `mlxtend.frequent_patterns.fpgrowth` dan `association_rules` (dipercepat dengan `@st.cache_data`) sesuai batas *Minimum Support*, *Minimum Confidence*, *Minimum Lift*, dan *Maksimum Item per Paket*.

---

## 3. Penjelasan Kontrol Sidebar

| Bagian | Fungsi |
| :--- | :--- |
| **1. Sumber Data Transaksi** | Memilih antara dataset sampel bawaan, mengunggah file `.csv`/`.xlsx` sendiri, atau memakai `dataset.xlsx`, serta mengunduh template CSV. |
| **2. Pemetaan Kolom** | Menyesuaikan nama kolom dari file Anda ke kolom standar aplikasi (`InvoiceNo`, `Product`, `Quantity`, `UnitPrice`, `InvoiceDate`) beserta opsi pembersihan data. |
| **3. Parameter FP-Growth** | Menyediakan 3 tombol preset cepat (**Longgar**, **Seimbang**, **Ketat**) dan slider manual untuk `Minimum Support` (0.005–0.200), `Minimum Confidence` (0.10–0.90), `Minimum Lift` (1.00–5.00), dan `Maksimum Item per Paket` (2–4). |
| **4. Filter Bisnis & Kualitas** | Opsi **Tampilkan 1 arah terbaik per pasangan** (mencegah duplikasi aturan bolak-balik $A \to B$ dan $B \to A$), filter fokus produk tertentu, dan filter tujuan strategi (*Semua Rekomendasi*, *Produk Unggulan / Flagship*, *Perputaran Stok / Companion*). |

---

## 4. Penjelasan Metrik Evaluasi (Data Mining 2)

| Metrik | Arti Sederhana | Acuan Interpretasi |
| :--- | :--- | :--- |
| **Support (%)** | Persentase seluruh transaksi yang membeli produk A dan B secara bersamaan. | Menunjukkan seberapa sering kombinasi terjadi di toko. |
| **Confidence (%)** | Peluang pelanggan membeli produk B jika ia sudah memasukkan produk A ke keranjang. | Semakin tinggi ($\ge 30\%$), semakin meyakinkan peluang *cross-sell*. |
| **Lift** | Perbandingan peluang pembelian B saat ada A dibanding pembelian acak secara independen. | `Lift > 1.0` = asosiasi positif; `Lift >= 2.0` = ikatan produk kuat. |
| **Leverage** | Selisih antara frekuensi kemunculan bersama aktual dan ekspektasi jika keduanya independen. | Nilai positif lebih besar menandakan dampak volume yang lebih tinggi. |
| **Conviction** | Mengukur seberapa kuat ketergantungan arah aturan ($A \to B$). | `Conviction > 1.5` menandakan aturan terarah yang solid; $\infty$ berarti Confidence 100%. |
| **Zhang's Metric** | Skor seimbang ($-1$ hingga $+1$) yang mengoreksi bias produk populer pada Confidence & Lift. | Nilai mendekati $+1$ membuktikan asosiasi positif yang benar-benar kuat. |

Berdasarkan kombinasi **Lift** dan **Zhang's Metric**, setiap aturan diberi label kekuatan (**Sangat Kuat**, **Kuat**, atau **Moderat**) serta diklasifikasikan ke strategi **Produk Unggulan / Flagship** (kedua produk sama-sama populer) atau **Perputaran Stok / Companion** (produk populer menarik produk pendamping yang lebih jarang dibeli).

---

## 5. Struktur Tampilan Utama (4 Tab + Floating Nav Bubble Chatbot)

1. **Header, KPI Summary & Insight Otomatis**
   - Menampilkan ringkasan **Total Transaksi (`InvoiceNo`)**, **Produk Unik Dianalisis**, **Aturan Asosiasi**, **Rata-rata Lift**, **Rata-rata AOV Keranjang**, serta **Insight Otomatis** yang merangkum rasio keranjang multi-item dan pasangan produk terkuat.
2. **Tab 1 — Rekomendasi & Simulator Bundle**
   - **Kartu Rekomendasi Prioritas:** 6 paket teratas lengkap dengan label strategi, alur *Jika beli → Tawarkan*, *progress bar Confidence*, chip metrik, saran harga paket (diskon ~8%), dan tips eksekusi.
   - **Simulator Buat Paket Bundling Sendiri:** Memilih produk utama (*anchor*), memilih produk pendamping, mengatur slider diskon (`0%–30%`), dan memasukkan estimasi pembeli per bulan untuk melihat proyeksi tambahan omzet.
3. **Tab 2 — Peta Asosiasi & Jaringan Produk**
   - *Scatter Plot* **Support vs. Confidence** (warna & ukuran menunjukkan Lift).
   - *Horizontal Bar Chart* **Top 10 Pasangan Produk berdasarkan Lift**.
   - **Jaringan Keterkaitan Produk (*Network Graph*)** dan **Heatmap Nilai Lift** untuk melihat klaster produk yang saling terhubung.
4. **Tab 3 — Eksplorasi Pola Keranjang (EDA)**
   - Menampilkan rata-rata item per keranjang, persentase transaksi multi-item ($\ge 2$ produk), grafik distribusi ukuran keranjang (*Basket Size*), **Top 12 Produk Terlaris**, **Tren Transaksi Harian** (jika kolom tanggal tersedia), serta log pembersihan data.
5. **Tab 4 — Tabel Aturan & Panduan DM2**
   - Tabel interaktif yang dapat diurutkan berdasarkan seluruh metrik Data Mining 2, disertai tombol **Unduh Aturan (.csv)** dan kartu panduan metrik.
6. **Nav Bubble Chatbot — 💬 Tanya AI SmartBundle (Floating di Pojok Kanan Bawah)**
   - Tombol melayang yang selalu tersedia di seluruh tab untuk bertanya seputar rekomendasi bundling, produk tertentu, dan metrik Data Mining 2 tanpa memindahkan tab aktif. Berjalan langsung dengan **Analis Lokal** (tanpa API key) dan mendukung **Google Gemini API (`gemini-2.5-flash`)** secara opsional melalui sidebar atau *Streamlit Secrets*.

---

## 6. Struktur File Proyek

| File / Folder | Peran |
| :--- | :--- |
| `app.py` | Antarmuka utama Streamlit, styling tema, tab, grafik Plotly, simulator bundling, dan tab chatbot. |
| `chatbot_assistant.py` | Mesin chatbot analitik (Analis Lokal berbasis data aktif + integrasi opsional Google Gemini API). |
| `data_loader.py` | Pembaca file CSV/Excel, deteksi kolom otomatis, pembersihan data, pembentuk matriks basket, dan generator template CSV. |
| `fpgrowth_engine.py` | Implementasi FP-Growth, perhitungan metrik Data Mining 2, klasifikasi strategi, profil EDA, dan matriks afinitas. |
| `sample_data.py` | Generator dataset e-commerce bawaan (~3.462 baris transaksi lintas 5 kategori produk). |
| `dataset.xlsx` | Dataset transaksi lokal opsional. |
| `assets/` | Logo (`smartbundle_logo.png`) dan ikon tab (`smartbundle_icon.png`). |
| `.streamlit/config.toml` | Konfigurasi tema terang ungu lembut (*Soft Lavender & Deep Plum*). |
| `requirements.txt` | Daftar pustaka Python untuk dijalankan secara lokal maupun di Streamlit Community Cloud. |
