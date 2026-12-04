# Analisis Sentimen & Aspek (ABSA) — Ulasan Google Maps Blok M Square

Proyek NLP Bahasa Indonesia untuk menganalisis sentimen pengunjung **Blok M Square** (Jakarta Selatan) sekaligus memetakan sentimen ke masing-masing aspek layanan (**Aspect-Based Sentiment Analysis / ABSA**) menggunakan kombinasi pembersihan teks Indonesia, klasifikasi sentimen berbasis TF-IDF + sinyal leksikon, *topic modelling* (NMF & K-Means), serta ekstraksi aspek multi-label.

---

## Struktur Proyek

```text
analisis-sentimen/
├── preprocessing.py            # Tahap 1: pembersihan teks, negasi per klausa, stemming & anonimisasi
├── prepare_labeling.py         # Tahap 2: sampling 320 ulasan unik (220 acak + 100 terarah)
├── sentiment_analysis.py       # Tahap 3: pelatihan, 5-fold CV, evaluasi, & prediksi sentimen penuh
├── topic_modelling.py          # Tahap 4: clustering K-Means, NMF topic modelling, aspek multi-label & ABSA
├── visualize.py                # Tahap 5: grafik ringkasan sentimen, performa model, ABSA & kata khas
├── requirements.txt            # Dependensi inti proyek (UTF-8)
├── data/
│   ├── raw/
│   │   └── dataset-blokmsquare_raw.csv        # 1.167 ulasan mentah Google Maps
│   ├── processed/
│   │   ├── dataset-blokmsquare_clean.csv      # 1.049 ulasan Bahasa Indonesia bersih (user_id anonim)
│   │   └── dataset-blokmsquare_dropped.csv    # 118 ulasan dibuang (Inggris/kosong) beserta alasan
│   └── labeled/
│       ├── sample_for_labeling.csv            # Template kosong 320 sampel unik untuk anotasi manual
│       └── dataset_labeled.csv                # 320 ulasan unik berlabel (positif/netral/negatif)
└── hasil/
    ├── evaluasi_model_sentimen.csv            # Perbandingan 6 model (5-Fold CV & Hold-out 20%)
    ├── classification_report_terbaik.csv      # Precision, Recall, F1 per kelas model terbaik
    ├── error_analysis.csv                     # Daftar ulasan salah prediksi (5-Fold OOF)
    ├── dataset_blokmsquare_sentiment.csv      # 1.049 ulasan dengan label sentimen & label_source
    ├── distribusi_sentimen.csv                # Ringkasan jumlah & persentase sentimen
    ├── evaluasi_k.csv                         # Inertia & Cosine Silhouette (K=2..10, ulasan >=3 token)
    ├── tfidf_features.csv                     # Fitur TF-IDF untuk pemodelan topik
    ├── jumlah_ulasan_per_cluster.csv          # Distribusi klaster K-Means + kategori ulasan singkat
    ├── ringkasan_cluster.csv                  # Kata kunci, contoh ulasan unik, & label_aspek K-Means
    ├── ringkasan_topik_nmf.csv                # Ringkasan 5 topik NMF + label_aspek
    ├── dataset_blokmsquare_clustered.csv      # Dataset lengkap + kolom klaster, NMF & aspek
    ├── dataset_blokmsquare_absa.csv           # Dataset lengkap ABSA (sentimen + indikator aspek multi-label)
    ├── ringkasan_sentimen_per_aspek.csv       # Tabel sentimen per aspek & Net Sentiment Score
    ├── confusion_matrix.png                   # Confusion matrix (Hold-out Test & 5-Fold OOF)
    ├── perbandingan_model.png                 # Grafik perbandingan Macro-F1 antar model
    ├── distribusi_sentimen.png                # Grafik distribusi sentimen keseluruhan
    ├── sentimen_per_aspek.png                 # Stacked bar ABSA per aspek
    ├── top_kata_sentimen.png                  # Top 15 kata paling khas Positif vs Negatif
    ├── elbow_method.png                       # Grafik Elbow Method (K=2..10)
    └── silhouette_score.png                   # Grafik Cosine Silhouette Score (K=2..10)
```

---

## Instalasi

Pastikan Python 3.10+ terpasang, lalu jalankan:

```bash
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

---

## Cara Menjalankan Pipeline

Jalankan skrip secara berurutan dari root folder proyek:

```bash
# 1. Preprocessing data mentah -> data/processed/
python preprocessing.py

# 2. (Opsional) Buat ulang template sampel 320 ulasan unik -> data/labeled/sample_for_labeling.csv
python prepare_labeling.py

# 3. Latih, evaluasi, dan prediksi sentimen seluruh ulasan -> hasil/
python sentiment_analysis.py

# 4. Jalankan K-Means, NMF, ekstraksi aspek multi-label & ABSA -> hasil/
python topic_modelling.py

# 5. Hasilkan grafik ringkasan -> hasil/*.png
python visualize.py
```

> **Catatan Revisi Label Manual:** `data/labeled/dataset_labeled.csv` berisi 320 ulasan unik yang telah dianotasi awal mengikuti panduan di bawah. Kamu dapat membuka dan meninjau atau mengubah label di Excel/Google Sheets kapan saja, lalu cukup jalankan ulang langkah 3–5 untuk memperbarui seluruh model, tabel ABSA, dan grafik.

---

## Aturan Pelabelan Sentimen

Setiap ulasan dibaca dari kolom `review_text` asli dan diberi satu label:

- **`positif`**: Pujian, kepuasan, kenyamanan, rekomendasi (*"tempat kuliner viral, banyak makanan enak, akses mudah"*), atau ulasan campuran yang nada positifnya jelas dominan.
- **`negatif`**: Keluhan, kekecewaan, atau kritik dominan (*"Toilet kotor, becek, lantai dekil..."*, pungli parkir liar, helm hilang, AC mati, petugas tidak sopan).
- **`netral`**: Fakta/deskripsi tanpa opini (*"Dulunya mal ini pernah bernama Aldiron Plaza..."*, *"Ramai"*, *"Kajian di lantai paling atas"*), pertanyaan, saran netral, atau ulasan campuran yang pro-kontranya berimbang 50/50.

---

## Ringkasan Hasil Evaluasi

### 1. Perbandingan Model Sentimen (320 Ulasan Unik Berlabel)

Seluruh ekstraksi fitur dijalankan di dalam `scikit-learn` `Pipeline` untuk mencegah *data leakage*.

| Model | 5-Fold CV Macro-F1 | Hold-out Test Macro-F1 (20%) | Hold-out Test Accuracy |
|---|---:|---:|---:|
| **LinearSVC (Hybrid TF-IDF + Leksikon)** | **0.8185 ± 0.0470** | **0.7474** | **76.56%** |
| LogisticRegression (Hybrid TF-IDF + Leksikon) | 0.8015 ± 0.0687 | 0.7319 | 75.00% |
| LogisticRegression (Word+Char TF-IDF) | 0.6917 ± 0.0215 | 0.7174 | 73.44% |
| LogisticRegression (Word TF-IDF) | 0.6559 ± 0.0393 | 0.6066 | 62.50% |
| LinearSVC (Word TF-IDF) | 0.6525 ± 0.0413 | 0.6409 | 67.19% |
| MultinomialNB (Word TF-IDF) | 0.6372 ± 0.0336 | 0.6786 | 76.56% |

Performa per kelas model terbaik (**LinearSVC Hybrid**) pada 5-Fold Out-of-Fold (`n=320`, akurasi **83.13%**):
- **Positif:** Precision 90.2% | Recall 85.4% | **F1 0.8776**
- **Negatif:** Precision 79.6% | Recall 86.7% | **F1 0.8298**
- **Netral:** Precision 74.7% | Recall 74.7% | **F1 0.7468**

### 2. Distribusi Sentimen Keseluruhan (1.049 Ulasan Bahasa Indonesia)

- **Positif:** 552 ulasan (**52.6%**) — 151 terverifikasi + 401 prediksi model
- **Netral:** 322 ulasan (**30.7%**) — 79 terverifikasi + 243 prediksi model
- **Negatif:** 175 ulasan (**16.7%**) — 90 terverifikasi + 85 prediksi model

### 3. Temuan Utama ABSA (Sentimen per Aspek, Multi-Label)

| Aspek | Jumlah Ulasan | Positif | Netral | Negatif | % Positif | % Negatif | Net Sentiment |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Kuliner & Makanan** | 358 | 231 | 98 | 29 | 64.5% | 8.1% | **+56.4%** |
| **Belanja & Harga** | 268 | 171 | 63 | 34 | 63.8% | 12.7% | **+51.1%** |
| **Suasana & Keramaian** | 431 | 248 | 132 | 51 | 57.5% | 11.8% | **+45.7%** |
| **Fasilitas & Kebersihan** | 185 | 83 | 36 | 66 | 44.9% | 35.7% | **+9.2%** |
| **Parkir & Akses** | 179 | 60 | 31 | 88 | 33.5% | **49.2%** | **-15.6%** |
| **Pelayanan & Keamanan** | 101 | 34 | 8 | 59 | 33.7% | **58.4%** | **-24.8%** |
| **Umum / Lainnya** | 232 | 128 | 94 | 10 | 55.2% | 4.3% | **+50.9%** |

**Insight Utama:**
1. **Daya tarik terkuat Blok M Square** adalah **Kuliner & Makanan** (Net +56.4%), **Belanja & Harga** (Net +51.1% — buku bekas, thrift, batik, harga terjangkau), dan **Suasana & Keramaian** (Net +45.7%).
2. **Titik keluhan paling kritis** berada pada **Pelayanan & Keamanan** (58.4% negatif; Net -24.8%) dan **Parkir & Akses** (49.2% negatif; Net -15.6%), didominasi laporan pungli/tukang parkir liar (bayar dobel), kehilangan helm, antrean keluar parkir, dan sikap petugas.
3. **Fasilitas & Kebersihan** terbelah tajam (+9.2%): **Masjid Nurul Iman** di lantai atas banyak dipuji (luas, nyaman, kajian rutin), sementara **toilet** (kotor, bau, minim tisu) dan **AC** (panas/mati) menjadi sumber keluhan utama.

---

## Catatan Privasi & Batasan

- Kolom `user_name` pada seluruh output terproses (`data/processed/`, `hasil/`) otomatis dianonimkan menjadi hash `user_id` oleh `preprocessing.py`. Pertimbangkan menghapus atau menganonimkan `data/raw/dataset-blokmsquare_raw.csv` sebelum memublikasikan repositori secara terbuka.
- Kolom `review_time` pada data mentah bersifat relatif (*"3 bulan lalu"*) tanpa tanggal scraping, sehingga analisis tren waktu tidak dilakukan.
