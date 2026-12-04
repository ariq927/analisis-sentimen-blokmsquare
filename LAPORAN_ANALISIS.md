# Laporan Analisis Proyek `analisis-sentimen`

**Tanggal analisis:** 24 November 2026
**Objek:** Ulasan Google Maps untuk **Blok M Square** (Jakarta Selatan)
**Status repo:** branch `main`, bersih, 6 commit (23–28 Oktober 2026)

---

## 1. Ringkasan Eksekutif

Proyek ini berisi pipeline NLP Bahasa Indonesia yang terdiri dari dua tahap:

1. **Preprocessing** (`preprocessing.py`): membersihkan 1.167 ulasan mentah sehingga tersisa **1.076 ulasan Bahasa Indonesia**.
2. **Clustering topik** (`topic_modelling.py`): TF-IDF + K-Means (K=3) untuk mengelompokkan ulasan berdasarkan aspek.

Temuan utama:

| # | Temuan | Dampak |
|---|--------|--------|
| 1 | **Belum ada analisis sentimen sama sekali.** Namanya "analisis-sentimen", tetapi yang ada baru preprocessing dan clustering. Dataset juga **tidak punya kolom rating bintang** yang bisa dijadikan label. | Tinggi |
| 2 | **Kualitas clustering sangat rendah.** Silhouette score untuk K=3 = **0,036** (nyaris 0 berarti hampir tidak ada struktur klaster). K=3 justru nilai *terendah kedua* dari semua K yang diuji. | Tinggi |
| 3 | **Klaster tidak mencerminkan aspek.** Klaster 0 menampung 73% data (kelompok "lain-lain"), klaster 1 = ulasan yang mengandung kata "banyak", klaster 2 = ulasan pendek "bagus". Topik penting seperti **parkir** (173 kemunculan) tidak menjadi klaster sendiri. | Tinggi |
| 4 | Preprocessing sudah cukup matang (slang, negasi, deteksi bahasa), tetapi masih ada **kesalahan stemming** dan **penggabungan negasi yang membalik makna**. | Sedang |
| 5 | `README.md` kosong, `requirements.txt` ber-encoding UTF-16, dan `label_aspek` di hasil belum diisi. | Rendah |

---

## 2. Struktur Folder

```
analisis-sentimen/
├── .gitignore                  # venv, __pycache__, .ipynb_checkpoints, .vscode, .DS_Store
├── README.md                   # KOSONG (0 byte)
├── requirements.txt            # 51 paket terkunci versinya (encoding UTF-16 LE)
├── preprocessing.py            # Tahap 1: pembersihan teks (≈260 baris)
├── topic_modelling.py          # Tahap 2: TF-IDF + K-Means (≈330 baris)
├── data/
│   ├── raw/dataset-blokmsquare_raw.csv             # 1.167 ulasan mentah
│   └── processed/
│       ├── dataset-blokmsquare_clean.csv           # 1.076 ulasan bersih
│       └── dataset-blokmsquare_dropped.csv         # 91 ulasan dibuang (+ alasan)
└── hasil/
    ├── evaluasi_k.csv                  # Inertia & Silhouette untuk K=2..10
    ├── elbow_method.png                # Grafik elbow
    ├── silhouette_score.png            # Grafik silhouette
    ├── tfidf_features.csv              # 1.000 fitur TF-IDF
    ├── jumlah_ulasan_per_cluster.csv   # Distribusi klaster
    ├── ringkasan_cluster.csv           # Kata kunci + contoh per klaster
    └── dataset_blokmsquare_clustered.csv  # Dataset + label klaster
```

### Riwayat Git

| Commit | Penulis | Tanggal | Pesan |
|--------|---------|---------|-------|
| `ba7d8ad` | ariqadlan | 2026-10-23 | setup project & dataset review blok msquare |
| `a564983` | ariqadlan | 2026-10-23 | feat: preprocessing |
| `c048977` | Ariq Adlan Hadiyan | 2026-10-23 | Merge PR #1 |
| `5d82dc7` | ariqadlan | 2026-10-24 | preprocessing pt2 |
| `e532ab2` | Ariq Adlan Hadiyan | 2026-10-24 | Merge PR #2 |
| `da33c81` | Alfonso | 2026-10-28 | tambahan clustering |

Proyek dikerjakan tim (minimal 2 kontributor) dengan alur PR untuk preprocessing, sedangkan clustering di-commit langsung ke `main`.

---

## 3. Dataset

### 3.1 Data Mentah (`data/raw/dataset-blokmsquare_raw.csv`)

| Atribut | Nilai |
|---------|-------|
| Jumlah baris | 1.167 |
| Kolom | `user_name`, `review_time`, `review_text` |
| Nilai kosong | 0 |
| Teks duplikat | 42 (mis. "Bagus" ×9, "Good" ×8, "mantap" ×5) |
| Panjang ulasan | rata-rata 12,7 kata, median 8, maks 58 |
| Mengandung emoji/non-ASCII | 227 ulasan |

**Waktu ulasan** bersifat **relatif** ("9 bulan lalu", "Diedit 3 bulan lalu"); sebanyak 1.004 ulasan berlabel "x bulan lalu". Tanggal scraping tidak dicatat, jadi waktu ini **tidak bisa dikonversi ke tanggal absolut** dan analisis tren waktu tidak memungkinkan. Sekitar 98 ulasan memakai awalan "Diedit".

**Tidak ada kolom rating (bintang 1–5).** Ini kekurangan paling besar untuk proyek analisis sentimen, karena rating biasanya dipakai sebagai label sentimen (weak label).

> ⚠️ **Privasi:** kolom `user_name` berisi nama asli pengulas dan ikut di-commit ke repo (yang tampaknya ada di GitHub). Pertimbangkan untuk menganonimkan kolom ini.

### 3.2 Data Bersih vs. Dibuang

| Kategori | Jumlah | % |
|----------|-------:|--:|
| Ulasan Bahasa Indonesia (dipakai) | 1.076 | 92,2% |
| Dibuang: bahasa Inggris | 83 | 7,1% |
| Dibuang: kosong | 4 | 0,3% |
| Dibuang: kosong setelah dibersihkan | 4 | 0,3% |

Statistik teks bersih (`clean_text`):

- Panjang: rata-rata **7,9 token**, median **5**; 25% ulasan hanya ≤3 token.
- Kosakata unik: **2.270** kata.
- 108 `clean_text` duplikat (didominasi ulasan satu kata).
- 125 token negasi gabungan unik (mis. `tidak_aman`, `tidak_sopan`, `tidak_nyaman`).

**40 kata teratas:** banyak (285), tempat (227), makan (176), **parkir (173)**, ramai (172), kuliner (119), bagus (99), enak (88), mall (77), belanja (62), pilih, seru, harga, jajan, baik, cari, nyaman, semua, mantap, viral, jalan, selalu, murah, **masjid** (38), nongkrong, anak, pusat, lengkap, bersih, jakarta, **toilet** (32), oke, cocok, buku, lebih, jual, sekarang, cukup, suka, lantai.

Dari frekuensi kata saja, aspek yang menonjol adalah **kuliner/makanan**, **keramaian**, **parkir**, **belanja**, **harga**, **fasilitas (masjid, toilet)**, dan **suasana (nongkrong, nyaman, seru)**.

---

## 4. Analisis Kode

### 4.1 `preprocessing.py`

**Alur:** lowercase & hapus aksen/URL/angka/simbol → filter huruf non-Latin → deteksi bahasa (heuristik kata Inggris ≥50%) → rapikan huruf berulang → normalisasi slang (~150 entri + kamus EN→ID) → hapus stopword (Sastrawi + custom + intensifier + domain), negasi dipertahankan → stemming Sastrawi (memakai `lru_cache`) → hapus token berulang berurutan → gabung negasi (`tidak bersih` → `tidak_bersih`).

**Kelebihan:**
- Terstruktur rapi, mudah dibaca, dan memiliki docstring alur.
- Penanganan negasi baik untuk sentimen (negasi tidak dibuang).
- Ulasan yang dibuang disimpan beserta alasannya, sehingga bisa diaudit.
- Stemming di-cache sehingga lebih cepat.
- Tersedia flag `USE_STEMMING` dan `MERGE_NEGATION` untuk eksperimen.

**Masalah yang ditemukan (dengan contoh nyata dari data):**

| Masalah | Contoh | Catatan |
|---------|--------|---------|
| Stemming merusak makna | `memuaskan` → **`muas`**, `berbagai` → **`bagai`**, `worth` → `sepadan` → **`padan`** | Keterbatasan Sastrawi. Perlu daftar pengecualian stem atau koreksi pasca-stem. |
| Negasi digabung dengan kata bantu | "gabakal nyesel" → **`tidak_bakal nyesel`**; "gapapa" → `tidak_apa` | `tidak_bakal` berdiri sendiri, sementara `nyesel` tetap terpisah, sehingga makna positif ("tidak menyesal") hilang. Lewati kata bantu (`bakal`, `akan`, `apa`, `usah`, `terlalu`) sebelum menggabung. |
| Slang lolos | `deket`, `kluarga`, `aseli`, `nyesel`, `keramean`, `unt`, `adh`, `dar`, `sbentar` | Tambahkan ke kamus `SLANG`. |
| Tawa tidak tertangkap | `wkkwkw` | Regex `LAUGH` hanya menangkap pola rapi `wkwk`. |
| Huruf ganda di tengah kata | `sumpeek` | `normalize_token` hanya menangani pengulangan ≥3 atau huruf ganda di akhir kata. |
| `mall` vs `mal` | 77 vs 7 | Keduanya muncul. Seragamkan di `SLANG`. |
| `makanan` → `makan` | — | Kamus memetakan `mknan`→`makanan`, tetapi stemmer memangkasnya menjadi `makan`, sehingga "makanan" (benda) dan "makan" (kerja) tergabung. Bisa diterima, tetapi perlu disadari. |
| Ulasan Inggris dibuang | 83 ulasan (7%) | Banyak di antaranya informatif ("cheap, good tasting, clean food"). Opsi: terjemahkan, bukan dibuang. |

### 4.2 `topic_modelling.py`

**Alur:** load `clean_text` → filter stopword domain → TF-IDF (`max_features=1000`, `min_df=2`, `max_df=0.85`, unigram+bigram) → evaluasi K=2..10 (inertia & silhouette) → K-Means final dengan `K_OPTIMAL=3` → kata kunci centroid & contoh ulasan terdekat → simpan hasil.

**Kelebihan:** banyak validasi input (file ada, kolom ada, teks kosong), `random_state` tetap sehingga hasil reproducible, dan output lengkap (CSV + grafik).

**Masalah:**

1. **`K_OPTIMAL=3` di-hardcode** dengan komentar "Nilai awal. Sesuaikan setelah melihat hasil evaluasi", tetapi belum disesuaikan. Hasil evaluasi sendiri tidak mendukung K=3 (lihat §5).
2. **Nama file menyesatkan:** isinya clustering K-Means, bukan *topic modelling* (LDA/NMF/BERTopic).
3. **Stopword domain redundan:** `the`, `and`, `for`, `you`, `here`, `with`, `place` sudah tidak ada karena ulasan Inggris dibuang di tahap 1, sedangkan `sini` dan `buat` sudah dihapus oleh preprocessing. Satu-satunya yang efektif hanya `mall`.
4. **K-Means Euclidean pada TF-IDF sparse dengan teks sangat pendek** (median 5 token) memang cenderung menghasilkan klaster berdasarkan satu kata dominan. Untuk teks pendek, cosine/spherical K-Means, NMF, atau embedding (IndoBERT / sentence-transformers) biasanya jauh lebih baik.
5. **Contoh ulasan representatif tidak informatif:** contoh terdekat ke centroid adalah duplikat pendek ("ramai", "ramai", "ramai", ...; "bagus" ×5). Perlu deduplikasi dan/atau syarat panjang minimum saat memilih contoh.
6. **Seluruh kode berada di level modul** (tanpa fungsi/`main()`), sehingga sulit diimpor atau diuji, berbeda dengan `preprocessing.py` yang sudah memakai `main()`.
7. **Ulasan duplikat dan ulasan satu kata ikut di-cluster.** 126 ulasan satu kata ada di klaster 0 dan 27 di klaster 2, sehingga hasil clustering terdistorsi.

### 4.3 File Pendukung

- **`README.md` kosong.** Belum ada deskripsi proyek, cara instalasi, atau cara menjalankan.
- **`requirements.txt` ber-encoding UTF-16 LE + CRLF.** `pip` biasanya bisa membacanya (deteksi BOM), tetapi alat lain (`cat`, `grep`, sebagian CI/linter) gagal. Ini terjadi karena file dibuat dengan `pip freeze > requirements.txt` di PowerShell 5. Simpan ulang sebagai UTF-8.
- Isi `requirements.txt` adalah hasil *freeze* lingkungan: banyak paket Jupyter (`ipykernel`, `jupyter_client`, `debugpy`, dll.) padahal tidak ada notebook, dan `nltk` serta `seaborn` tidak dipakai di kode. Dependensi inti yang benar-benar dipakai hanya `pandas`, `Sastrawi`, `scikit-learn`, dan `matplotlib`.

---

## 5. Analisis Hasil Clustering

### 5.1 Evaluasi Jumlah Klaster (`hasil/evaluasi_k.csv`)

| K | Inertia | Silhouette |
|--:|--------:|-----------:|
| 2 | 989,64 | 0,0394 |
| **3** | **977,55** | **0,0361** ← dipilih |
| 4 | 958,45 | 0,0436 |
| 5 | 940,44 | 0,0535 |
| 6 | 936,60 | 0,0500 |
| 7 | 926,14 | 0,0572 |
| 8 | 915,40 | 0,0614 |
| 9 | 912,19 | 0,0658 |
| 10 | 896,97 | **0,0711** |

**Interpretasi:**
- **Semua silhouette < 0,08.** Secara umum, nilai di bawah 0,25 dianggap "tidak ada struktur substansial", jadi klaster yang terbentuk pada dasarnya hampir arbitrer.
- Silhouette **terus naik sampai batas atas rentang (K=10)**. Ini bukan puncak, melainkan tanda bahwa rentang K belum cukup atau metodenya kurang cocok.
- Grafik **elbow** menunjukkan tekukan ringan di **K=5** (penurunan inertia melandai setelah K=5), dan K=5 juga merupakan puncak lokal silhouette. **K=5 lebih bisa dipertanggungjawabkan daripada K=3.**

### 5.2 Hasil Klaster Final (K=3)

| Klaster | Jumlah | % | Kata kunci centroid | Interpretasi nyata |
|--------:|-------:|--:|---------------------|--------------------|
| 0 | 789 | 73,3% | ramai, parkir, tempat, mantap, kuliner, seru, baik, oke, lengkap, belanja | **Klaster "sisa"** yang mencampur semua aspek. Contoh terdekat: "ramai" ×5. |
| 1 | 248 | 23,0% | banyak, makan, enak, tempat, kuliner, pilih, *banyak makan*, *banyak pilih*, jajan, *makan enak* | Ulasan yang **mengandung kata "banyak"**, sebagian besar soal kuliner. Ada juga "banyak copet" (keamanan) yang ikut masuk ke sini. |
| 2 | 39 | 3,6% | bagus, tempat bagus, tempat, muas, libur, tidak_bakal, hangout, mantap, foto, nongkrong | **Ulasan pendek "bagus/good"** (rata-rata 1,5 token). |

**Kesimpulan:** klaster terbentuk berdasarkan **kata tunggal yang dominan**, bukan aspek. Kolom `label_aspek` di `ringkasan_cluster.csv` masih kosong, dan dengan hasil seperti ini memang sulit diberi label aspek yang bermakna. Ulasan yang menyebut parkir tersebar (12% di klaster 0, 6% di klaster 1), jadi aspek parkir tidak terisolasi.

---

## 6. Rekomendasi

### Prioritas Tinggi

1. **Tentukan pendekatan sentimen.** Pilihan:
   - **Scraping ulang dengan rating bintang**, lalu jadikan label (1–2 = negatif, 3 = netral, 4–5 = positif) dan latih klasifier (Naive Bayes / SVM / Logistic Regression pada TF-IDF, atau fine-tune IndoBERT).
   - **Labeling manual** sebagian data (mis. 300–500 ulasan) sebagai data latih/uji.
   - **Lexicon-based** (mis. InSet, Indonesia Sentiment Lexicon) sebagai baseline tanpa label. Negasi gabungan (`tidak_bersih`) sudah siap untuk pendekatan ini.
2. **Perbaiki clustering aspek:**
   - Buang duplikat dan ulasan ≤2 token sebelum clustering (atau beri label "umum/pujian singkat" secara langsung).
   - Coba **NMF** atau **LDA** (sesuai nama file), atau **BERTopic / embedding IndoBERT + K-Means/HDBSCAN**, yang jauh lebih cocok untuk teks pendek.
   - Jika tetap memakai K-Means, normalisasi vektor (cosine) dan perluas rentang K, lalu pertimbangkan K=5 sebagai titik awal.
   - Alternatif yang lebih terkontrol: **aspect keyword dictionary** (kuliner, parkir, kebersihan, fasilitas ibadah/toilet, harga, keramaian, keamanan, belanja), lalu analisis sentimen per aspek (*Aspect-Based Sentiment Analysis*).
3. **Isi `K_OPTIMAL` berdasarkan bukti evaluasi** dan dokumentasikan alasannya.

### Prioritas Sedang

4. Perbaiki preprocessing:
   - Tambahkan pengecualian stemming: `memuaskan→puas`, `berbagai→berbagai`, `sepadan→sepadan`.
   - Lewati kata bantu saat menggabung negasi: `tidak bakal nyesel` → `tidak_nyesel`/`tidak_menyesal`.
   - Tambahkan slang yang lolos (`deket`, `kluarga`, `aseli`, `nyesel`, `unt`, `adh`, `sbentar`, `mal→mall`) dan perluas regex tawa.
5. Pertimbangkan menerjemahkan 83 ulasan Inggris daripada membuangnya.
6. Refactor `topic_modelling.py` ke dalam fungsi + `main()` dan ganti namanya menjadi `clustering.py` jika tetap memakai K-Means.
7. Pilih contoh ulasan representatif yang unik dan cukup panjang.

### Prioritas Rendah

8. Isi `README.md`: tujuan, sumber data, cara instalasi (`pip install -r requirements.txt`), cara menjalankan (`python preprocessing.py` → `python topic_modelling.py`), dan penjelasan output.
9. Simpan ulang `requirements.txt` sebagai UTF-8 dan rampingkan ke dependensi yang benar-benar dipakai.
10. Anonimkan `user_name` (ganti dengan ID/hash) sebelum repo dipublikasikan lebih luas.
11. Catat tanggal scraping agar `review_time` relatif bisa dikonversi ke tanggal.

---

## 7. Cara Menjalankan (kondisi saat ini)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python preprocessing.py      # → data/processed/*.csv
python topic_modelling.py    # → hasil/*
```

---

*Laporan ini dibuat dari pembacaan seluruh kode dan profil statistik semua file data/hasil di repo. Tidak ada file proyek yang diubah selain penambahan laporan ini.*
