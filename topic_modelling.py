"""
topic_modelling.py - Pemodelan Aspek (Clustering + NMF + Kamus Multi-Label)
dan Aspect-Based Sentiment Analysis (ABSA) ulasan Blok M Square.

Perbaikan dari versi awal:
  1. Terstruktur dalam fungsi modular + main()
  2. Memisahkan ulasan sangat singkat (<=2 token) agar tidak merusak klaster
  3. Menggunakan TF-IDF L2-normalized + Cosine Silhouette & membandingkan NMF
  4. Memilih contoh ulasan representatif yang unik & informatif (bukan duplikat 1 kata)
  5. Mengisi kolom label_aspek secara otomatis berdasarkan kata kunci dominan
  6. Menambahkan ekstraksi aspek multi-label (Aspect Keyword Dictionary) dan
     menggabungkannya dengan hasil analisis sentimen (ABSA)

Jalankan setelah preprocessing.py (dan sentiment_analysis.py untuk ABSA lengkap):
    python topic_modelling.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
CLEAN_PATH = BASE_DIR / 'data' / 'processed' / 'dataset-blokmsquare_clean.csv'
SENTIMENT_PATH = BASE_DIR / 'hasil' / 'dataset_blokmsquare_sentiment.csv'
OUTPUT_DIR = BASE_DIR / 'hasil'

K_RANGE = range(2, 11)
K_OPTIMAL = 5  # Berdasarkan tekukan Elbow & puncak lokal Silhouette pada data informatif
TOP_N_WORDS = 10
N_EXAMPLES = 5
MIN_TOKENS_CLUSTER = 3
RANDOM_STATE = 42

DOMAIN_STOPWORDS = {'blok', 'square', 'mall', 'tempat', 'banyak'}

# Kamus kata kunci multi-label per aspek (dicocokkan dengan word boundary)
ASPECT_KEYWORDS: dict[str, list[str]] = {
    'Kuliner & Makanan': [
        'makan', 'makanan', 'kuliner', 'kulineran', 'jajan', 'jajanan', 'restoran', 'resto',
        'kafe', 'cafe', 'kopi', 'ngopi', 'coffee', 'pujasera', 'foodcourt', 'food court',
        'food', 'minum', 'minuman', 'lezat', 'sedap', 'bakmi', 'bakso', 'ayam', 'soto',
        'gultik', 'dimsum', 'burger', 'gelato', 'matcha', 'jus', 'mochi', 'pastry',
        'bazaar', 'warung', 'lapar', 'ngemil', 'kaki lima', 'street food', 'bebek',
        'gudeg', 'cimol', 'dessert', 'sate', 'mie', 'nasi', 'roti', 'kue', 'snack', 'umkm',
        'menu', 'porsi', 'rasa', 'hidangan', 'kulineran',
    ],
    'Parkir & Akses': [
        'parkir', 'parkiran', 'tukang parkir', 'jukir', 'karcis', 'portal', 'motor', 'mobil',
        'sepeda', 'akses', 'mrt', 'krl', 'transjakarta', 'busway', 'transum', 'transportasi',
        'halte', 'terminal', 'csw', 'strategis', 'macet', 'lift', 'eskalator', 'lokasi',
        'jangkau', 'terjangkau lokasi', 'manuver', 'ojol', 'gojek', 'parkir liar',
        'bayar dobel', 'parkir double', 'dobel', 'tiket parkir', 'kendaraan', 'kendara',
    ],
    'Fasilitas & Kebersihan': [
        'toilet', 'kamar mandi', 'wc', 'sanitasi', 'tisu', 'gayung', 'pengunci', 'kunci',
        'masjid', 'mesjid', 'mushola', 'musholanya', 'sholat', 'solat', 'kajian', 'mukena',
        'nurul iman', 'nuruliman', 'ac', 'kipas', 'angin', 'panas', 'gerah', 'adem', 'dingin',
        'bersih', 'kebersihan', 'kotor', 'jorok', 'bau', 'becek', 'dekil', 'kumuh', 'tikus',
        'kecoa', 'kecoak', 'fasilitas', 'coworking', 'xxi', 'bioskop', 'cinema', 'karaoke',
        'arcade', 'tempat duduk', 'kursi', 'denah', 'informasi', 'rawat', 'terawat',
        'rusak', 'pecah', 'sumpek', 'rokok', 'asbak', 'asap', 'rapi', 'tata', 'basement',
        'lantai', 'gedung', 'indoor', 'outdoor', 'rooftop',
    ],
    'Belanja & Harga': [
        'belanja', 'perbelanjaan', 'shopping', 'toko', 'tenant', 'kios', 'lapak', 'outlet',
        'produk', 'barang', 'jual', 'beli', 'harga', 'murah', 'mahal', 'terjangkau',
        'overprice', 'budget', 'hemat', 'kantong', 'sewa', 'buku', 'komik', 'majalah',
        'novel', 'kaset', 'vinyl', 'piringan', 'thrift', 'thrifting', 'baju', 'celana',
        'pakaian', 'batik', 'fashion', 'sepatu', 'tas', 'emas', 'batu akik', 'akik',
        'aksesoris', 'apotek', 'lengkap', 'komplit', 'variatif', 'sepadan', 'cash',
        'qris', 'qrish', 'oleh oleh', 'souvenir', 'hp', 'laptop', 'gadget', 'jam tangan',
    ],
    'Suasana & Keramaian': [
        'ramai', 'rame', 'padat', 'penuh', 'sesak', 'antri', 'antre', 'sepi', 'suasana',
        'vibes', 'nuansa', 'nyaman', 'seru', 'asik', 'asyik', 'nongkrong', 'nongki',
        'hangout', 'chill', 'santai', 'foto', 'photobooth', 'fotobox', 'spot', 'aesthetic',
        'estetik', 'viral', 'hits', 'trend', 'skena', 'kalcer', 'anak muda', 'genz',
        'genzi', 'keluarga', 'teman', 'pasangan', 'ngedate', 'date', 'weekend', 'weekday',
        'akhir pekan', 'libur', 'hibur', 'hiburan', 'event', 'festival', 'nostalgia',
        'jadul', 'vintage', 'klasik', 'legendaris', 'berisik', 'luas', 'indah', 'hidup',
        'cuci mata', 'jalan santai', 'explore', 'eksplor',
    ],
    'Pelayanan & Keamanan': [
        'layan', 'pelayanan', 'staf', 'staff', 'petugas', 'karyawan', 'penjual', 'kasir',
        'ramah', 'sopan', 'tidak_sopan', 'judes', 'jutek', 'ketus', 'cerewet', 'sabar',
        'responsif', 'aman', 'keamanan', 'tidak_aman', 'satpam', 'security', 'preman',
        'copet', 'hilang', 'ilang', 'helm', 'cctv', 'baret', 'dompet', 'kelola',
        'pengelola', 'manajemen', 'tertib', 'sigap', 'tegur', 'ganggu', 'sales', 'pungli',
        'jujur', 'tidak_jujur', 'tidak_ramah', 'tidak_respon',
    ],
}

ASPECT_PATTERNS: dict[str, re.Pattern] = {
    aspect: re.compile(
        r'\b(?:' + '|'.join(re.escape(k) for k in sorted(set(kws), key=len, reverse=True)) + r')\b',
        flags=re.IGNORECASE,
    )
    for aspect, kws in ASPECT_KEYWORDS.items()
}


def filter_words(text: str) -> str:
    if not isinstance(text, str):
        return ''
    return ' '.join(w for w in text.split() if w.lower() not in DOMAIN_STOPWORDS)


def infer_aspect_label(top_words: list[str]) -> str:
    """Petakan daftar kata kunci klaster/topik ke nama aspek yang paling cocok."""
    joined = ' '.join(top_words)
    scores = {
        aspect: len(pattern.findall(joined))
        for aspect, pattern in ASPECT_PATTERNS.items()
    }
    best_aspect, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score == 0:
        return 'Umum / Lainnya'
    # Jika ada aspek kedua yang sangat dekat, gabungkan agar transparan
    second = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[1]
    if second[1] >= 2 and second[1] >= best_score - 1:
        return f'{best_aspect} / {second[0]}'
    return best_aspect


def extract_aspects_row(clean_text: str, raw_text: str) -> list[str]:
    combined = f'{clean_text} {raw_text}'.lower()
    matched = [
        aspect for aspect, pattern in ASPECT_PATTERNS.items()
        if pattern.search(combined)
    ]
    return matched if matched else ['Umum / Lainnya']


def pick_unique_examples(
    df_subset: pd.DataFrame,
    scores: np.ndarray,
    n_examples: int = N_EXAMPLES,
    min_words: int = 4,
) -> list[str]:
    order = np.argsort(scores)[::-1]
    chosen = []
    seen = set()
    # Pass 1: utamakan ulasan unik yang cukup panjang agar informatif
    for pos in order:
        raw = str(df_subset.iloc[pos]['review_text']).replace('\n', ' ').strip()
        key = raw.lower()
        if key in seen:
            continue
        if len(raw.split()) >= min_words:
            seen.add(key)
            chosen.append(raw[:160] + ('...' if len(raw) > 160 else ''))
            if len(chosen) >= n_examples:
                return chosen
    # Pass 2: fallback jika kurang dari n_examples
    for pos in order:
        raw = str(df_subset.iloc[pos]['review_text']).replace('\n', ' ').strip()
        key = raw.lower()
        if key not in seen:
            seen.add(key)
            chosen.append(raw[:160] + ('...' if len(raw) > 160 else ''))
            if len(chosen) >= n_examples:
                break
    return chosen


def run_unsupervised_modeling(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    df = df.copy()
    df['text_for_clustering'] = df['clean_text'].apply(filter_words)
    df['n_tokens_cluster'] = df['text_for_clustering'].apply(lambda s: len(s.split()))

    is_info = df['n_tokens_cluster'] >= MIN_TOKENS_CLUSTER
    df_info = df[is_info].reset_index(drop=True)
    print(f'Total ulasan valid                : {len(df)}')
    print(f'Ulasan informatif (>={MIN_TOKENS_CLUSTER} token)   : {len(df_info)}')
    print(f'Ulasan singkat (<{MIN_TOKENS_CLUSTER} token)       : {(~is_info).sum()} -> kategori "Umum / Ulasan Singkat"')

    vectorizer = TfidfVectorizer(
        max_features=1000,
        min_df=2,
        max_df=0.80,
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm='l2',
    )
    tfidf_matrix = vectorizer.fit_transform(df_info['text_for_clustering'])
    terms = vectorizer.get_feature_names_out()
    print(f'Matriks TF-IDF informatif         : {tfidf_matrix.shape}')

    pd.DataFrame({'term': terms}).to_csv(
        output_dir / 'tfidf_features.csv', index=False, encoding='utf-8-sig'
    )

    # Evaluasi K=2..10 pada vektor L2-normalized dengan cosine silhouette
    valid_k = [k for k in K_RANGE if k < tfidf_matrix.shape[0]]
    inertia_values, silhouette_values = [], []
    for k in valid_k:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(tfidf_matrix)
        inertia_values.append(km.inertia_)
        sil = silhouette_score(tfidf_matrix, labels, metric='cosine')
        silhouette_values.append(sil)
        print(f'  K={k:2d} | Inertia={km.inertia_:7.2f} | Cosine Silhouette={sil:.4f}')

    eval_df = pd.DataFrame({
        'K': valid_k,
        'Inertia': inertia_values,
        'Silhouette_Score': silhouette_values,
    })
    eval_df.to_csv(output_dir / 'evaluasi_k.csv', index=False, encoding='utf-8-sig')

    # Simpan grafik Elbow & Silhouette
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(valid_k, inertia_values, marker='o', linewidth=2, color='#2563eb')
    plt.axvline(K_OPTIMAL, linestyle='--', color='#dc2626', alpha=0.7, label=f'K dipilih = {K_OPTIMAL}')
    plt.xticks(valid_k)
    plt.xlabel('Jumlah Klaster (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method (Ulasan Informatif >= 3 Token) - Blok M Square')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'elbow_method.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(valid_k, silhouette_values, marker='o', linewidth=2, color='#059669')
    plt.axvline(K_OPTIMAL, linestyle='--', color='#dc2626', alpha=0.7, label=f'K dipilih = {K_OPTIMAL}')
    plt.xticks(valid_k)
    plt.xlabel('Jumlah Klaster (K)')
    plt.ylabel('Cosine Silhouette Score')
    plt.title('Cosine Silhouette Score (Ulasan Informatif >= 3 Token) - Blok M Square')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'silhouette_score.png', dpi=300)
    plt.close()

    # K-Means Final (K=K_OPTIMAL)
    kmeans = KMeans(n_clusters=K_OPTIMAL, random_state=RANDOM_STATE, n_init=20)
    info_clusters = kmeans.fit_predict(tfidf_matrix)

    cluster_label_map = {}
    summary_rows = []
    for cid in range(K_OPTIMAL):
        mask_c = info_clusters == cid
        c_df = df_info[mask_c]
        c_mat = tfidf_matrix[mask_c]
        centroid = kmeans.cluster_centers_[cid]
        top_idx = centroid.argsort()[-TOP_N_WORDS:][::-1]
        top_words = [terms[i] for i in top_idx]
        aspek_lbl = infer_aspect_label(top_words)
        cluster_label_map[cid] = aspek_lbl

        sims = cosine_similarity(c_mat, centroid.reshape(1, -1)).ravel()
        examples = pick_unique_examples(c_df, sims, N_EXAMPLES)

        summary_rows.append({
            'cluster': cid,
            'jumlah_ulasan': int(mask_c.sum()),
            'kata_kunci': ', '.join(top_words),
            'contoh_ulasan': ' || '.join(examples),
            'label_aspek': aspek_lbl,
        })

    # Tambahkan baris untuk ulasan singkat (-1)
    short_df = df[~is_info]
    summary_rows.append({
        'cluster': -1,
        'jumlah_ulasan': int(len(short_df)),
        'kata_kunci': '(ulasan singkat < 3 token)',
        'contoh_ulasan': ' || '.join(short_df['review_text'].astype(str).drop_duplicates().head(N_EXAMPLES).tolist()),
        'label_aspek': 'Umum / Ulasan Singkat',
    })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / 'ringkasan_cluster.csv', index=False, encoding='utf-8-sig')

    # NMF Topic Modelling (K=K_OPTIMAL) pada ulasan informatif
    nmf = NMF(n_components=K_OPTIMAL, random_state=RANDOM_STATE, init='nndsvda', max_iter=400)
    W = nmf.fit_transform(tfidf_matrix)
    H = nmf.components_
    nmf_topics = W.argmax(axis=1)

    nmf_label_map = {}
    nmf_rows = []
    for tid in range(K_OPTIMAL):
        top_idx = H[tid].argsort()[-TOP_N_WORDS:][::-1]
        top_words = [terms[i] for i in top_idx]
        aspek_lbl = infer_aspect_label(top_words)
        nmf_label_map[tid] = aspek_lbl
        mask_t = nmf_topics == tid
        examples = pick_unique_examples(df_info[mask_t], W[mask_t, tid], N_EXAMPLES)
        nmf_rows.append({
            'nmf_topic': tid,
            'jumlah_ulasan': int(mask_t.sum()),
            'kata_kunci': ', '.join(top_words),
            'contoh_ulasan': ' || '.join(examples),
            'label_aspek': aspek_lbl,
        })
    pd.DataFrame(nmf_rows).to_csv(
        output_dir / 'ringkasan_topik_nmf.csv', index=False, encoding='utf-8-sig'
    )

    # Gabungkan kembali ke df penuh
    df['cluster'] = -1
    df.loc[is_info, 'cluster'] = info_clusters
    df['cluster_aspek'] = df['cluster'].map(cluster_label_map).fillna('Umum / Ulasan Singkat')

    df['nmf_topic'] = -1
    df.loc[is_info, 'nmf_topic'] = nmf_topics
    df['nmf_aspek'] = df['nmf_topic'].map(nmf_label_map).fillna('Umum / Ulasan Singkat')

    cluster_counts = (
        df.groupby(['cluster', 'cluster_aspek'])
        .size()
        .reset_index(name='jumlah_ulasan')
        .sort_values('cluster')
    )
    cluster_counts.to_csv(
        output_dir / 'jumlah_ulasan_per_cluster.csv', index=False, encoding='utf-8-sig'
    )

    print('\nRingkasan K-Means (K=5 + ulasan singkat):')
    for _, r in summary_df.iterrows():
        print(f"  Klaster {int(r['cluster']):2d} ({int(r['jumlah_ulasan']):3d}) [{r['label_aspek']}] -> {r['kata_kunci']}")

    print('\nRingkasan NMF Topic Modelling (5 topik):')
    for r in nmf_rows:
        print(f"  Topik   {r['nmf_topic']:2d} ({r['jumlah_ulasan']:3d}) [{r['label_aspek']}] -> {r['kata_kunci']}")

    return df


def run_aspect_absa(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    df = df.copy()
    aspect_lists = [
        extract_aspects_row(cln, raw)
        for cln, raw in zip(df['clean_text'].astype(str), df['review_text'].astype(str))
    ]
    df['aspek_list'] = ['; '.join(a) for a in aspect_lists]
    df['jumlah_aspek'] = [len(a) for a in aspect_lists]

    all_aspects = list(ASPECT_KEYWORDS.keys()) + ['Umum / Lainnya']
    for aspect in all_aspects:
        col = 'aspek_' + re.sub(r'[^a-z0-9]+', '_', aspect.lower()).strip('_')
        df[col] = [int(aspect in a) for a in aspect_lists]

    # Simpan dataset clustered + aspek
    df.to_csv(output_dir / 'dataset_blokmsquare_clustered.csv', index=False, encoding='utf-8-sig')
    df.to_csv(output_dir / 'dataset_blokmsquare_absa.csv', index=False, encoding='utf-8-sig')

    # Jika kolom sentiment tersedia, hitung tabel ABSA per aspek
    if 'sentiment' in df.columns:
        rows = []
        n_total = len(df)
        for aspect in all_aspects:
            mask = pd.Series([aspect in a for a in aspect_lists], index=df.index)
            sub = df[mask]
            total = len(sub)
            pos = int((sub['sentiment'] == 'positif').sum())
            net = int((sub['sentiment'] == 'netral').sum())
            neg = int((sub['sentiment'] == 'negatif').sum())
            pct_pos = round(pos / total * 100, 2) if total else 0.0
            pct_net = round(net / total * 100, 2) if total else 0.0
            pct_neg = round(neg / total * 100, 2) if total else 0.0
            rows.append({
                'aspek': aspect,
                'jumlah_ulasan': total,
                'pct_dari_dataset': round(total / n_total * 100, 2),
                'positif': pos,
                'netral': net,
                'negatif': neg,
                'pct_positif': pct_pos,
                'pct_netral': pct_net,
                'pct_negatif': pct_neg,
                'net_sentiment': round(pct_pos - pct_neg, 2),
            })
        absa_df = pd.DataFrame(rows).sort_values('jumlah_ulasan', ascending=False).reset_index(drop=True)
        absa_df.to_csv(output_dir / 'ringkasan_sentimen_per_aspek.csv', index=False, encoding='utf-8-sig')

        print('\n' + '=' * 64)
        print('RINGKASAN ASPECT-BASED SENTIMENT ANALYSIS (ABSA)')
        print('=' * 64)
        print(absa_df[['aspek', 'jumlah_ulasan', 'positif', 'netral', 'negatif', 'pct_positif', 'pct_negatif', 'net_sentiment']].to_string(index=False))
    else:
        print('\nCatatan: kolom sentiment belum ada. Jalankan sentiment_analysis.py lalu jalankan ulang topic_modelling.py untuk tabel ABSA.')

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = SENTIMENT_PATH if SENTIMENT_PATH.exists() else CLEAN_PATH
    if not source_path.exists():
        raise FileNotFoundError(f'Dataset tidak ditemukan: {source_path}')

    print('=' * 64)
    print(f'1. MEMUAT DATASET: {source_path.name}')
    print('=' * 64)
    df = pd.read_csv(source_path, encoding='utf-8-sig')
    df['clean_text'] = df['clean_text'].fillna('').astype(str).str.strip()
    df = df[df['clean_text'] != ''].reset_index(drop=True)

    print('\n' + '=' * 64)
    print('2. UNSUPERVISED TOPIC MODELLING & CLUSTERING (K-MEANS + NMF)')
    print('=' * 64)
    df = run_unsupervised_modeling(df, OUTPUT_DIR)

    print('\n' + '=' * 64)
    print('3. EKSTRAKSI ASPEK MULTI-LABEL & ABSA')
    print('=' * 64)
    run_aspect_absa(df, OUTPUT_DIR)
    print('\nSelesai. Seluruh output tersimpan di folder hasil/.')


if __name__ == '__main__':
    main()
