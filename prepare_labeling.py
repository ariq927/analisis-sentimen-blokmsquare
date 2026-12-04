"""
prepare_labeling.py - Menyiapkan sampel ulasan unik untuk pelabelan sentimen manual.

Alur:
  1. Memuat data/processed/dataset-blokmsquare_clean.csv
  2. Menghapus duplikat berdasarkan review_text (mencegah kebocoran train/test)
  3. Mengambil 220 sampel acak + 100 sampel terarah (kandidat negatif/netral)
     agar ketiga kelas (positif, netral, negatif) cukup terwakili saat pelatihan model
  4. Menyimpan template kosong ke data/labeled/sample_for_labeling.csv

Jalankan setelah preprocessing.py:
    python prepare_labeling.py
"""
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CLEAN_PATH = BASE_DIR / 'data' / 'processed' / 'dataset-blokmsquare_clean.csv'
OUTPUT_DIR = BASE_DIR / 'data' / 'labeled'
SAMPLE_PATH = OUTPUT_DIR / 'sample_for_labeling.csv'

N_RANDOM = 220
N_TARGETED = 100
RANDOM_STATE = 42

# Sinyal kandidat ulasan negatif atau netral untuk memperkaya sampel kelas minoritas
TARGETED_PATTERN = re.compile(
    r'\b(?:'
    r'tidak_\w+|bukan_\w+|belum_\w+|'
    r'kotor|jorok|bau|becek|dekil|kumuh|tikus|kecoa|kecoak|'
    r'mahal|overprice|pungli|preman|copet|liar|dobel|double|'
    r'susah|sulit|macet|panas|gerah|sumpek|sesak|sempit|'
    r'jelek|buruk|kecewa|parah|payah|ampas|zonk|rusak|pecah|hilang|ilang|'
    r'kurang|minim|ketus|judes|jutek|cerewet|jahat|ganggu|marah|kapok|perbaiki|'
    r'biasa|lumayan|lewat|sejarah|aldiron|dulu|kajian|sholat|solat|sepi|mampir|tutup'
    r')\b',
    flags=re.IGNORECASE,
)


def create_labeling_sample(
    clean_path: Path = CLEAN_PATH,
    sample_path: Path = SAMPLE_PATH,
    n_random: int = N_RANDOM,
    n_targeted: int = N_TARGETED,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    if not clean_path.exists():
        raise FileNotFoundError(
            f'Dataset bersih tidak ditemukan: {clean_path}. Jalankan preprocessing.py terlebih dahulu.'
        )

    df = pd.read_csv(clean_path, encoding='utf-8-sig')
    required_cols = {'review_id', 'review_text', 'clean_text'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'Kolom wajib tidak ditemukan di dataset bersih: {missing}')

    # Deduplikasi berdasarkan teks asli yang dinormalisasi spasi & huruf kecilnya
    df['_dedup_key'] = (
        df['review_text']
        .astype(str)
        .str.lower()
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
    )
    df_unique = df.drop_duplicates(subset=['_dedup_key'], keep='first').drop(columns=['_dedup_key']).reset_index(drop=True)

    # 1. Sampel acak representatif
    n_rand_actual = min(n_random, len(df_unique))
    rand_df = df_unique.sample(n=n_rand_actual, random_state=random_state).copy()
    rand_df['sample_type'] = 'random'

    # 2. Sampel terarah dari sisa data untuk memperkaya kelas negatif & netral
    remaining = df_unique[~df_unique['review_id'].isin(rand_df['review_id'])].copy()
    mask_target = (
        remaining['clean_text'].astype(str).str.contains(TARGETED_PATTERN)
        | remaining['review_text'].astype(str).str.contains(TARGETED_PATTERN)
    )
    target_pool = remaining[mask_target]
    n_targ_actual = min(n_targeted, len(target_pool))
    targ_df = target_pool.sample(n=n_targ_actual, random_state=random_state).copy()
    targ_df['sample_type'] = 'targeted'

    sample_df = (
        pd.concat([rand_df, targ_df], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    out_df = sample_df[['review_id', 'sample_type', 'review_text', 'clean_text']].copy()
    out_df['sentiment'] = ''
    out_df['catatan'] = ''

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(sample_path, index=False, encoding='utf-8-sig')

    print(f'Total ulasan bersih         : {len(df)}')
    print(f'Total ulasan unik           : {len(df_unique)}')
    print(f'Sampel acak                 : {n_rand_actual}')
    print(f'Sampel terarah (neg/netral) : {n_targ_actual}')
    print(f'Total sampel pelabelan      : {len(out_df)}')
    print(f'Tersimpan di                : {sample_path}')
    return out_df


def main():
    create_labeling_sample()
    print('\nPanduan singkat pelabelan:')
    print('  - positif : pujian, puas, nyaman, merekomendasikan')
    print('  - negatif : keluhan, kecewa, kritik dominan (pungli, kotor, panas, tidak aman)')
    print('  - netral  : informatif/faktual tanpa opini jelas, atau pro-kontra berimbang')
    print('  Selalu baca kolom review_text asli dan simpan hasil ke data/labeled/dataset_labeled.csv')


if __name__ == '__main__':
    main()
