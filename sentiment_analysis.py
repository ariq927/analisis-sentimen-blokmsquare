"""
sentiment_analysis.py - Pelatihan, evaluasi, dan prediksi model analisis sentimen
ulasan Google Maps Blok M Square.

Alur:
  1. Memuat data berlabel (data/labeled/dataset_labeled.csv) dan menyelaraskan clean_text terbaru
  2. Membandingkan baseline TF-IDF (LogisticRegression, LinearSVC, MultinomialNB)
     dengan model Hybrid (Word+Char TF-IDF + Fitur Sinyal Leksikon & Polaritas Indonesia)
     di dalam sklearn Pipeline (mencegah data leakage):
     - 5-Fold Stratified Cross-Validation (Macro-F1, Weighted-F1, Accuracy)
     - Hold-out 80/20 Stratified Train/Test Split
  3. Menyimpan laporan evaluasi, confusion matrix (test & 5-fold OOF), dan error analysis
  4. Melatih ulang model terbaik pada seluruh data berlabel dan memprediksi seluruh dataset bersih
  5. Menyimpan hasil ke hasil/dataset_blokmsquare_sentiment.csv (dengan kolom label_source)

Jalankan setelah data/labeled/dataset_labeled.csv siap:
    python sentiment_analysis.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
CLEAN_PATH = BASE_DIR / 'data' / 'processed' / 'dataset-blokmsquare_clean.csv'
LABELED_PATH = BASE_DIR / 'data' / 'labeled' / 'dataset_labeled.csv'
OUTPUT_DIR = BASE_DIR / 'hasil'

LABELS = ['negatif', 'netral', 'positif']
RANDOM_STATE = 42

# Leksikon umum Bahasa Indonesia (stateless, bebas data leakage) untuk fitur polaritas & deteksi ulasan netral/campuran
POS_LEXICON = {
    'bagus', 'enak', 'mantap', 'seru', 'nyaman', 'bersih', 'murah', 'lengkap', 'komplit',
    'keren', 'asik', 'asyik', 'puas', 'terbaik', 'baik', 'ramah', 'suka', 'cinta', 'favorit',
    'rekomendasi', 'recommended', 'cocok', 'oke', 'top', 'jos', 'senang', 'menyenangkan',
    'menarik', 'tarik', 'lezat', 'sedap', 'gurih', 'segar', 'wangi', 'adem', 'sejuk',
    'luas', 'rapi', 'strategis', 'mudah', 'gampang', 'cepat', 'sabar', 'responsif', 'cekatan',
    'informatif', 'hemat', 'terjangkau', 'jangkau', 'sepadan', 'surga', 'indah', 'hidup',
    'lucu', 'gemes', 'unik', 'elegan', 'autentik', 'aman', 'tenang', 'khusyuk', 'comfy',
    'happy', 'heppy', 'nice', 'warm', 'best', 'good', 'great', 'love', 'goks', 'cakep',
    'wajib', 'kangen', 'semarak', 'syukur', 'berkat', 'diskon', 'miring', 'variatif',
    'beragam', 'memadai', 'rawat', 'terawat', 'betah', 'gratis', 'wajar', 'sahabat',
}

NEG_LEXICON = {
    'kotor', 'jorok', 'terjorok', 'bau', 'becek', 'dekil', 'kumuh', 'sampah', 'tikus',
    'kecoa', 'kecoak', 'panas', 'gerah', 'sumpek', 'sesak', 'sempit', 'pengap',
    'mahal', 'overprice', 'pungli', 'liar', 'preman', 'copet', 'curi', 'hilang', 'ilang',
    'baret', 'rusak', 'pecah', 'zonk', 'ampas', 'payah', 'parah', 'jelek', 'buruk',
    'kecewa', 'kesal', 'marah', 'males', 'malas', 'kapok', 'ribet', 'susah', 'sulit',
    'syulit', 'macet', 'rayap', 'lambat', 'lama', 'kelamaan', 'antri', 'antre',
    'kurang', 'minim', 'semrawut', 'berantakan', 'ngawur', 'aneh', 'bingung', 'nyasar',
    'kesasar', 'buta', 'pusing', 'capek', 'lelah', 'judes', 'jutek', 'ketus', 'cerewet',
    'jahat', 'galak', 'bego', 'tolol', 'ganggu', 'berisik', 'monoton', 'palsu', 'sepi',
    'mati', 'dobel', 'double', 'tembak', 'rugi', 'kaget', 'sedih', 'prihatin', 'bahaya',
    'luka', 'histeris', 'complain', 'komplain', 'perbaiki', 'renovasi', 'benahi', 'tertib',
    'koreksi', 'salah', 'minus', 'kendala', 'keluh', 'bintang', 'sorry', 'sarkas',
}

# Negasi yang bermakna positif dalam bahasa Indonesia
POS_NEGATIONS = {
    'tidak_sesal', 'tidak_kecewa', 'tidak_bosan', 'tidak_sepi', 'tidak_mahal',
    'tidak_lawan', 'tidak_apa', 'tidak_bingung', 'tidak_mati', 'tidak_henti',
    'tidak_berbahaya', 'tidak_asap',
}

POS_EMOJIS = set('😍🥰👍🫶❤♥🔥😆😁🤩✨😊😄😃😋💖💗💛🤍💫👌🙌')
NEG_EMOJIS = set('👎😡🤬😭🤦🥴😤😞😔💔')


class LexiconSignalExtractor(BaseEstimator, TransformerMixin):
    """Ekstraktor fitur polaritas leksikon, negasi, emoji, dan sinyal kalimat netral/campuran."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        clean_series = X['clean_text'].fillna('').astype(str)
        raw_series = X['review_text'].fillna('').astype(str)

        feats = []
        for cln, raw in zip(clean_series, raw_series):
            tokens = cln.split()
            n_tok = max(len(tokens), 1)
            raw_lower = raw.lower()

            pos_hits = 0
            neg_hits = 0
            negation_neg = 0
            negation_pos = 0

            for tok in tokens:
                if tok in POS_NEGATIONS:
                    pos_hits += 1
                    negation_pos += 1
                elif tok.startswith(('tidak_', 'bukan_', 'belum_')):
                    base = tok.split('_', 1)[1]
                    if base in NEG_LEXICON:
                        # Double negation (mis. tidak_kotor)
                        pos_hits += 1
                        negation_pos += 1
                    else:
                        neg_hits += 1
                        negation_neg += 1
                elif tok in POS_LEXICON:
                    pos_hits += 1
                elif tok in NEG_LEXICON:
                    neg_hits += 1

            # Sinyal eksplisit bintang 1/2 atau frasa keluhan kuat di teks asli
            low_star = 1.0 if ('bintang 1' in raw_lower or 'rating dua' in raw_lower or 'bintang 2' in raw_lower) else 0.0
            high_star = 1.0 if ('bintang 4' in raw_lower or 'bintang 5' in raw_lower) else 0.0
            if low_star:
                neg_hits += 2
            if high_star:
                pos_hits += 1

            pos_emoji = sum(1 for ch in raw if ch in POS_EMOJIS)
            neg_emoji = sum(1 for ch in raw if ch in NEG_EMOJIS)

            eff_pos = pos_hits + 0.6 * pos_emoji
            eff_neg = neg_hits + 0.6 * neg_emoji

            no_sentiment = 1.0 if (eff_pos == 0 and eff_neg == 0) else 0.0
            is_mixed = 1.0 if (eff_pos > 0 and eff_neg > 0) else 0.0
            balanced_mixed = 1.0 if (is_mixed and abs(eff_pos - eff_neg) <= 1.2) else 0.0
            pos_only = 1.0 if (eff_pos > 0 and eff_neg == 0) else 0.0
            neg_only = 1.0 if (eff_neg > 0 and eff_pos == 0) else 0.0

            has_qmark = 1.0 if '?' in raw else 0.0
            has_excl = 1.0 if '!' in raw else 0.0
            has_tapi = 1.0 if any(w in raw_lower.split() for w in ('tapi', 'tp', 'namun', 'cuman', 'cuma', 'minusnya', 'sayangnya')) else 0.0
            has_biasa = 1.0 if ('biasa' in tokens or 'lumayan' in tokens or 'lewat' in tokens) else 0.0

            feats.append([
                eff_pos,
                eff_neg,
                eff_pos - eff_neg,
                eff_pos / (eff_pos + eff_neg + 1.0),
                eff_neg / (eff_pos + eff_neg + 1.0),
                eff_pos / n_tok,
                eff_neg / n_tok,
                float(negation_neg),
                float(negation_pos),
                no_sentiment,
                is_mixed,
                balanced_mixed,
                pos_only,
                neg_only,
                float(pos_emoji > 0),
                float(neg_emoji > 0),
                has_qmark,
                has_excl,
                has_tapi,
                has_biasa,
                low_star,
                np.log1p(n_tok),
            ])
        return np.asarray(feats, dtype=float)


def build_models() -> dict[str, Pipeline]:
    word_col = lambda min_df=2: ColumnTransformer([
        ('word', TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=0.95,
            sublinear_tf=True,
        ), 'clean_text'),
    ])

    word_char_col = lambda: ColumnTransformer([
        ('word', TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
        ), 'clean_text'),
        ('char', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.95,
            sublinear_tf=True,
        ), 'clean_text'),
    ])

    hybrid_features = lambda: FeatureUnion([
        ('text', ColumnTransformer([
            ('word', TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95,
                sublinear_tf=True,
            ), 'clean_text'),
            ('char', TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=(3, 5),
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
            ), 'clean_text'),
        ], transformer_weights={'word': 1.0, 'char': 0.7})),
        ('lex', Pipeline([
            ('extract', LexiconSignalExtractor()),
            ('scale', StandardScaler()),
        ])),
    ], transformer_weights={'text': 1.6, 'lex': 0.55})

    return {
        'LogisticRegression (Word TF-IDF)': Pipeline([
            ('feat', word_col(min_df=2)),
            ('clf', LogisticRegression(
                class_weight='balanced',
                C=2.0,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        'LinearSVC (Word TF-IDF)': Pipeline([
            ('feat', word_col(min_df=2)),
            ('clf', LinearSVC(
                class_weight='balanced',
                C=0.5,
                random_state=RANDOM_STATE,
            )),
        ]),
        'MultinomialNB (Word TF-IDF)': Pipeline([
            ('feat', word_col(min_df=2)),
            ('clf', MultinomialNB(alpha=0.5)),
        ]),
        'LogisticRegression (Word+Char TF-IDF)': Pipeline([
            ('feat', word_char_col()),
            ('clf', LogisticRegression(
                class_weight='balanced',
                C=2.0,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        'LogisticRegression (Hybrid TF-IDF + Leksikon)': Pipeline([
            ('feat', hybrid_features()),
            ('clf', LogisticRegression(
                class_weight='balanced',
                C=1.0,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        'LinearSVC (Hybrid TF-IDF + Leksikon)': Pipeline([
            ('feat', hybrid_features()),
            ('clf', LinearSVC(
                class_weight='balanced',
                C=0.25,
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def predict_with_confidence(model: Pipeline, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    preds = model.predict(X_df)
    clf = model.named_steps['clf']
    if hasattr(clf, 'predict_proba'):
        probs = model.predict_proba(X_df)
        conf = probs.max(axis=1)
    elif hasattr(clf, 'decision_function'):
        scores = model.decision_function(X_df)
        if scores.ndim == 1:
            conf = 1.0 / (1.0 + np.exp(-np.abs(scores)))
        else:
            shifted = scores - scores.max(axis=1, keepdims=True)
            exp_s = np.exp(shifted)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            conf = probs.max(axis=1)
    else:
        conf = np.full(len(preds), np.nan)
    return preds, np.round(conf, 4)


def plot_confusion_matrices(
    y_test,
    y_test_pred,
    y_all,
    y_oof_pred,
    best_name: str,
    save_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        (axes[0], confusion_matrix(y_test, y_test_pred, labels=LABELS), f'Hold-out Test (n={len(y_test)})'),
        (axes[1], confusion_matrix(y_all, y_oof_pred, labels=LABELS), f'5-Fold CV Out-of-Fold (n={len(y_all)})'),
    ]

    for ax, cm, title in panels:
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        tick_marks = np.arange(len(LABELS))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels([l.capitalize() for l in LABELS])
        ax.set_yticks(tick_marks)
        ax.set_yticklabels([l.capitalize() for l in LABELS])
        ax.set_xlabel('Prediksi Model')
        ax.set_ylabel('Label Sebenarnya')

        row_sums = cm.sum(axis=1, keepdims=True)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = (cm[i, j] / row_sums[i, 0] * 100) if row_sums[i, 0] > 0 else 0.0
                ax.text(
                    j, i, f'{cm[i, j]}\n({pct:.1f}%)',
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else '#1f2937',
                    fontsize=9.5, fontweight='bold',
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f'Confusion Matrix - {best_name}', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print('=' * 68)
    print('1. MEMUAT DATASET BERLABEL & DATASET BERSIH')
    print('=' * 68)

    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f'Dataset bersih tidak ditemukan: {CLEAN_PATH}')
    if not LABELED_PATH.exists():
        raise FileNotFoundError(
            f'Dataset berlabel tidak ditemukan: {LABELED_PATH}. '
            'Jalankan prepare_labeling.py dan lengkapi label terlebih dahulu.'
        )

    df_clean = pd.read_csv(CLEAN_PATH, encoding='utf-8-sig')
    df_clean['clean_text'] = df_clean['clean_text'].fillna('').astype(str).str.strip()
    df_clean = df_clean[df_clean['clean_text'] != ''].reset_index(drop=True)

    df_lab = pd.read_csv(LABELED_PATH, encoding='utf-8-sig')
    df_lab['sentiment'] = df_lab['sentiment'].fillna('').astype(str).str.strip().str.lower()
    invalid = df_lab[~df_lab['sentiment'].isin(LABELS)]
    if len(invalid) > 0:
        raise ValueError(
            f'Ditemukan {len(invalid)} baris dengan label sentiment tidak valid '
            f'(harus salah satu dari {LABELS}).'
        )

    # Selaraskan clean_text terbaru dari dataset bersih melalui review_id
    if 'review_id' in df_lab.columns and 'review_id' in df_clean.columns:
        clean_lookup = df_clean.set_index('review_id')['clean_text']
        df_lab['clean_text'] = df_lab['review_id'].map(clean_lookup).fillna(df_lab['clean_text'])
    df_lab['clean_text'] = df_lab['clean_text'].fillna('').astype(str).str.strip()
    df_lab = df_lab[df_lab['clean_text'] != ''].reset_index(drop=True)

    print(f'Jumlah ulasan bersih   : {len(df_clean)}')
    print(f'Jumlah ulasan berlabel : {len(df_lab)}')
    print('\nDistribusi kelas pada data berlabel:')
    dist = df_lab['sentiment'].value_counts().reindex(LABELS, fill_value=0)
    for cls, cnt in dist.items():
        print(f'  - {cls:<8}: {cnt:3d} ({cnt / len(df_lab) * 100:.1f}%)')

    X = df_lab[['clean_text', 'review_text']].copy()
    y = df_lab['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print('\n' + '=' * 68)
    print('2. PELATIHAN & PERBANDINGAN MODEL (5-FOLD CV & 80/20 SPLIT)')
    print('=' * 68)

    models = build_models()
    eval_rows = []
    test_preds_map = {}
    oof_preds_map = {}

    for name, pipe in models.items():
        cv_res = cross_validate(
            pipe, X, y, cv=cv,
            scoring=['f1_macro', 'f1_weighted', 'accuracy'],
            n_jobs=1,
        )
        oof_pred = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)
        oof_preds_map[name] = oof_pred

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_preds_map[name] = y_pred

        row = {
            'model': name,
            'cv_macro_f1_mean': float(cv_res['test_f1_macro'].mean()),
            'cv_macro_f1_std': float(cv_res['test_f1_macro'].std()),
            'cv_weighted_f1_mean': float(cv_res['test_f1_weighted'].mean()),
            'cv_accuracy_mean': float(cv_res['test_accuracy'].mean()),
            'test_macro_f1': float(f1_score(y_test, y_pred, average='macro')),
            'test_weighted_f1': float(f1_score(y_test, y_pred, average='weighted')),
            'test_accuracy': float(accuracy_score(y_test, y_pred)),
        }
        eval_rows.append(row)
        print(
            f"{name:<46} | CV Macro-F1: {row['cv_macro_f1_mean']:.4f} "
            f"(±{row['cv_macro_f1_std']:.4f}) | Test Macro-F1: {row['test_macro_f1']:.4f} "
            f"| Test Acc: {row['test_accuracy']:.4f}"
        )

    eval_df = (
        pd.DataFrame(eval_rows)
        .sort_values(by=['cv_macro_f1_mean', 'test_macro_f1'], ascending=False)
        .reset_index(drop=True)
    )
    eval_df.to_csv(OUTPUT_DIR / 'evaluasi_model_sentimen.csv', index=False, encoding='utf-8-sig')

    best_name = eval_df.loc[0, 'model']
    best_test_pred = test_preds_map[best_name]
    best_oof_pred = oof_preds_map[best_name]

    print('\n' + '=' * 68)
    print(f'3. EVALUASI MODEL TERBAIK: {best_name}')
    print('=' * 68)

    print('\n--- Classification Report (Hold-out Test 20%) ---')
    print(classification_report(y_test, best_test_pred, labels=LABELS, digits=4))

    print('--- Classification Report (5-Fold CV Out-of-Fold, 100% data berlabel) ---')
    print(classification_report(y, best_oof_pred, labels=LABELS, digits=4))

    rep_test = pd.DataFrame(
        classification_report(y_test, best_test_pred, labels=LABELS, output_dict=True)
    ).T.reset_index().rename(columns={'index': 'label'})
    rep_test['evaluasi'] = 'holdout_test_20pct'

    rep_oof = pd.DataFrame(
        classification_report(y, best_oof_pred, labels=LABELS, output_dict=True)
    ).T.reset_index().rename(columns={'index': 'label'})
    rep_oof['evaluasi'] = 'cv_5fold_oof'

    pd.concat([rep_test, rep_oof], ignore_index=True).to_csv(
        OUTPUT_DIR / 'classification_report_terbaik.csv', index=False, encoding='utf-8-sig'
    )

    plot_confusion_matrices(
        y_test, best_test_pred, y, best_oof_pred,
        best_name, OUTPUT_DIR / 'confusion_matrix.png',
    )

    # Error analysis dari prediksi 5-fold OOF
    err_df = df_lab[['review_id', 'review_text', 'clean_text', 'sentiment']].copy()
    err_df['prediksi_oof'] = best_oof_pred
    if 'catatan' in df_lab.columns:
        err_df['catatan'] = df_lab['catatan'].fillna('')
    err_df = err_df[err_df['sentiment'] != err_df['prediksi_oof']].reset_index(drop=True)
    err_df.to_csv(OUTPUT_DIR / 'error_analysis.csv', index=False, encoding='utf-8-sig')
    print(f'Total salah prediksi (5-Fold OOF): {len(err_df)} dari {len(df_lab)} ({len(err_df)/len(df_lab)*100:.1f}%)')
    print('Contoh 10 ulasan salah prediksi:')
    for _, row in err_df.head(10).iterrows():
        raw_short = str(row['review_text']).replace('\n', ' ')[:100]
        print(f"  [{row['review_id']}] asli={row['sentiment']:<7} pred={row['prediksi_oof']:<7} | {raw_short}")

    print('\n' + '=' * 68)
    print('4. PREDIKSI SELURUH DATASET BERSIH')
    print('=' * 68)

    best_model = build_models()[best_name]
    best_model.fit(X, y)

    X_all = df_clean[['clean_text', 'review_text']].copy()
    all_preds, all_conf = predict_with_confidence(best_model, X_all)
    df_out = df_clean.copy()
    df_out['model_prediction'] = all_preds
    df_out['confidence'] = all_conf

    # Gunakan label terverifikasi untuk data berlabel, sisanya prediksi model
    manual_map = df_lab.set_index('review_id')['sentiment'].to_dict()
    df_out['sentiment'] = df_out['review_id'].map(manual_map).fillna(df_out['model_prediction'])
    df_out['label_source'] = np.where(df_out['review_id'].isin(manual_map), 'manual', 'model')
    df_out['model_terbaik'] = best_name

    out_path = OUTPUT_DIR / 'dataset_blokmsquare_sentiment.csv'
    df_out.to_csv(out_path, index=False, encoding='utf-8-sig')

    summary = (
        df_out.groupby(['sentiment', 'label_source'])
        .size()
        .unstack(fill_value=0)
        .reindex(LABELS, fill_value=0)
    )
    summary['total'] = summary.sum(axis=1)
    summary['persentase'] = (summary['total'] / len(df_out) * 100).round(2)
    summary.reset_index().to_csv(OUTPUT_DIR / 'distribusi_sentimen.csv', index=False, encoding='utf-8-sig')

    print(f'Dataset sentimen disimpan: {out_path} ({len(df_out)} baris)')
    print('\nDistribusi sentimen seluruh dataset:')
    print(summary.to_string())


if __name__ == '__main__':
    main()
