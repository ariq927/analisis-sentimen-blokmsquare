"""
visualize.py - Membuat grafik ringkasan analisis sentimen & ABSA Blok M Square.

Output (disimpan di folder hasil/):
  - distribusi_sentimen.png  : Distribusi sentimen keseluruhan (bar + donat)
  - perbandingan_model.png   : Perbandingan CV Macro-F1 & Test Macro-F1 antar model
  - sentimen_per_aspek.png   : Stacked bar sentimen per aspek (ABSA) + Net Sentiment
  - top_kata_sentimen.png    : Top 15 kata paling khas pada ulasan Positif vs Negatif

Jalankan setelah sentiment_analysis.py dan topic_modelling.py:
    python visualize.py
"""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'hasil'

COLORS = {
    'positif': '#10b981',
    'netral': '#94a3b8',
    'negatif': '#ef4444',
}

plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8


def plot_sentiment_distribution(df: pd.DataFrame, save_path: Path):
    order = ['positif', 'netral', 'negatif']
    counts = df['sentiment'].value_counts().reindex(order, fill_value=0)
    total = counts.sum()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1.3, 1]})

    # Panel kiri: stacked bar manual vs model per kelas
    src = (
        df.groupby(['sentiment', 'label_source'])
        .size()
        .unstack(fill_value=0)
        .reindex(order, fill_value=0)
    )
    manual_vals = src['manual'] if 'manual' in src.columns else pd.Series(0, index=order)
    model_vals = src['model'] if 'model' in src.columns else pd.Series(0, index=order)

    x = np.arange(len(order))
    bar_colors = [COLORS[c] for c in order]
    ax1.bar(x, manual_vals, width=0.55, color=bar_colors, edgecolor='white', label='Label Terverifikasi (Manual)')
    ax1.bar(
        x, model_vals, bottom=manual_vals, width=0.55,
        color=bar_colors, alpha=0.55, hatch='//', edgecolor='white',
        label='Prediksi Model',
    )
    for i, cls in enumerate(order):
        val = int(counts[cls])
        pct = val / total * 100
        ax1.text(i, val + total * 0.015, f'{val}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold', fontsize=9.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([c.capitalize() for c in order], fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('Jumlah Ulasan')
    ax1.set_ylim(0, counts.max() * 1.18)
    ax1.set_title('Jumlah Ulasan per Sentimen (Manual vs Model)', fontweight='bold', pad=10)
    ax1.grid(axis='y', alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc='upper right')

    # Panel kanan: Donut chart proporsi keseluruhan
    wedges, texts, autotexts = ax2.pie(
        counts.values,
        labels=[c.capitalize() for c in order],
        colors=bar_colors,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.76,
        wedgeprops={'width': 0.44, 'edgecolor': 'white', 'linewidth': 2},
    )
    for t in texts:
        t.set_fontsize(10)
        t.set_fontweight('bold')
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
        at.set_color('white')
    ax2.text(0, 0, f'Total\n{total:,}\nUlasan', ha='center', va='center', fontsize=11, fontweight='bold', color='#1e293b')
    ax2.set_title('Proporsi Sentimen Keseluruhan', fontweight='bold', pad=10)

    fig.suptitle('Distribusi Sentimen Ulasan Google Maps Blok M Square', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_model_comparison(eval_df: pd.DataFrame, save_path: Path):
    df = eval_df.sort_values('cv_macro_f1_mean', ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars_cv = ax.barh(
        y + h / 2, df['cv_macro_f1_mean'], height=h,
        xerr=df['cv_macro_f1_std'], capsize=3,
        color='#2563eb', alpha=0.9, label='5-Fold CV Macro-F1 (± std)',
    )
    bars_test = ax.barh(
        y - h / 2, df['test_macro_f1'], height=h,
        color='#10b981', alpha=0.85, label='Hold-out Test Macro-F1 (20%)',
    )

    for i, b in enumerate(bars_cv):
        w = b.get_width()
        std = df.loc[i, 'cv_macro_f1_std']
        ax.text(w + std + 0.014, b.get_y() + b.get_height() / 2, f'{w:.3f}', va='center', fontsize=8.8, fontweight='bold', color='#1d4ed8')
    for b in bars_test:
        w = b.get_width()
        ax.text(w + 0.014, b.get_y() + b.get_height() / 2, f'{w:.3f}', va='center', fontsize=8.8, fontweight='bold', color='#047857')

    ax.set_yticks(y)
    ax.set_yticklabels(df['model'], fontsize=9.5)
    max_x = max((df['cv_macro_f1_mean'] + df['cv_macro_f1_std']).max(), df['test_macro_f1'].max())
    ax.set_xlim(0, min(1.05, max_x + 0.12))
    ax.set_xlabel('Macro-F1 Score')
    ax.set_title('Perbandingan Performa Model Klasifikasi Sentimen', fontsize=12.5, fontweight='bold', pad=12)
    ax.grid(axis='x', alpha=0.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.14))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_aspect_sentiment(absa_df: pd.DataFrame, save_path: Path):
    # Urutkan dari Net Sentiment tertinggi ke terendah (Umum di bawah)
    main_df = absa_df[absa_df['aspek'] != 'Umum / Lainnya'].sort_values('net_sentiment', ascending=True)
    other_df = absa_df[absa_df['aspek'] == 'Umum / Lainnya']
    df = pd.concat([other_df, main_df], ignore_index=True)

    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11.5, 5.6))

    p_pos = df['pct_positif'].values
    p_net = df['pct_netral'].values
    p_neg = df['pct_negatif'].values

    ax.barh(y, p_pos, color=COLORS['positif'], height=0.6, label='Positif')
    ax.barh(y, p_net, left=p_pos, color=COLORS['netral'], height=0.6, label='Netral')
    ax.barh(y, p_neg, left=p_pos + p_net, color=COLORS['negatif'], height=0.6, label='Negatif')

    for i, row in df.iterrows():
        if row['pct_positif'] >= 7.5:
            ax.text(row['pct_positif'] / 2, i, f"{row['pct_positif']:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
        if row['pct_netral'] >= 7.5:
            ax.text(row['pct_positif'] + row['pct_netral'] / 2, i, f"{row['pct_netral']:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)
        if row['pct_negatif'] >= 7.5:
            ax.text(row['pct_positif'] + row['pct_netral'] + row['pct_negatif'] / 2, i, f"{row['pct_negatif']:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=8.5)

        net_s = row['net_sentiment']
        sign = '+' if net_s >= 0 else ''
        color_net = '#047857' if net_s >= 15 else ('#b91c1c' if net_s < 0 else '#475569')
        ax.text(
            101.5, i,
            f"n={int(row['jumlah_ulasan'])}  |  Net: {sign}{net_s:.1f}%",
            va='center', ha='left', fontsize=9, fontweight='bold', color=color_net,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df['aspek'], fontsize=10, fontweight='bold')
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])
    ax.set_xlabel('Proporsi Sentimen (%)')
    ax.set_title('Aspect-Based Sentiment Analysis (ABSA) — Blok M Square', fontsize=13, fontweight='bold', pad=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.42, -0.11))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_top_words_sentiment(df: pd.DataFrame, save_path: Path, top_n: int = 15):
    """Hitung kata paling khas untuk Positif vs Negatif memakai smoothed log-odds."""
    pos_tokens = Counter(' '.join(df.loc[df['sentiment'] == 'positif', 'clean_text'].astype(str)).split())
    neg_tokens = Counter(' '.join(df.loc[df['sentiment'] == 'negatif', 'clean_text'].astype(str)).split())

    total_pos = sum(pos_tokens.values())
    total_neg = sum(neg_tokens.values())
    vocab = [w for w in set(pos_tokens) | set(neg_tokens) if (pos_tokens[w] + neg_tokens[w]) >= 5]
    alpha = 1.0
    v_size = len(vocab)

    rows = []
    for w in vocab:
        p_pos = (pos_tokens[w] + alpha) / (total_pos + alpha * v_size)
        p_neg = (neg_tokens[w] + alpha) / (total_neg + alpha * v_size)
        log_odds = np.log2(p_pos / p_neg)
        rows.append({
            'word': w,
            'pos_count': pos_tokens[w],
            'neg_count': neg_tokens[w],
            'log_odds': log_odds,
        })
    score_df = pd.DataFrame(rows)

    top_pos = score_df[score_df['pos_count'] >= 5].nlargest(top_n, 'log_odds').iloc[::-1]
    top_neg = score_df[score_df['neg_count'] >= 5].nsmallest(top_n, 'log_odds').iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2))

    # Positif
    ax1.barh(top_pos['word'], top_pos['pos_count'], color=COLORS['positif'], alpha=0.9)
    for i, (_, r) in enumerate(top_pos.iterrows()):
        ax1.text(r['pos_count'] + 1.2, i, f"{int(r['pos_count'])}x", va='center', fontsize=8.8, fontweight='bold', color='#065f46')
    ax1.set_title(f'Top {top_n} Kata Khas Ulasan POSITIF', fontsize=11.5, fontweight='bold', color='#065f46', pad=10)
    ax1.set_xlabel('Frekuensi pada Ulasan Positif')
    ax1.set_xlim(0, top_pos['pos_count'].max() * 1.18)
    ax1.grid(axis='x', alpha=0.25)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Negatif
    ax2.barh(top_neg['word'], top_neg['neg_count'], color=COLORS['negatif'], alpha=0.9)
    for i, (_, r) in enumerate(top_neg.iterrows()):
        ax2.text(r['neg_count'] + 1.2, i, f"{int(r['neg_count'])}x", va='center', fontsize=8.8, fontweight='bold', color='#991b1b')
    ax2.set_title(f'Top {top_n} Kata Khas Ulasan NEGATIF', fontsize=11.5, fontweight='bold', color='#991b1b', pad=10)
    ax2.set_xlabel('Frekuensi pada Ulasan Negatif')
    ax2.set_xlim(0, top_neg['neg_count'].max() * 1.18)
    ax2.grid(axis='x', alpha=0.25)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.suptitle('Kata Kunci Paling Membedakan Sentimen Positif vs Negatif (Smoothed Log-Odds)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    sent_path = OUTPUT_DIR / 'dataset_blokmsquare_sentiment.csv'
    eval_path = OUTPUT_DIR / 'evaluasi_model_sentimen.csv'
    absa_path = OUTPUT_DIR / 'ringkasan_sentimen_per_aspek.csv'

    if not sent_path.exists():
        raise FileNotFoundError(f'File tidak ditemukan: {sent_path}. Jalankan sentiment_analysis.py terlebih dahulu.')

    df_sent = pd.read_csv(sent_path, encoding='utf-8-sig')
    plot_sentiment_distribution(df_sent, OUTPUT_DIR / 'distribusi_sentimen.png')
    print('Disimpan: hasil/distribusi_sentimen.png')

    plot_top_words_sentiment(df_sent, OUTPUT_DIR / 'top_kata_sentimen.png')
    print('Disimpan: hasil/top_kata_sentimen.png')

    if eval_path.exists():
        eval_df = pd.read_csv(eval_path, encoding='utf-8-sig')
        plot_model_comparison(eval_df, OUTPUT_DIR / 'perbandingan_model.png')
        print('Disimpan: hasil/perbandingan_model.png')

    if absa_path.exists():
        absa_df = pd.read_csv(absa_path, encoding='utf-8-sig')
        plot_aspect_sentiment(absa_df, OUTPUT_DIR / 'sentimen_per_aspek.png')
        print('Disimpan: hasil/sentimen_per_aspek.png')


if __name__ == '__main__':
    main()
