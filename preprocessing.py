"""
preprocessing.py - Preprocessing ulasan Google Maps Blok M Square (Bahasa Indonesia)

Alur per ulasan:
  1. Bersihkan teks per klausa (huruf kecil, buang aksen/URL/angka/simbol/emoji,
     pertahankan batas klausa agar negasi tidak bocor lintas kalimat)
  2. Deteksi bahasa (buang ulasan non-Indonesia: Inggris, non-Latin, kosong)
  3. Rapikan huruf berulang (seruuu -> seru, mantapp -> mantap, banyaak -> banyak)
  4. Normalisasi slang & kata pendek penting (yg -> yang, gak -> tidak, ac dipertahankan)
  5. Buang stopword, TAPI kata negasi (tidak, bukan, belum) dipertahankan
  6. Stemming Sastrawi dengan daftar pengecualian/koreksi (mencegah kesalahan stem
     seperti memuaskan -> muas, diperbaiki -> baik, berasa -> asa, memadai -> pada)
  7. Gabungkan negasi dengan kata bermakna sesudahnya dalam klausa yang sama
     (melewati kata bantu seperti bakal/akan/pernah/terlalu; mis. tidak bakal nyesel -> tidak_sesal)
  8. Anonimisasi user_name menjadi user_id dan tambahkan review_id untuk pelacakan downstream

Jalankan dari folder proyek:
    python preprocessing.py
"""
import hashlib
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

INPUT_PATH = 'data/raw/dataset-blokmsquare_raw.csv'
OUTPUT_PATH = 'data/processed/dataset-blokmsquare_clean.csv'
DROPPED_PATH = 'data/processed/dataset-blokmsquare_dropped.csv'
TEXT_COL = 'review_text'

USE_STEMMING = True
MERGE_NEGATION = True
ANONYMIZE_USER = True

NEGATIONS = {'tidak', 'bukan', 'belum'}
CLAUSE_SEP = '<sep>'

# Kata bantu yang dilewati saat menggabung negasi (mis. "tidak bakal nyesel" -> "tidak_sesal")
AUX_AFTER_NEG = {
    'bakal', 'akan', 'pernah', 'bisa', 'terlalu', 'terlampau', 'perlu',
    'usah', 'sempat', 'jadi',
}

# Frasa non-negatif seperti "bukan cuma", "tidak hanya" (aditif, bukan negasi sentimen)
NON_NEG_MODIFIERS = {'cuma', 'hanya', 'sekadar', 'sekedar'}

# Kata 2 huruf bermakna di domain ulasan mall yang tidak boleh dibuang
SHORT_WHITELIST = {'ac'}


def _map(target, *sources):
    return {s: target for s in sources}


SLANG = {}
SLANG.update(_map(
    'tidak', 'gak', 'ga', 'gk', 'ngga', 'nggak', 'nggk', 'enggak', 'engga',
    'ngak', 'tdk', 'tak', 'gag', 'nda', 'ndak', 'kagak', 'kaga',
))
SLANG.update({
    'gaada': 'tidak ada', 'gada': 'tidak ada', 'gaenak': 'tidak enak',
    'gamau': 'tidak mau', 'gatau': 'tidak tahu', 'gabisa': 'tidak bisa',
    'gabakal': 'tidak bakal', 'gapapa': 'tidak apa', 'gpp': 'tidak apa',
    'gausa': 'tidak usah', 'gausah': 'tidak usah', 'gaboleh': 'tidak boleh',
    'gjls': 'tidak jelas', 'gajelas': 'tidak jelas',
})
SLANG.update(_map('yang', 'yg', 'yng'))
SLANG.update(_map('dengan', 'dg', 'dgn'))
SLANG.update(_map('dari', 'dr', 'dri', 'darri'))
SLANG.update(_map('untuk', 'utk', 'untk', 'unt', 'untum'))
SLANG.update(_map('karena', 'krn', 'karna', 'krna'))
SLANG.update(_map('jadi', 'jd', 'jdi'))
SLANG.update(_map('juga', 'jg', 'jga'))
SLANG.update(_map('tapi', 'tp', 'tpi'))
SLANG.update(_map('kalau', 'klo', 'kalo', 'kl', 'klu'))
SLANG.update(_map('sama', 'sm', 'sma'))
SLANG.update(_map('saya', 'sy'))
SLANG.update(_map('aku', 'ak'))
SLANG.update(_map('sudah', 'udh', 'udah', 'uda', 'sdh', 'dah', 'adh'))
SLANG.update(_map('belum', 'blm', 'blum', 'belom'))
SLANG.update(_map('banget', 'bgt', 'bngt', 'bangt', 'bet', 'beet'))
SLANG.update(_map('banyak', 'bnyk', 'byk', 'byak', 'bnyak', 'banyaak', 'buanyak'))
SLANG.update(_map('makan', 'mkn'))
SLANG.update(_map('makanan', 'mknan', 'makananya'))
SLANG.update(_map('langsung', 'lgs', 'lgsg'))
SLANG.update(_map('bosan', 'bosen'))
SLANG.update(_map('kemarin', 'kmrn', 'kmaren', 'kemaren'))
SLANG.update(_map('sekarang', 'skrg', 'skrng', 'sekrang'))
SLANG.update(_map('tempat', 'tmpt'))
SLANG.update(_map('orang', 'org', 'orng'))
SLANG.update(_map('dalam', 'dlm', 'dalem'))
SLANG.update(_map('sebelum', 'sblm'))
SLANG.update(_map('sebelumnya', 'sblmnya'))
SLANG.update(_map('sebentar', 'sbentar', 'sbntr'))
SLANG.update(_map('sampai', 'smp', 'sampe', 'smpai'))
SLANG.update(_map('terus', 'trs', 'trus'))
SLANG.update(_map('bisa', 'bs'))
SLANG.update(_map('harus', 'hrs'))
SLANG.update(_map('lagi', 'lg', 'lgi'))
SLANG.update(_map('bukan', 'bkn'))
SLANG.update(_map('emang', 'emg'))
SLANG.update(_map('paling', 'plg'))
SLANG.update(_map('pengen', 'pgn', 'pingin'))
SLANG.update(_map('habis', 'abis'))
SLANG.update(_map('teman', 'tmn', 'tmen', 'temen'))
SLANG.update(_map('keluarga', 'kluarga', 'klrg'))
SLANG.update(_map('jangan', 'jgn'))
SLANG.update(_map('coba', 'cobain', 'nyobain', 'nyoba'))
SLANG.update(_map('cari', 'nyari', 'nyariin'))
SLANG.update(_map('mantap', 'mantab', 'mantep', 'mantul', 'mntp', 'mantabz'))
SLANG.update(_map('bagus', 'bgus', 'bgs'))
SLANG.update(_map('enak', 'enk', 'enaak'))
SLANG.update(_map('ramai', 'rame', 'rameh', 'ruame', 'rme', 'rmai', 'keramean', 'eame'))
SLANG.update(_map('murah', 'murmer'))
SLANG.update(_map('keren', 'kece'))
SLANG.update(_map('oke', 'ok', 'okey', 'oks'))
SLANG.update(_map('terimakasih', 'makasih', 'makasi', 'thanks', 'thank', 'tks'))
SLANG.update(_map(
    'rekomendasi', 'recommended', 'recommend', 'recomended', 'recomend',
    'rekomended', 'rekomen',
))
SLANG.update(_map('foto', 'photo', 'poto'))
SLANG.update(_map('photobooth', 'fotobox', 'photobox', 'fotobooth', 'photoboth', 'fotoboothnya'))
SLANG.update(_map('toilet', 'wc'))
SLANG.update(_map('masjid', 'mesjid'))
SLANG.update(_map('restoran', 'resto'))
SLANG.update(_map('sepadan', 'worth'))
SLANG.update(_map('mencari', 'hunting'))
SLANG.update(_map('tukang parkir', 'jukir'))
SLANG.update(_map('rokok', 'ngerokok'))
SLANG.update(_map('satpam', 'security', 'securitynya'))
SLANG.update(_map('seperti', 'kayak', 'kyk', 'kek'))
SLANG.update(_map('staf', 'staff'))
SLANG.update(_map('mall', 'mal'))
SLANG.update(_map('dekat', 'deket', 'dkt'))
SLANG.update(_map('asli', 'aseli'))
SLANG.update(_map('menyesal', 'nyesel', 'nyesal'))
SLANG.update(_map('kecewa', 'kecewe'))
SLANG.update(_map('sumpek', 'sumpeek'))
SLANG.update(_map('helm', 'helem'))
SLANG.update(_map('nongkrong', 'nongki'))
SLANG.update(_map('bilang', 'bilng', 'blng'))
SLANG.update(_map('lebih', 'lbh'))
SLANG.update(_map('tetap', 'ttp'))
SLANG.update(_map('padahal', 'pdahal', 'pdhl'))
SLANG.update(_map('sedangkan', 'sdgkan', 'sdngkan'))
SLANG.update(_map('kuliner', 'kuliiner', 'kulineh'))
SLANG.update(_map('belanja', 'shooping', 'shopping'))
SLANG.update(_map('lapar', 'laper'))
SLANG.update(_map('capek', 'cape'))
SLANG.update(_map('benar', 'bener'))
SLANG.update(_map('datang', 'dateng'))
SLANG.update(_map('sempat', 'sempet'))
SLANG.update(_map('dapat', 'dapet'))
SLANG.update(_map('tahu', 'tau'))
SLANG.update(_map('pakai', 'pake'))
SLANG.update(_map('cepat', 'cepet'))
SLANG.update(_map('sedikit', 'dikit'))
SLANG.update(_map('nanti', 'nnti'))
SLANG.update(_map('lumayan', 'lumayam'))
SLANG.update(_map('pilihan', 'piliha'))
SLANG.update(_map('suasana', 'suasanan'))
SLANG.update(_map('cuma', 'cuman'))
SLANG.update(_map('tolong', 'plis', 'please'))
SLANG.update(_map('transjakarta', 'tj'))
SLANG.update(_map('perbaiki', 'perbaikin', 'dibenerin', 'benerin'))
SLANG.update(_map('suka', 'sukak', 'demen'))
SLANG.update(_map('biasa', 'b aja'))

EN_TO_ID = {}
EN_TO_ID.update(_map('bagus', 'good', 'nice', 'great', 'amazing', 'awesome', 'perfect', 'excellent'))
EN_TO_ID.update(_map('terbaik', 'best'))
EN_TO_ID.update(_map('keren', 'cool'))
EN_TO_ID.update(_map('seru', 'fun'))
EN_TO_ID.update(_map('suka', 'love'))
EN_TO_ID.update(_map('buruk', 'bad', 'worst'))
EN_TO_ID.update(_map('murah', 'cheap'))
EN_TO_ID.update(_map('bersih', 'clean'))
EN_TO_ID.update(_map('kotor', 'dirty'))
EN_TO_ID.update(_map('padat', 'crowded'))
SLANG.update(EN_TO_ID)

ENGLISH_FUNC_WORDS = {
    'the', 'and', 'for', 'with', 'this', 'that', 'these', 'those', 'you', 'your', 'yours',
    'are', 'was', 'were', 'is', 'it', 'its', 'of', 'in', 'on', 'at', 'to', 'from', 'here',
    'there', 'their', 'them', 'they', 'we', 'our', 'my', 'me', 'his', 'her', 'she', 'he',
    'very', 'too', 'so', 'but', 'not', 'can', 'could', 'would', 'should', 'will', 'have',
    'has', 'had', 'does', 'did', 'don', 'doesn', 'didn', 'been', 'being', 'an', 'or', 'if',
    'because', 'about', 'into', 'than', 'then', 'when', 'where', 'what', 'which', 'who',
    'while', 'during', 'across', 'around', 'through', 'without', 'within', 'between',
    'especially', 'really', 'just', 'also', 'only', 'even', 'still', 'always', 'never',
    'often', 'usually', 'however', 'therefore', 'although', 'though', 'rather', 'enough',
    'plenty', 'lots', 'lot', 'many', 'much', 'more', 'most', 'some', 'any', 'all', 'every',
    'other', 'another', 'such', 'few', 'both', 'whatever',
}

ENGLISH_CONTENT_WORDS = {
    'place', 'places', 'food', 'foods', 'prices', 'price', 'shop', 'shops', 'shopping',
    'store', 'stores', 'like', 'yes', 'visit', 'visiting', 'find', 'found', 'one', 'people',
    'street', 'market', 'old', 'big', 'small', 'parking', 'delicious', 'tasty', 'recommended',
    'atmosphere', 'vibes', 'friendly', 'service', 'better', 'overrated', 'pricey', 'look',
    'looks', 'looking', 'buy', 'eat', 'eating', 'go', 'going', 'come', 'came', 'get', 'got',
    'getting', 'out', 'hang', 'enjoy', 'stay', 'staying', 'spend', 'explore', 'exploring',
    'walking', 'want', 'wanted', 'know', 'think', 'thought', 'bother', 'curious', 'trust',
    'home', 'weekend', 'evening', 'morning', 'hours', 'nearby', 'near', 'unique', 'corners',
    'interesting', 'lighting', 'variety', 'options', 'convenient', 'lively', 'modern',
    'deluxe', 'choice', 'neighborhood', 'true', 'branch', 'cup', 'coffee', 'melting', 'pot',
    'culture', 'nostalgia', 'artistic', 'discovery', 'collectors', 'heaven', 'garments',
    'beautiful', 'purchase', 'able', 'real', 'time', 'train', 'well', 'slum',
}

ENGLISH_WORDS = set(EN_TO_ID) | ENGLISH_FUNC_WORDS | ENGLISH_CONTENT_WORDS

CUSTOM_STOPWORDS = {
    'nya', 'ya', 'yaa', 'yah', 'sih', 'deh', 'dong', 'nih', 'tuh', 'lah', 'loh', 'lho', 'kok',
    'kan', 'mah', 'nah', 'euy', 'woi', 'wah', 'aja', 'ajah', 'doang', 'pun', 'mulu',
    'aku', 'gue', 'gw', 'gua', 'lu', 'lo', 'kamu', 'kita', 'saya', 'kami', 'dia', 'kalian',
    'mereka', 'anda',
    'sini', 'kesini', 'disini', 'situ', 'disitu', 'sana', 'kesana', 'disana',
    'gitu', 'gini', 'begini', 'seperti', 'pas', 'sama', 'buat', 'bikin', 'mau', 'tapi', 'kalau',
    'karena', 'jadi', 'sudah', 'juga', 'dengan', 'untuk', 'yang', 'ini', 'itu', 'ada', 'di', 'ke',
    'dll', 'dsb', 'dkk', 'etc', 'gimana', 'gmn', 'merupakan', 'rupanya',
}

INTENSIFIERS = {'sangat', 'sekali', 'banget', 'amat', 'begitu', 'pol'}

DOMAIN_STOPWORDS = {'blok', 'square', 'blokm', 'bms'}

stopwords_id = set(StopWordRemoverFactory().get_stop_words())
ALL_STOPWORDS = (stopwords_id | CUSTOM_STOPWORDS | INTENSIFIERS | DOMAIN_STOPWORDS) - NEGATIONS

PROTECT = {
    'mall', 'full', 'well', 'will', 'still', 'small', 'call', 'hall', 'tall', 'fall', 'all',
    'ill', 'too', 'see', 'bee', 'fee', 'zoo', 'free', 'coffee', 'class', 'boss', 'pass', 'miss',
    'less', 'guess', 'press', 'access', 'business', 'cross', 'stress', 'add', 'odd', 'off',
    'egg', 'feel', 'need', 'keep', 'week', 'look', 'book', 'pool', 'cool', 'door', 'room', 'soon',
    'food', 'good', 'weekend', 'weekday', 'weekdays', 'photobooth', 'booth', 'foodcourt',
    'street', 'rooftop', 'outdoor', 'indoor', 'meeting', 'google', 'cookie', 'bazaar',
    'perbelanjaan', 'kendaraan', 'saat', 'maaf', 'pengelolaan', 'penataan', 'kerjaan',
}

# Pengecualian stemming untuk memperbaiki hasil Sastrawi yang merusak makna atau sentimen
STEM_EXCEPTIONS = {
    'memuaskan': 'puas',
    'berbagai': 'berbagai',
    'berasa': 'rasa',
    'sepadan': 'sepadan',
    'diperbaiki': 'perbaiki',
    'perbaiki': 'perbaiki',
    'perbaikan': 'perbaiki',
    'memperbaiki': 'perbaiki',
    'memadai': 'memadai',
    'terawat': 'rawat',
    'melawai': 'melawai',
    'cinema': 'cinema',
    'helm': 'helm',
    'pengen': 'ingin',
    'sekedar': 'sekadar',
    'sekadar': 'sekadar',
    'eksis': 'eksis',
    'pengunjung': 'pengunjung',
    'kajian': 'kajian',
    'penang': 'penang',
    'terbaik': 'terbaik',
    'beragam': 'beragam',
    'perbelanjaan': 'belanja',
    'kebersihan': 'bersih',
    'pelayanan': 'layan',
    'keamanan': 'aman',
    'kenyamanan': 'nyaman',
    'keramaian': 'ramai',
    'parkiran': 'parkir',
    'parkirnya': 'parkir',
    'parkirannya': 'parkir',
    'sebelumnya': 'sebelumnya',
    'sebelum': 'sebelum',
    'setidaknya': 'setidaknya',
}

LAUGH = re.compile(
    r'^(?:[wk]{4,}|(?:wk)+k*w*n*|a*(?:h+a+){2,}h*|e*(?:h+e+){2,}h*|'
    r'(?:h+i+){2,}h*|(?:h+u+){2,}h*|(?:x+i+){2,}x*|lol|lmao)$'
)

stemmer = StemmerFactory().create_stemmer()


@lru_cache(maxsize=None)
def stem_word(word):
    if word in STEM_EXCEPTIONS:
        return STEM_EXCEPTIONS[word]
    return stemmer.stem(word)


def anonymize_user(name):
    if not isinstance(name, str) or not name.strip():
        return 'usr_anon'
    digest = hashlib.sha256(name.strip().encode('utf-8')).hexdigest()[:8]
    return f'usr_{digest}'


def is_mostly_latin(text):
    """False kalau teks bukan huruf Latin (Korea, Jepang, Mandarin, Arab, ...)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    latin = sum('LATIN' in unicodedata.name(c, '') for c in letters)
    return latin / len(letters) >= 0.5


def tokenize_with_clauses(text):
    """Tokenisasi sambil menyisipkan penanda batas klausa (<SEP>) agar negasi tidak bocor."""
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    # Normalisasi frasa khusus 2 kata sebelum split
    text = re.sub(r'\bb\s+aja\b', ' biasa ', text)
    # Ganti pemisah kalimat/klausa dengan sentinel
    text = re.sub(r'[.!?;,\n\r]+', f' {CLAUSE_SEP} ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s<>]', ' ', text)
    tokens = []
    for raw in text.split():
        if raw == CLAUSE_SEP or raw == '<sep>':
            if tokens and tokens[-1] != CLAUSE_SEP:
                tokens.append(CLAUSE_SEP)
        else:
            cleaned = re.sub(r'[^a-z]', '', raw)
            if cleaned:
                tokens.append(cleaned)
    return tokens


def tokenize(text):
    """Tokenisasi tanpa sentinel klausa (kompatibilitas utilitas)."""
    return [t for t in tokenize_with_clauses(text) if t != CLAUSE_SEP]


def normalize_token(word):
    if word == CLAUSE_SEP:
        return word
    word = re.sub(r'(.)\1{2,}', r'\1', word)
    if len(word) >= 3 and word[-1] == word[-2] and word not in PROTECT:
        word = word[:-1]
    return word


def detect_lang(tokens):
    words = [t for t in tokens if t != CLAUSE_SEP]
    if not words:
        return 'empty'
    hits = [t for t in words if t in ENGLISH_WORDS]
    func_hits = [t for t in words if t in ENGLISH_FUNC_WORDS]
    ratio = len(hits) / len(words)
    if len(words) <= 3 and hits and all(t in EN_TO_ID for t in hits):
        return 'id'
    if ratio >= 0.5:
        return 'en'
    if len(func_hits) >= 3 and ratio >= 0.35:
        return 'en'
    return 'id'


def apply_slang(tokens):
    out = []
    for w in tokens:
        if w == CLAUSE_SEP:
            out.append(w)
            continue
        if LAUGH.match(w):
            continue
        out.extend(SLANG.get(w, w).split())
    return out


def keep(word, before_neg=False):
    if word == CLAUSE_SEP:
        return True
    if word in NEGATIONS or word in SHORT_WHITELIST:
        return True
    if before_neg and (word in AUX_AFTER_NEG or word in NON_NEG_MODIFIERS):
        return True
    return word not in ALL_STOPWORDS and len(word) > 2


def merge_negation(tokens):
    """
    Gabungkan negasi dengan kata bermakna sesudahnya dalam klausa yang sama.
    - Melewati kata bantu (bakal/akan/pernah/bisa/usah/terlalu):
      ['tidak', 'bakal', 'sesal'] -> ['tidak_sesal']
    - Frasa aditif ('bukan cuma', 'tidak hanya', 'bukan sekadar') tidak membalik sentimen:
      ['bukan', 'cuma', 'belanja'] -> ['belanja']
    - Berhenti pada batas klausa (<SEP>).
    """
    out, i = [], 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == CLAUSE_SEP:
            i += 1
            continue
        if tok in NEGATIONS:
            j = i + 1
            # Jika diikuti pengubah aditif (bukan cuma / tidak hanya / bukan sekadar), lewati frasa negasinya
            if j < n and tokens[j] in NON_NEG_MODIFIERS:
                i = j + 1
                continue
            # Lewati kata bantu di dalam klausa yang sama
            skipped = []
            while j < n and tokens[j] in AUX_AFTER_NEG:
                skipped.append(tokens[j])
                j += 1
            if j < n and tokens[j] != CLAUSE_SEP and tokens[j] not in NEGATIONS:
                out.append(f'{tok}_{tokens[j]}')
                i = j + 1
            elif skipped:
                out.append(f'{tok}_{skipped[0]}')
                i = i + 1 + len(skipped)
            else:
                out.append(tok)
                i += 1
        else:
            out.append(tok)
            i += 1
    return out


def clean_tokens(tokens):
    tokens = [w for w in apply_slang(tokens) if keep(w, before_neg=True)]
    if USE_STEMMING:
        tokens = [
            w if (w == CLAUSE_SEP or w in NEGATIONS or w in SHORT_WHITELIST
                  or w in AUX_AFTER_NEG or w in NON_NEG_MODIFIERS
                  or w in ENGLISH_WORDS)
            else stem_word(w)
            for w in tokens
        ]
        tokens = [w for w in apply_slang(tokens) if keep(w, before_neg=True)]
    # Hapus duplikat berurutan (tidak menghapus CLAUSE_SEP ganda)
    dedup = []
    for w in tokens:
        if not dedup or w != dedup[-1]:
            dedup.append(w)
    if MERGE_NEGATION:
        dedup = merge_negation(dedup)
    else:
        dedup = [w for w in dedup if w != CLAUSE_SEP]
    # Buang token stopword sementara (seperti hanya/bisa/akan/terlalu yang berdiri sendiri)
    final = []
    for w in dedup:
        if w == CLAUSE_SEP:
            continue
        if '_' not in w and not keep(w, before_neg=False):
            continue
        if not final or w != final[-1]:
            final.append(w)
    return final


def preprocess(text):
    """Return (lang, clean_text). lang: id / en / other / empty."""
    if not isinstance(text, str) or not text.strip():
        return 'empty', ''
    latin = is_mostly_latin(text)
    if latin is None:
        return 'empty', ''
    if not latin:
        return 'other', ''
    tokens = [normalize_token(w) for w in tokenize_with_clauses(text)]
    words_only = [t for t in tokens if t != CLAUSE_SEP]
    if not words_only:
        return 'empty', ''
    lang = detect_lang(tokens)
    if lang != 'id':
        return lang, ''
    return 'id', ' '.join(clean_tokens(tokens))


def main():
    print('1. Memuat dataset mentah...')
    df = pd.read_csv(INPUT_PATH, encoding='utf-8-sig')
    df = df.drop(columns=['clean_text', 'lang', 'review_id', 'user_id'], errors='ignore')
    df = df.dropna(subset=[TEXT_COL]).reset_index(drop=True)
    print(f'   Total ulasan: {len(df)}')

    if ANONYMIZE_USER and 'user_name' in df.columns:
        df['user_id'] = df['user_name'].apply(anonymize_user)
        df = df.drop(columns=['user_name'])

    print('\n2. Preprocessing (stemming dengan pengecualian & negasi per klausa)...')
    results = [preprocess(t) for t in df[TEXT_COL].astype(str)]
    df['lang'] = [r[0] for r in results]
    df['clean_text'] = [r[1] for r in results]

    is_valid = (df['lang'] == 'id') & (df['clean_text'].str.strip() != '')
    df_clean = df[is_valid].reset_index(drop=True)
    df_clean.insert(0, 'review_id', [f'rev_{i + 1:04d}' for i in range(len(df_clean))])

    df_drop = df[~is_valid].copy().reset_index(drop=True)
    df_drop['alasan'] = df_drop['lang'].map({
        'en': 'bahasa Inggris', 'other': 'bukan huruf Latin', 'empty': 'kosong',
    }).fillna('kosong setelah dibersihkan')

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_clean.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    df_drop.to_csv(DROPPED_PATH, index=False, encoding='utf-8-sig')

    print(f'\n3. Selesai. Disimpan: {OUTPUT_PATH} ({len(df_clean)} baris)')
    print(f'   Dibuang: {len(df_drop)} baris (lihat {DROPPED_PATH})')
    print(df_drop['alasan'].value_counts().to_string())

    print('\n--- Contoh hasil ---')
    for i in range(min(10, len(df_clean))):
        print(f"[{i + 1}] ASLI   : {df_clean[TEXT_COL].iloc[i]}")
        print(f"    BERSIH : {df_clean['clean_text'].iloc[i]}\n")

    print('--- 40 kata paling sering ---')
    counts = Counter(' '.join(df_clean['clean_text']).split())
    print(', '.join(f'{w}({c})' for w, c in counts.most_common(40)))


if __name__ == '__main__':
    main()
