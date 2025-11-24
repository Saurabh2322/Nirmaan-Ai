
import pandas as pd
import re
from math import inf

# Component weights (tunable)
ALPHA_K = 0.35
ALPHA_S = 0.55
ALPHA_L = 0.10

# Fuzzy matching config
FUZZY_THRESHOLD = 70  # scale 0-100
FUZZY_WEIGHT = 0.9    # fuzzy match counts as 0.9 of exact match

# Try rapidfuzz for fuzzy matching, else fallback to difflib
try:
    from rapidfuzz import fuzz
    _have_rapidfuzz = True
except Exception:
    import difflib
    _have_rapidfuzz = False

# Try sentence-transformers; if unavailable, use TF-IDF fallback
_have_transformers = False
try:
    from sentence_transformers import SentenceTransformer, util
    _have_transformers = True
    EMBED_MODEL_NAME = 'all-MiniLM-L6-v2'
    _s2_model = None
    def _get_s2_model():
        global _s2_model
        if _s2_model is None:
            _s2_model = SentenceTransformer(EMBED_MODEL_NAME)
        return _s2_model
    def _embed_transformers(texts):
        m = _get_s2_model()
        return m.encode(texts, convert_to_tensor=True)
except Exception:
    _have_transformers = False
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    _tfidf = TfidfVectorizer()

# --- Rubric loader
def load_rubric(rubric_path):
    df = pd.read_excel(rubric_path)
    df = df.rename(columns=lambda c: c.strip())
    if 'keywords' not in df.columns:
        df['keywords'] = ''
    df['keywords_list'] = df['keywords'].fillna('').apply(
        lambda s: [k.strip().lower() for k in str(s).split(',') if k.strip()]
    )
    if 'weight' not in df.columns:
        df['weight'] = 1.0
    return df

# --- Helper: tokenize simple
def _words(text):
    return re.findall(r"\w+", str(text).lower())

# --- Keyword scoring with fuzzy matching
def keyword_score(transcript, keywords_list):
    if not keywords_list:
        return 0.5, []
    t = transcript.lower()
    matched = []
    score_sum = 0.0
    for kw in keywords_list:
        kw_low = kw.lower()
        # exact phrase/word match
        if re.search(r"\b" + re.escape(kw_low) + r"\b", t):
            matched.append(kw)
            score_sum += 1.0
        else:
            # fuzzy match
            try:
                if _have_rapidfuzz:
                    sim = fuzz.partial_ratio(kw_low, t)
                else:
                    # difflib fallback
                    sim = int(100 * difflib.SequenceMatcher(None, kw_low, t).ratio())
                if sim >= FUZZY_THRESHOLD:
                    matched.append(kw + f" (fuzzy:{sim})")
                    score_sum += FUZZY_WEIGHT
            except Exception:
                pass
    final_score = min(1.0, score_sum / max(1.0, len(keywords_list)))
    return float(final_score), matched

# --- Semantic similarity hybrid
def semantic_score(transcript, description):
    try:
        if _have_transformers:
            emb_t = _embed_transformers(transcript)
            emb_d = _embed_transformers(description)
            sim = util.cos_sim(emb_t, emb_d).item()  # [-1,1]
            return float(max(0.0, min(1.0, (sim + 1.0) / 2.0)))
        else:
            vecs = _tfidf.fit_transform([transcript, description])
            sim = cosine_similarity(vecs[0:1], vecs[1:2])[0, 0]  # [0,1]
            return float(max(0.0, min(1.0, sim)))
    except Exception:
        return 0.5

# --- Length score
def length_score(len_words, min_words, max_words):
    if pd.isna(min_words) and pd.isna(max_words):
        return 0.5
    try:
        if not pd.isna(min_words) and not pd.isna(max_words):
            if min_words <= len_words <= max_words:
                return 1.0
            if len_words < min_words:
                return max(0.0, 1 - (min_words - len_words) / max(1, min_words))
            return max(0.0, 1 - (len_words - max_words) / max(1, max_words))
        if not pd.isna(min_words):
            if len_words >= min_words:
                return 1.0
            return max(0.0, 1 - (min_words - len_words) / max(1, min_words))
        if not pd.isna(max_words):
            if len_words <= max_words:
                return 1.0
            return max(0.0, 1 - (len_words - max_words) / max(1, max_words))
    except Exception:
        return 0.5

# --- score single row
def _score_row(transcript, row):
    kw_score, matched = keyword_score(transcript, row['keywords_list'])
    sem_score = semantic_score(transcript, str(row.get('description', '') or ''))
    len_words = len(_words(transcript))
    lscore = length_score(len_words, row.get('min_words', float('nan')), row.get('max_words', float('nan')))
    raw = ALPHA_K * kw_score + ALPHA_S * sem_score + ALPHA_L * lscore
    feedback_parts = []
    if matched:
        feedback_parts.append(f"Keywords found: {', '.join(matched)}")
    else:
        feedback_parts.append("No rubric keywords found.")
    feedback_parts.append(f"Semantic similarity: {sem_score:.2f}")
    if pd.notna(row.get('min_words')) or pd.notna(row.get('max_words')):
        feedback_parts.append(f"Length: {len_words} words (min={row.get('min_words')}, max={row.get('max_words')})")
    feedback = ' | '.join(feedback_parts)
    return {
        'criterion_id': row.get('criterion_id', str(row.name)),
        'description': row.get('description', ''),
        'raw_score': float(raw),
        'score_out_of_100': int(round(raw * 100)),
        'keyword_matches': matched,
        'semantic_similarity': round(sem_score, 2),
        'length_score': round(lscore, 2),
        'feedback': feedback
    }

# --- Public API
def load_rubric_and_score(rubric_path, transcript):
    df = load_rubric(rubric_path)
    results = []
    total_weighted = 0.0
    total_weights = 0.0
    for _, row in df.iterrows():
        res = _score_row(transcript, row)
        w = float(row.get('weight', 1.0) if not pd.isna(row.get('weight', 1.0)) else 1.0)
        total_weighted += w * res['raw_score']
        total_weights += w
        results.append(res)
    overall = 0.0
    if total_weights > 0:
        overall = 100.0 * (total_weighted / total_weights)
    return {
        'words': len(_words(transcript)),
        'overall_score': round(float(overall), 2),
        'criteria': results
    }
