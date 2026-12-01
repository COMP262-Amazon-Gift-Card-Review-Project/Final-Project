# -*- coding: utf-8 -*-
"""
COMP 262 - NLP Group Project - Phase 2
Group 5 | Amazon Gift Cards reviews (full category file, balanced subset)
"""

import os
import re
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from scipy.sparse import hstack, csr_matrix
from sentence_transformers import SentenceTransformer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

warnings.filterwarnings("ignore")
for res, pkg in [('corpora/stopwords', 'stopwords'), ('corpora/wordnet', 'wordnet'), ('corpora/omw-1.4', 'omw-1.4')]:
    try:
        nltk.data.find(res)
    except LookupError:
        nltk.download(pkg, quiet=True)

OUT_DIR = "output_plots"
os.makedirs(OUT_DIR, exist_ok=True)
LABELS = ['Negative', 'Neutral', 'Positive']
SEED = 42


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# 1. Full data + exploration
# ---------------------------------------------------------------------------
# full Gift Cards file (147k reviews), not the 5-core (only 33 negatives)
# https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Gift_Cards.json.gz
section("1. DATA EXPLORATION (full Gift Cards file)")
DATA_PATH = "data_full/Gift_Cards.json.gz"
DATA_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Gift_Cards.json.gz"
if not os.path.exists(DATA_PATH):   # not in git (11 MB), fetch once
    import urllib.request
    os.makedirs("data_full", exist_ok=True)
    print(f"Downloading {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
raw = pd.read_json(DATA_PATH, lines=True)
print(f"Reviews loaded: {len(raw)}")
print(f"Columns: {list(raw.columns)}")

print("\nMissing values:")
print(raw[['reviewText', 'summary', 'overall']].isna().sum().to_string())

print("\nRating distribution:")
print(raw['overall'].value_counts().sort_index().to_string())

raw['sentiment'] = raw['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral',
                                       2: 'Negative', 1: 'Negative'})
raw['word_len'] = raw['reviewText'].fillna('').str.split().str.len()
print("\nSentiment labels (1-2 Neg / 3 Neu / 4-5 Pos):")
print(raw['sentiment'].value_counts().to_string())
print("\nMedian review length (words) per class:")
print(raw.groupby('sentiment')['word_len'].median().to_string())

# ---------------------------------------------------------------------------
# 2. Pre-processing on full data
# ---------------------------------------------------------------------------
section("2. PRE-PROCESSING")

# 2a. missing text
raw['clean_text'] = (raw['summary'].fillna('') + ' ' + raw['reviewText'].fillna('')).str.strip()
no_text = raw['clean_text'] == ''
print(f"[missing] {raw['reviewText'].isna().sum()} empty reviewText -> filled from summary (merged field)")
print(f"[missing] no text at all: {no_text.sum()} -> drop")

# 2b. duplicates
exact_dup = raw.duplicated(subset=['reviewerID', 'asin', 'reviewText'])
copy_paste = raw.duplicated(subset=['reviewerID', 'reviewText']) & raw['reviewText'].notna()
generic_dup = raw['reviewText'].duplicated() & raw['reviewText'].notna() & ~copy_paste
print("\n[duplicates]")
print(f"  exact (same reviewer + product + text) : {exact_dup.sum():>6}  -> drop")
print(f"  same reviewer, same text, other product: {copy_paste.sum() - exact_dup.sum():>6}  -> drop (same text in train & test = leakage)")
print(f"  same text, different reviewers         : {generic_dup.sum():>6}  -> keep (short generic text e.g. 'Great gift', genuine)")

clean = raw[~copy_paste & ~exact_dup & ~no_text].copy()
print(f"\nAfter cleaning: {len(clean)} reviews")
print(clean['sentiment'].value_counts().to_string())

# ---------------------------------------------------------------------------
# 2c. Balanced subset (11a)
# ---------------------------------------------------------------------------
# all neutrals (smallest class) + same number of negatives and positives
# sampled in proportion to star rating inside each class (1 vs 2, 4 vs 5)
section("2c. BALANCED SUBSET")
N_PER_CLASS = clean['sentiment'].value_counts().min()
parts = []
for label, g in clean.groupby('sentiment'):
    parts.append(g.groupby('overall', group_keys=False)
                  .apply(lambda s: s.sample(n=round(N_PER_CLASS * len(s) / len(g)), random_state=SEED)))
df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"Per class: {N_PER_CLASS} (all neutrals) | subset size: {len(df)} (>= 2000 required)")
print(df.groupby(['sentiment', 'overall']).size().to_string())

# natural class shares, used later to report real-world performance
NATURAL_SHARE = clean['sentiment'].value_counts(normalize=True)
print("\nNatural class shares (for re-weighted evaluation):", NATURAL_SHARE.round(4).to_dict())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
raw['overall'].value_counts().sort_index().plot(kind='bar', ax=axes[0], color='#4C72B0')
axes[0].set_title('Full data: rating distribution'); axes[0].set_xlabel('Stars')
df['overall'].value_counts().sort_index().plot(kind='bar', ax=axes[1], color='#DD8452')
axes[1].set_title('Balanced subset: rating distribution'); axes[1].set_xlabel('Stars')
df['word_len'].clip(upper=200).plot(kind='hist', bins=40, ax=axes[2], color='#55A868')
axes[2].set_title('Subset review length (clipped at 200)'); axes[2].set_xlabel('Words')
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase2_exploration.png", dpi=120); plt.close()

# 2d. outliers (subset)
q1, q3 = df['word_len'].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
print("\n[outliers]")
print(f"  rating outside 1-5          : {(~df['overall'].between(1, 5)).sum()}")
print(f"  length > IQR fence ({upper:.0f} words): {(df['word_len'] > upper).sum()} reviews (max {df['word_len'].max()})")
print("    -> keep: long reviews are mostly complaints (neg median length ~3x pos)")
print("    -> sublinear TF-IDF + length-normalised embeddings limit their weight")
print(f"  0-word reviewText           : {(df['word_len'] == 0).sum()} -> keep, summary still has text")

# 2e. text normalisation
lemmatizer = WordNetLemmatizer()
NEGATIONS = {'not', 'no', 'nor', 'never', 'neither', 'hardly', 'barely'}
stop_words = set(stopwords.words('english')) - NEGATIONS


def normalize_text(text):
    text = str(text).lower()                                   # case folding
    text = re.sub(r'http\S+|www\.\S+|<[^>]+>', ' ', text)      # urls / html
    text = re.sub(r'[^a-z\s]', ' ', text)                      # digits, punctuation
    return ' '.join(lemmatizer.lemmatize(w) for w in text.split()
                    if w not in stop_words and len(w) > 1)     # stopwords (keep negations), lemma


df['norm_text'] = df['clean_text'].apply(normalize_text)
print("\n[normalisation] lowercase | strip urls/html/punct/digits | stopwords except negations | lemmatize")
print("  why: merge case variants, remove noise, keep 'not good' != 'good', shrink vocab")
print("  lexicon models get RAW text (they use caps, '!' and 'very' as signals)")
ex = df[df['sentiment'] == 'Negative'].iloc[0]
print("  RAW :", ex['clean_text'][:100])
print("  NORM:", ex['norm_text'][:100])

# ---------------------------------------------------------------------------
# 3. Representation: TF-IDF (+ sentence embeddings for LR)
# ---------------------------------------------------------------------------
# tf-idf: downweights card/gift/amazon, bigrams keep "not work"
# embeddings: similar meaning -> similar vector ("rip off" ~ "scam")
# MNB needs non-negative counts -> tf-idf only
section("3. TEXT REPRESENTATION")
print("TF-IDF (uni+bigrams, 5000 features), both models:\n"
      "  downweights words in every review (card, gift, amazon), bigrams keep negations ('not work')")
print("Sentence embeddings (all-MiniLM-L6-v2, 384 dims, local), Logistic Regression only:\n"
      "  pretrained meaning vectors, so unseen complaint wording ('rip off', 'scam') still lands\n"
      "  near known negatives; MNB can't use them (needs non-negative counts)")


def make_tfidf():
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


encoder = SentenceTransformer('all-MiniLM-L6-v2')
EMB = encoder.encode(df['clean_text'].tolist(), batch_size=64, show_progress_bar=False)   # row i = df.index i
print(f"Embeddings: {EMB.shape}  (no fitting on labels -> no leakage)")


def with_emb(X_tfidf, idx):
    return hstack([X_tfidf, csr_matrix(EMB[np.asarray(idx)])]).tocsr()


# ---------------------------------------------------------------------------
# 4. 70/30 split, stratified on rating
# ---------------------------------------------------------------------------
section("4. 70/30 SPLIT - STRATIFIED ON 'overall'")
X_train, X_test, y_train, y_test, r_train, r_test = train_test_split(
    df['norm_text'], df['sentiment'], df['overall'],
    test_size=0.30, random_state=SEED, stratify=df['overall'])
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(pd.DataFrame({'train %': r_train.value_counts(normalize=True).sort_index().mul(100).round(2),
                    'test %': r_test.value_counts(normalize=True).sort_index().mul(100).round(2)}).to_string())

tfidf = make_tfidf()
X_train_vec = tfidf.fit_transform(X_train)   # fit on train only
X_test_vec = tfidf.transform(X_test)
features = {   # (train, test) per model
    'Logistic Regression': (with_emb(X_train_vec, X_train.index), with_emb(X_test_vec, X_test.index)),
    'Multinomial Naive Bayes': (X_train_vec, X_test_vec),
}

# ---------------------------------------------------------------------------
# 5. Training + tuning (5-fold CV, macro F1)
# ---------------------------------------------------------------------------
section("5. TRAINING + TUNING (GridSearchCV, 5-fold, macro-F1)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
grids = {
    'Logistic Regression': (LogisticRegression(max_iter=3000, random_state=SEED),
                            {'C': [0.1, 1, 10], 'class_weight': [None, 'balanced']}),
    'Multinomial Naive Bayes': (MultinomialNB(),
                                {'alpha': [0.01, 0.1, 0.5, 1.0], 'fit_prior': [True, False]}),
}
best_models, best_params = {}, {}
for name, (est, grid) in grids.items():
    Xtr, _ = features[name]
    gs = GridSearchCV(est, grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(Xtr, y_train)
    best_models[name], best_params[name] = gs.best_estimator_, gs.best_params_
    tr_pred = gs.best_estimator_.predict(Xtr)
    print(f"\n{name}")
    print(f"  grid           : {grid}")
    print(f"  best params    : {gs.best_params_}")
    print(f"  CV macro-F1    : {gs.best_score_:.4f}")
    print(f"  train accuracy : {accuracy_score(y_train, tr_pred):.4f}")
    print(f"  train macro-F1 : {precision_recall_fscore_support(y_train, tr_pred, average='macro', zero_division=0)[2]:.4f}")

# ---------------------------------------------------------------------------
# 6. Testing on 30%
# ---------------------------------------------------------------------------
# re-weighted scores: each test review weighted so classes match natural shares (~92% pos)
def natural_weights(y):
    test_share = y.value_counts(normalize=True)
    return y.map(NATURAL_SHARE / test_share).values


def scores(y_true, preds, weights=None):
    acc = accuracy_score(y_true, preds, sample_weight=weights)
    _, rm, f1m, _ = precision_recall_fscore_support(y_true, preds, labels=LABELS, average='macro',
                                                    sample_weight=weights, zero_division=0)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, labels=LABELS, average='weighted',
                                                  sample_weight=weights, zero_division=0)
    return {'Accuracy': acc, 'W-Precision': p, 'W-Recall': r, 'W-F1': f1, 'Macro-Recall': rm, 'Macro-F1': f1m}


summary_rows, natural_rows = [], []
for name, model in best_models.items():
    section(f"6. TEST RESULTS - {name}")
    preds = model.predict(features[name][1])
    print(classification_report(y_test, preds, labels=LABELS, digits=4, zero_division=0))
    cm = confusion_matrix(y_test, preds, labels=LABELS)
    print("Confusion matrix (rows=true, cols=pred) [Neg, Neu, Pos]:\n", cm)
    summary_rows.append({'Model': name, **scores(y_test, preds)})
    natural_rows.append({'Model': name, **scores(y_test, preds, natural_weights(y_test))})

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap='Blues')
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha='center', va='center')
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(name)
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase2_cm_{name.split()[0].lower()}.png", dpi=120); plt.close()

section("6b. TEST SUMMARY (balanced test set)")
print(pd.DataFrame(summary_rows).round(4).to_string(index=False))
section("6c. SAME PREDICTIONS RE-WEIGHTED TO NATURAL CLASS MIX (~92% positive)")
print(pd.DataFrame(natural_rows).round(4).to_string(index=False))
print("\nRecall is unchanged by re-weighting; precision on Negative/Neutral drops because\n"
      "positives vastly outnumber them in real data, so a few misread positives weigh more.")

# ---------------------------------------------------------------------------
# 7. Lexicon vs ML on the same test reviews (14)
# ---------------------------------------------------------------------------
# same 30% test set for all four models
# lexicons: raw text (no training) | ML: models from section 5, trained on the 70%
section("7. LEXICON vs ML - SAME TEST REVIEWS")
test_df = df.loc[X_test.index]
print(f"Common test set: {len(test_df)} reviews | ML training rows in it: "
      f"{len(set(X_train.index) & set(test_df.index))}")

sia = SentimentIntensityAnalyzer()


def pred_vader(t):
    s = sia.polarity_scores(str(t))['compound']
    return 'Positive' if s >= 0.05 else ('Negative' if s <= -0.05 else 'Neutral')


def pred_textblob(t):
    s = TextBlob(str(t)).sentiment.polarity
    return 'Positive' if s > 0.05 else ('Negative' if s < -0.05 else 'Neutral')


rows = []
for name, preds in [('VADER (Lexicon)', test_df['clean_text'].apply(pred_vader)),
                    ('TextBlob (Lexicon)', test_df['clean_text'].apply(pred_textblob)),
                    ('Logistic Regression (ML)', best_models['Logistic Regression'].predict(features['Logistic Regression'][1])),
                    ('Naive Bayes (ML)', best_models['Multinomial Naive Bayes'].predict(features['Multinomial Naive Bayes'][1]))]:
    rcl = precision_recall_fscore_support(y_test, preds, labels=LABELS, zero_division=0)[1]
    rows.append({'Model': name, **scores(y_test, preds), 'Neg recall': rcl[0], 'Neu recall': rcl[1]})
comp_df = pd.DataFrame(rows).round(4)
print(comp_df.to_string(index=False))
comp_df.to_csv(f"{OUT_DIR}/phase2_lexicon_vs_ml.csv", index=False)

# ---------------------------------------------------------------------------
# 8. Rating enhancement from review text
# ---------------------------------------------------------------------------
# text -> VADER compound c ---+
#                             +--> r' = clip(r + a*c, 1, 5)
# star rating r --------------+
#
# for each review i:
#     c_i  = vader_compound(summary_i + text_i)
#     r'_i = clip(r_i + ALPHA * c_i, 1, 5)
# feed r' to recommender instead of r
# run on all cleaned reviews (real rating distribution, not the balanced subset)
section("8. RATING ENHANCEMENT  r' = clip(r + 0.5 * compound, 1, 5)")
ALPHA = 0.5
rec = raw[~exact_dup & ~no_text].copy()
rec['sentiment_compound'] = rec['clean_text'].apply(lambda t: sia.polarity_scores(str(t))['compound'])
rec['enhanced_rating'] = (rec['overall'] + ALPHA * rec['sentiment_compound']).clip(1.0, 5.0)

stats = pd.DataFrame({
    'original': [rec['overall'].mean(), rec['overall'].std(), rec['overall'].nunique()],
    'enhanced': [rec['enhanced_rating'].mean(), rec['enhanced_rating'].std(), rec['enhanced_rating'].round(2).nunique()],
}, index=['mean', 'std', 'distinct values']).round(4)
print(stats.to_string())
print(f"\nRatings changed: {(rec['enhanced_rating'] != rec['overall']).sum()} of {len(rec)}")
print(f"Corr(original, enhanced): {rec['overall'].corr(rec['enhanced_rating']):.4f}")

rec['delta'] = rec['enhanced_rating'] - rec['overall']
print("\nLargest adjustments:")
print(rec.reindex(rec['delta'].abs().sort_values(ascending=False).index)
      [['overall', 'sentiment_compound', 'enhanced_rating', 'summary']].head(6).round(3).to_string(index=False))

print("\nEnhanced rating per star level:")
print(rec.groupby('overall')['enhanced_rating'].agg(['mean', 'min', 'max', 'count']).round(3).to_string())
rec[['reviewerID', 'asin', 'overall', 'sentiment_compound', 'enhanced_rating']].to_csv(
    f"{OUT_DIR}/phase2_enhanced_ratings.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
bins = np.arange(0.75, 5.5, 0.25)
axes[0].hist(rec['overall'], bins=bins, color='#4C72B0'); axes[0].set_title('Original rating')
axes[1].hist(rec['enhanced_rating'], bins=bins, color='#C44E52'); axes[1].set_title('Enhanced rating')
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase2_rating_enhancement.png", dpi=120); plt.close()

# ---------------------------------------------------------------------------
# 9-10. Local Hugging Face LLM
# ---------------------------------------------------------------------------
long_reviews = (df[df['word_len'] > 100]
                .loc[lambda d: ~d['reviewText'].str[:80].duplicated()]   # skip near-identical texts
                .head(10))

# real question: sentence starting with a question word and ending in '?'
Q_PATTERN = r'(?:^|[.!?]\s+)(?:how|why|what|where|when|can|could|does|do|is|are|will|would|should|has|have)\b[^.!?]*\?'
q_mask = df['reviewText'].fillna('').str.contains(Q_PATTERN, flags=re.IGNORECASE, regex=True)
question_review = df[q_mask & df['word_len'].between(20, 120)].sort_values('overall').iloc[0]


def cap_words(text, n=50):
    words = text.split()
    return ' '.join(words[:n]) + ('...' if len(words) > n else '')


def run_llm():
    from transformers import pipeline
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"\nLoading local model: {model_id}")
    llm = pipeline("text-generation", model=model_id)

    def chat(system, user, max_new_tokens=90):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = llm(msgs, max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False)
        return out[0]['generated_text'].strip()

    section("9. LLM SUMMARIES - 10 REVIEWS > 100 WORDS, MAX 50 WORDS")
    out_rows = []
    for i, (_, row) in enumerate(long_reviews.iterrows(), 1):
        s = cap_words(chat("You summarize product reviews concisely.",
                           f"Summarize this Amazon gift card review in at most 50 words:\n\n{row['reviewText']}"))
        out_rows.append({'#': i, 'orig_words': row['word_len'], 'summary_words': len(s.split()), 'summary': s})
        print(f"\n[Review {i}] {row['word_len']} -> {len(s.split())} words" + ("  (report)" if i <= 2 else ""))
        if i <= 2:
            print(f"ORIGINAL: {row['reviewText']}")
        print(f"SUMMARY : {s}")
    pd.DataFrame(out_rows).to_csv(f"{OUT_DIR}/phase2_llm_summaries.csv", index=False)

    section("10. LLM CUSTOMER SERVICE REPLY")
    print(f"Question review ({question_review['overall']} stars):\n\"{question_review['reviewText']}\"")
    reply = chat("You are an Amazon customer service representative. Reply to the customer in under "
                 "120 words: apologise, answer their question, give one clear next step. Sign as 'Amazon Customer Service'.",
                 question_review['reviewText'], max_new_tokens=200)
    print(f"\nGenerated reply:\n{reply}")


try:
    run_llm()
except Exception as e:
    print(f"\nLLM not available ({e}). pip install transformers torch")

print("\nDone. Plots/CSVs in output_plots/")
