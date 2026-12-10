# -*- coding: utf-8 -*-
"""
COMP 262 - NLP Group Project - Phase 2
Group 5 | Amazon Gift Cards reviews (full category file, balanced subset)
Representation: DistilBERT contextual embeddings (768-dim)
Models: Logistic Regression & MLP (softmax), both probabilistic (predict_proba)
"""

import hashlib
import html
import os
import re
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.base import clone
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer   # same VADER as Phase 1
from textblob import TextBlob

warnings.filterwarnings("ignore")
OUT_DIR = "output_plots"
os.makedirs(OUT_DIR, exist_ok=True)
LABELS = ['Negative', 'Neutral', 'Positive']
SEED = 42
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MAX_TOKENS = 128
ALPHA = 0.5
LLM_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODELS_CACHE = "phase2_models.joblib"
DEMO_ONLY = "--demo" in sys.argv


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def clean_for_bert(text):
    text = html.unescape(str(text))                     # &amp; -> &
    text = re.sub(r'http\S+|www\S+|<.*?>', ' ', text)   # urls, html tags
    return re.sub(r'\s+', ' ', text).strip()            # extra whitespace


def predict_labels(clf, X):
    return np.array(LABELS)[clf.predict(X)]


def cap_words(text, n=50):
    words = text.split()
    return ' '.join(words[:n]) + ('...' if len(words) > n else '')


nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()


def pred_vader(t):   # Phase 1 thresholds
    s = sia.polarity_scores(str(t))['compound']
    return 'Positive' if s >= 0.05 else ('Negative' if s <= -0.05 else 'Neutral')


def pred_textblob(t):   # Phase 1 thresholds
    s = TextBlob(str(t)).sentiment.polarity
    return 'Positive' if s > 0.1 else ('Negative' if s < -0.1 else 'Neutral')


def make_encoder(tokenizer, bert):
    def encode_texts(texts, batch_size=64):
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tokenizer(list(texts[i:i + batch_size]), padding=True, truncation=True,
                                max_length=MAX_TOKENS, return_tensors="pt")
                hidden = bert(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).numpy())   # mean pooling
        return np.vstack(vecs)
    return encode_texts


def run_interactive_demo(best_models, encode_fn):
    section("11. INTERACTIVE LIVE DEMO (Lexicon vs ML + Rating Enhancement + Local LLM)")
    llm_pipe = [None]   # lazy-loaded only if user requests a live LLM summary/reply

    def get_llm():
        if llm_pipe[0] is None:
            from transformers import pipeline
            print(f"Loading local LLM ({LLM_MODEL_ID})...")
            llm_pipe[0] = pipeline("text-generation", model=LLM_MODEL_ID)
        return llm_pipe[0]

    def llm_chat(system, user, max_new_tokens=120):
        out = get_llm()([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False)
        return out[0]['generated_text'].strip()

    def analyze_review(text, rating=3.0):
        vec = encode_fn([clean_for_bert(text)])
        v_score = sia.polarity_scores(str(text))['compound']
        tb_score = TextBlob(str(text)).sentiment.polarity
        enhanced = float(np.clip(rating + ALPHA * v_score, 1.0, 5.0))

        print(f"\nReview : \"{text}\"")
        print(f"  VADER    (Lexicon) : {pred_vader(text):8s} (compound={v_score:+.4f})")
        print(f"  TextBlob (Lexicon) : {pred_textblob(text):8s} (polarity={tb_score:+.4f})")
        for name, clf in best_models.items():
            probs = clf.predict_proba(vec)[0]
            classes = [LABELS[c] for c in clf.classes_]
            pred = classes[int(np.argmax(probs))]
            prob_str = " | ".join(f"{c}: {probs[classes.index(c)] * 100:5.1f}%" for c in LABELS)
            print(f"  {name:18s} : {pred:8s} ({prob_str})")
        print(f"  Enhanced Rating    : {rating:.1f} -> {enhanced:.2f}  (delta={enhanced - rating:+.2f})")

    # Preset quick showcase (negation handling + rating enhancement)
    print("Quick showcase:")
    analyze_review("This gift card is good and arrived right on time!", rating=5.0)
    analyze_review("This gift card is not good, the redemption code never worked.", rating=2.0)

    print("\nType any review to test live (press Enter on empty line to exit).")
    while True:
        try:
            txt = input("\nEnter review text (or Enter to quit): ").strip()
        except EOFError:
            break
        if not txt:
            break
        r_in = input("Original star rating 1-5 [default 3]: ").strip()
        try:
            rating = float(r_in) if r_in else 3.0
            rating = min(5.0, max(1.0, rating))
        except ValueError:
            rating = 3.0
        analyze_review(txt, rating)

        action = input("Local LLM action? [s] Summarize (<=50w) | [r] Service reply | [Enter] Skip: ").strip().lower()
        if action == 's':
            try:
                summary = cap_words(llm_chat("You summarize product reviews concisely.",
                                             f"Summarize this Amazon gift card review in at most 50 words:\n\n{txt}"), 50)
                print(f"\n  LLM Summary ({len(summary.split())} words):\n  {summary}")
            except Exception as e:
                print(f"  LLM unavailable: {e}")
        elif action == 'r':
            try:
                reply = llm_chat(
                    "You are an Amazon customer service representative. Reply to the customer in under "
                    "120 words: apologise, answer their question, give one clear next step. Sign as 'Amazon Customer Service'.",
                    txt, max_new_tokens=200)
                print(f"\n  LLM Customer Service Reply:\n  {reply}")
            except Exception as e:
                print(f"  LLM unavailable: {e}")


if DEMO_ONLY:
    if os.path.exists(MODELS_CACHE):
        section("FAST DEMO MODE (--demo): loading cached models & DistilBERT")
        cached_models = joblib.load(MODELS_CACHE)
        _tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        _bert = AutoModel.from_pretrained(MODEL_NAME)
        _bert.eval()
        run_interactive_demo(cached_models, make_encoder(_tok, _bert))
        sys.exit(0)
    else:
        print(f"[--demo] '{MODELS_CACHE}' not found yet. Running full pipeline once to train & cache models...")


# ---------------------------------------------------------------------------
# 1. Full data + exploration
# ---------------------------------------------------------------------------
# full Gift Cards file (147k reviews), not the 5-core (only 33 negatives)
section("1. DATA EXPLORATION (full Gift Cards file)")
DATA_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/Gift_Cards.json.gz"
DATA_PATH = next((p for p in ["Gift_Cards.json", "Gift_Cards.json.gz", "data_full/Gift_Cards.json.gz"]
                  if os.path.exists(p)), None)
if DATA_PATH is None:   # not in git (11 MB), fetch once
    import urllib.request
    DATA_PATH = "Gift_Cards.json.gz"
    print(f"Downloading {DATA_URL} ...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
raw = pd.read_json(DATA_PATH, lines=True)
print(f"Reviews loaded: {len(raw):,} from {DATA_PATH}")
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
# 2. Pre-processing
# ---------------------------------------------------------------------------
section("2. PRE-PROCESSING")

# 2a. missing text
raw['raw_text'] = (raw['summary'].fillna('') + ' ' + raw['reviewText'].fillna('')).str.strip()
no_text = raw['raw_text'] == ''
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
print(f"\nAfter cleaning: {len(clean):,} reviews")
print(clean['sentiment'].value_counts().to_string())

# 2c. balanced subset (11a)
# largest balanced subset: every neutral review, same count of neg / pos
# sampled in proportion to star rating inside each class (1 vs 2, 4 vs 5)
section("2c. BALANCED SUBSET")
N_PER_CLASS = clean['sentiment'].value_counts().min()   # neutral is the smallest class
SUBSET_SIZE = N_PER_CLASS * len(LABELS)
parts = []
for label, g in clean.groupby('sentiment'):
    for _, s in g.groupby('overall'):
        parts.append(s.sample(n=round(N_PER_CLASS * len(s) / len(g)), random_state=SEED))
df = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"Per class: {N_PER_CLASS} | subset size: {len(df)} (>= 2000 required)")
print(df.groupby(['sentiment', 'overall']).size().to_string())
print("Why balanced: a natural-mix sample has ~2% neutral (about 60 in 3k reviews),\n"
      "too few for the models to learn the minority classes.")

NATURAL_SHARE = clean['sentiment'].value_counts(normalize=True)   # for re-weighted evaluation
print("\nNatural class shares:", NATURAL_SHARE.round(4).to_dict())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
raw['overall'].value_counts().sort_index().plot(kind='bar', ax=axes[0], color='#4C72B0')
axes[0].set_title('Full data: rating distribution'); axes[0].set_xlabel('Stars')
df['overall'].value_counts().sort_index().plot(kind='bar', ax=axes[1], color='#DD8452')
axes[1].set_title('Balanced subset: rating distribution'); axes[1].set_xlabel('Stars')
df['word_len'].clip(upper=200).plot(kind='hist', bins=40, ax=axes[2], color='#55A868')
axes[2].set_title('Subset review length (clipped at 200)'); axes[2].set_xlabel('Words')
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase2_exploration.png", dpi=120); plt.close()

# 2c-bis. Comprehensive subset EDA across ALL 12 attributes & relationships (11b)
section("2d. SUBSET DATA EXPLORATION (ALL 12 ATTRIBUTES & RELATIONSHIPS)")
ORIG_COLS = ['overall', 'vote', 'verified', 'reviewTime', 'reviewerID', 'asin',
             'style', 'reviewerName', 'reviewText', 'summary', 'unixReviewTime', 'image']
attr_rows = []
for col in ORIG_COLS:
    s = df[col]
    n_miss = int(s.isna().sum())
    n_uniq = int(s.dropna().astype(str).nunique())
    attr_rows.append({
        'Column': col, 'Dtype': str(s.dtype), 'Non-Null': len(df) - n_miss,
        'Missing': n_miss, 'Missing %': round(n_miss / len(df) * 100, 2), 'Unique': n_uniq
    })
attr_df = pd.DataFrame(attr_rows)
print(f"Attribute audit ({len(df):,}-review balanced subset):")
print(attr_df.to_string(index=False))
attr_df.to_csv(f"{OUT_DIR}/phase2_eda_attributes.csv", index=False)

# Derived fields for relationship analysis
df['vote_num'] = pd.to_numeric(df['vote'].astype(str).str.replace(',', '', regex=False), errors='coerce').fillna(0)
df['review_year'] = pd.to_datetime(df['unixReviewTime'], unit='s').dt.year

prod_counts = df['asin'].value_counts()
user_counts = df['reviewerID'].value_counts()
print(f"\nProducts (asin)      : {df['asin'].nunique():,} unique | reviews/product median={prod_counts.median():.1f}, mean={prod_counts.mean():.2f}, max={prod_counts.max()}")
print(f"Reviewers (reviewerID): {df['reviewerID'].nunique():,} unique | reviews/user    median={user_counts.median():.1f}, mean={user_counts.mean():.2f}, max={user_counts.max()}")

print("\nVerified purchase vs rating & sentiment:")
ver_summary = df.groupby('verified').agg(
    count=('overall', 'count'),
    pct=('overall', lambda x: round(len(x) / len(df) * 100, 2)),
    avg_rating=('overall', 'mean'),
    median_words=('word_len', 'median')
).round(3)
print(ver_summary.to_string())
print("\nVerified x Sentiment (% within verified status):")
print((pd.crosstab(df['verified'], df['sentiment'], normalize='index') * 100).round(2).to_string())

print("\nHelpful votes by sentiment:")
vote_summary = df.groupby('sentiment').agg(
    pct_with_votes=('vote_num', lambda x: round((x > 0).mean() * 100, 2)),
    mean_votes=('vote_num', 'mean'),
    max_votes=('vote_num', 'max')
).round(2)
print(vote_summary.to_string())

print("\nReview length (words) by star rating:")
print(df.groupby('overall')['word_len'].agg(['count', 'mean', 'median', 'max']).round(2).to_string())

temporal = df.groupby('review_year').agg(reviews=('overall', 'count'), avg_rating=('overall', 'mean'))
print(f"\nTemporal span: {int(df['review_year'].min())} - {int(df['review_year'].max())} "
      f"(peak year: {int(temporal['reviews'].idxmax())} with {int(temporal['reviews'].max())} reviews)")
print("Column selection rationale: keep 'summary' + 'reviewText' for text and 'overall' for labels;")
print("  drop 'reviewerID', 'reviewerName', 'asin', 'reviewTime', 'unixReviewTime' (metadata/IDs, non-textual),")
print("  'verified'/'vote' (auxiliary, not text), and 'style'/'image' (sparse/non-textual).")

# 2x2 relationship & attribute figure
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
# (0,0) Review length by star rating
data_by_star = [df.loc[df['overall'] == s, 'word_len'].clip(upper=150) for s in [1, 2, 3, 4, 5]]
axes[0, 0].boxplot(data_by_star, showmeans=True)
axes[0, 0].set_xticklabels(['1', '2', '3', '4', '5'])
axes[0, 0].set_title('Review Word Length by Star Rating (clipped at 150)')
axes[0, 0].set_xlabel('Rating (Stars)'); axes[0, 0].set_ylabel('Word Count')

# (0,1) Sentiment breakdown by verified purchase
ct_ver = pd.crosstab(df['verified'], df['sentiment'], normalize='index')[LABELS] * 100
ct_ver.plot(kind='bar', ax=axes[0, 1], color=['#C44E52', '#DD8452', '#55A868'])
axes[0, 1].set_title('Sentiment Share: Verified vs Unverified Purchases')
axes[0, 1].set_xlabel('Verified Purchase'); axes[0, 1].set_ylabel('% of Reviews')
axes[0, 1].tick_params(axis='x', rotation=0)

# (1,0) Temporal volume & average rating
ax_t1 = axes[1, 0]
ax_t2 = ax_t1.twinx()
ax_t1.bar(temporal.index, temporal['reviews'], color='#4C72B0', alpha=0.75, label='Reviews')
ax_t2.plot(temporal.index, temporal['avg_rating'], color='#C44E52', marker='o', linewidth=2, label='Avg Rating')
ax_t1.set_title('Subset Temporal Trend: Volume & Avg Rating')
ax_t1.set_xlabel('Year'); ax_t1.set_ylabel('Review Count', color='#4C72B0')
ax_t2.set_ylabel('Avg Rating (Stars)', color='#C44E52'); ax_t2.set_ylim(1, 5)

# (1,1) Missing values (%) across all 12 columns
miss_plot = attr_df.sort_values('Missing %', ascending=True)
axes[1, 1].barh(miss_plot['Column'], miss_plot['Missing %'], color='#8172B3')
axes[1, 1].set_title('Missing Values (%) Across All 12 Attributes')
axes[1, 1].set_xlabel('Missing (%)'); axes[1, 1].set_xlim(0, 105)
for i, v in enumerate(miss_plot['Missing %']):
    axes[1, 1].text(v + 1, i, f"{v:.1f}%", va='center', fontsize=8)

plt.tight_layout(); plt.savefig(f"{OUT_DIR}/phase2_eda_relationships.png", dpi=120); plt.close()

# 2e. text cleaning for DistilBERT
# no lowercasing / stopword removal / lemmatizing: BERT reads full context,
# "not good" and "never again" need the function words kept
df['bert_text'] = df['raw_text'].apply(clean_for_bert)
print("\n[cleaning for DistilBERT] decode HTML entities | strip URLs/tags | collapse whitespace")
print("  no lowercasing (uncased tokenizer does it), no stopword removal or lemmatizing:")
print("  BERT uses word order and function words ('not', 'never') for meaning")
print("  lexicon models get the same raw text (they use caps, '!' and 'very' as signals)")

# 2f. outliers
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
df['n_tokens'] = [len(t) for t in tokenizer(df['bert_text'].tolist(), add_special_tokens=True)['input_ids']]
q1, q3 = df['word_len'].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
print("\n[outliers]")
print(f"  rating outside 1-5            : {(~df['overall'].between(1, 5)).sum()}")
print(f"  length > IQR fence ({upper:.0f} words)  : {(df['word_len'] > upper).sum()} reviews (max {df['word_len'].max()})")
print(f"  over {MAX_TOKENS} BERT tokens         : {(df['n_tokens'] > MAX_TOKENS).sum()} -> truncated to first {MAX_TOKENS} tokens")
print("    -> keep: long reviews are mostly complaints (neg median length ~3x pos);")
print("       the summary is at the front so it always survives truncation")

# ---------------------------------------------------------------------------
# 3. Representation: DistilBERT contextual embeddings
# ---------------------------------------------------------------------------
section("3. TEXT REPRESENTATION: DistilBERT (SST-2) mean-pooled embeddings, 768-dim")
print("Why: contextual vectors, same word gets a different vector in 'good' vs 'not good';\n"
      "SST-2 fine-tuning makes the space sentiment-aware; pretrained, so it generalises\n"
      "to complaint wording never seen in our training data.")

bert = AutoModel.from_pretrained(MODEL_NAME)
bert.eval()
encode_texts = make_encoder(tokenizer, bert)


text_hash = hashlib.md5("\n".join(df['bert_text']).encode('utf-8')).hexdigest()[:10]
CACHE_FILE = f"distilbert_sst2_balanced_{text_hash}.npy"   # tied to exact subset
if os.path.exists(CACHE_FILE):
    X_emb = np.load(CACHE_FILE)
else:
    print("Computing embeddings (first run, a few minutes; cached afterwards)...")
    X_emb = encode_texts(df['bert_text'].tolist())
    np.save(CACHE_FILE, X_emb)
print(f"Embeddings: {X_emb.shape}  (pretrained, no fitting on our labels -> no leakage)")

# ---------------------------------------------------------------------------
# 4. 70/30 split, stratified on rating
# ---------------------------------------------------------------------------
section("4. 70/30 SPLIT - STRATIFIED ON 'overall'")
y = df['sentiment'].values
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.30,
                                       random_state=SEED, stratify=df['overall'].values)
X_train, X_test = X_emb[idx_train], X_emb[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

# integer labels for training (MLP early stopping can't score string labels)
LABEL_ID = {label: i for i, label in enumerate(LABELS)}
y_train_id = np.array([LABEL_ID[v] for v in y_train])
print(f"Train: {len(idx_train)} | Test: {len(idx_test)}")
print(pd.DataFrame({'train %': df['overall'].iloc[idx_train].value_counts(normalize=True).sort_index().mul(100).round(2),
                    'test %': df['overall'].iloc[idx_test].value_counts(normalize=True).sort_index().mul(100).round(2)}).to_string())

# ---------------------------------------------------------------------------
# 5. Training + tuning (5-fold CV, macro F1)
# ---------------------------------------------------------------------------
# scaler inside the pipeline -> fit on training folds only
section("5. TRAINING + TUNING (GridSearchCV, 5-fold, macro-F1)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
grids = {
    'Logistic Regression': (
        Pipeline([('scale', StandardScaler()),
                  ('m', LogisticRegression(max_iter=2000, random_state=SEED))]),
        {'m__C': [0.01, 0.1, 1], 'm__class_weight': [None, 'balanced']}),
    'MLP (Softmax)': (
        Pipeline([('scale', StandardScaler()),
                  ('m', MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED))]),
        {'m__hidden_layer_sizes': [(128, 64), (256,)], 'm__alpha': [0.1, 1.0]}),
}
best_models, best_params = {}, {}
for name, (pipe, grid) in grids.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(X_train, y_train_id)
    best_models[name], best_params[name] = gs.best_estimator_, gs.best_params_
    tr_pred = predict_labels(gs.best_estimator_, X_train)
    print(f"\n{name}")
    print(f"  grid           : {grid}")
    print(f"  best params    : {gs.best_params_}")
    print(f"  CV macro-F1    : {gs.best_score_:.4f}")
    print(f"  train accuracy : {accuracy_score(y_train, tr_pred):.4f}")
    print(f"  train macro-F1 : {precision_recall_fscore_support(y_train, tr_pred, average='macro', zero_division=0)[2]:.4f}")

joblib.dump(best_models, MODELS_CACHE)
print(f"\nSaved trained models to '{MODELS_CACHE}' (use '--demo' for instant live demo).")

# ---------------------------------------------------------------------------
# 6. Testing on 30%
# ---------------------------------------------------------------------------
# re-weighted scores: each test review weighted so classes match natural shares (~92% pos)
def natural_weights(y_arr):
    s = pd.Series(y_arr)
    return s.map(NATURAL_SHARE / s.value_counts(normalize=True)).values


def scores(y_true, preds, weights=None):
    acc = accuracy_score(y_true, preds, sample_weight=weights)
    _, rm, f1m, _ = precision_recall_fscore_support(y_true, preds, labels=LABELS, average='macro',
                                                    sample_weight=weights, zero_division=0)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, labels=LABELS, average='weighted',
                                                  sample_weight=weights, zero_division=0)
    return {'Accuracy': acc, 'W-Precision': p, 'W-Recall': r, 'W-F1': f1, 'Macro-Recall': rm, 'Macro-F1': f1m}


summary_rows, natural_rows, test_preds = [], [], {}
for name, model in best_models.items():
    section(f"6. TEST RESULTS - {name}")
    preds = predict_labels(model, X_test)
    test_preds[name] = preds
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

# 6d. context + probability check
section("6d. CONTEXT & PROBABILITY CHECK (predict_proba)")
test_sentences = ["This product is good.",
                  "This product is not good.",
                  "The gift card was okay, nothing special."]
test_vecs = encode_texts([clean_for_bert(s) for s in test_sentences])
for name, clf in best_models.items():
    print(f"\n[{name}]")
    classes = [LABELS[c] for c in clf.classes_]
    for sent, p in zip(test_sentences, clf.predict_proba(test_vecs)):
        prob_str = " | ".join(f"{c}: {p[classes.index(c)] * 100:.1f}%" for c in LABELS)
        print(f"  \"{sent}\"\n    -> {classes[int(np.argmax(p))]:8s} ({prob_str})")

# ---------------------------------------------------------------------------
# 7. Lexicon vs ML on the same test reviews (14)
# ---------------------------------------------------------------------------
# test data = the exact 1000 reviews the Phase 1 lexicons were run on
#   (Gift_Cards_5.json, df.sample(n=1000, random_state=42), summary + reviewText)
# 5-core is part of the full file -> drop those reviews (and identical texts) from ML training
# ML: tuned settings from section 5, refit on the 70% train split minus those reviews
section("7. LEXICON vs ML - PHASE 1's 1,000 LEXICON REVIEWS AS TEST DATA")
KEY = ['reviewerID', 'asin', 'unixReviewTime']
kcore = pd.read_json("Gift_Cards_5.json", lines=True)
p1 = kcore.sample(n=1000, random_state=SEED).copy()   # same call as Phase 1
p1['sentiment'] = p1['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral',
                                     2: 'Negative', 1: 'Negative'})
p1['raw_text'] = (p1['summary'].fillna('') + ' ' + p1['reviewText'].fillna('')).str.strip()
y_p1 = p1['sentiment'].values
print(f"Phase 1 lexicon test set: {len(p1)} reviews {pd.Series(y_p1).value_counts().to_dict()}")

p1_keys = set(map(tuple, p1[KEY].values))
p1_texts = set(p1['raw_text'])
train_df = df.iloc[idx_train]
keep = np.array([k not in p1_keys and t not in p1_texts
                 for k, t in zip(map(tuple, train_df[KEY].values), train_df['raw_text'])])
print(f"ML training rows: {len(keep)} -> removed {(~keep).sum()} that are (or copy) a test review -> {keep.sum()}")

p1_hash = hashlib.md5("\n".join(p1['raw_text']).encode('utf-8')).hexdigest()[:10]
P1_CACHE = f"distilbert_sst2_phase1_{p1_hash}.npy"
if os.path.exists(P1_CACHE):
    X_p1 = np.load(P1_CACHE)
else:
    X_p1 = encode_texts(p1['raw_text'].apply(clean_for_bert).tolist())
    np.save(P1_CACHE, X_p1)

rows = []
candidates = [('VADER (Lexicon)', p1['raw_text'].apply(pred_vader).values),
              ('TextBlob (Lexicon)', p1['raw_text'].apply(pred_textblob).values)]
for name, model in best_models.items():
    refit = clone(model).fit(X_train[keep], y_train_id[keep])
    candidates.append((f'{name} (DistilBERT)', predict_labels(refit, X_p1)))
for name, preds in candidates:
    rcl = precision_recall_fscore_support(y_p1, preds, labels=LABELS, zero_division=0)[1]
    rows.append({'Model': name, **scores(y_p1, preds), 'Neg recall': rcl[0], 'Neu recall': rcl[1]})
comp_df = pd.DataFrame(rows).round(4)
print(comp_df.to_string(index=False))
comp_df.to_csv(f"{OUT_DIR}/phase2_lexicon_vs_ml.csv", index=False)
print("\nLexicon rows should match the Phase 1 report (same reviews, text and thresholds).")
print("Test set is ~98% positive (natural 5-core mix): macro-F1 / minority recall are the fair metrics.")

# ---------------------------------------------------------------------------
# 8. Rating enhancement from review text (15)
# ---------------------------------------------------------------------------
# text -> VADER compound c ---+
#                             +--> r' = clip(r + a*c, 1, 5)
# star rating r --------------+
#
# for each review i:
#     c_i  = vader_compound(summary_i + text_i)
#     r'_i = clip(r_i + ALPHA * c_i, 1, 5)
# feed r' to recommender instead of r
# run on the balanced subset
section("8. RATING ENHANCEMENT  r' = clip(r + 0.5 * compound, 1, 5)")
rec = df.copy()
rec['sentiment_compound'] = rec['raw_text'].apply(lambda t: sia.polarity_scores(str(t))['compound'])
rec['enhanced_rating'] = (rec['overall'] + ALPHA * rec['sentiment_compound']).clip(1.0, 5.0)

stats = pd.DataFrame({
    'original': [rec['overall'].mean(), rec['overall'].std(), rec['overall'].nunique()],
    'enhanced': [rec['enhanced_rating'].mean(), rec['enhanced_rating'].std(), rec['enhanced_rating'].round(2).nunique()],
}, index=['mean', 'std', 'distinct values']).round(4)
print(stats.to_string())
print(f"\nRatings changed: {(rec['enhanced_rating'] != rec['overall']).sum():,} of {len(rec):,}")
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
# 9-10. Local Hugging Face LLM (16, 17)
# ---------------------------------------------------------------------------
long_reviews = (df[df['word_len'] > 100]
                .loc[lambda d: ~d['reviewText'].str[:80].duplicated()]   # skip near-identical texts
                .head(10))

# real question: sentence starting with a question word and ending in '?'
Q_PATTERN = r'(?:^|[.!?]\s+)(?:how|why|what|where|when|can|could|does|do|is|are|will|would|should|has|have)\b[^.!?]*\?'
q_mask = df['reviewText'].fillna('').str.contains(Q_PATTERN, flags=re.IGNORECASE, regex=True)
question_review = df[q_mask & df['word_len'].between(20, 120)].sort_values('overall').iloc[0]


def run_llm():
    from transformers import pipeline
    model_id = LLM_MODEL_ID
    section("9-10. LOCAL LLM SETUP")
    print(f"Model: {model_id} (Hugging Face, runs locally on CPU)")
    print("  instruction-tuned chat model -> follows 'summarize' / 'reply as agent' prompts directly")
    print("  0.5B params -> fits in laptop RAM, no GPU or API needed")
    print("Generation settings:")
    print("  do_sample=False       greedy decoding: same output every run, no invented details from sampling")
    print("  max_new_tokens=90     summaries (~50 words of English is ~65-75 tokens, small margin)")
    print("  max_new_tokens=200    service reply (under 120 words requested)")
    print("  return_full_text=False  only the model's answer, not the prompt echoed back")
    print("Prompting: system role sets the persona, user turn holds the task + explicit limits")
    print("  (word cap, tone, structure: apologise -> answer -> next step); hard 50-word cap applied after")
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

if DEMO_ONLY or sys.stdin.isatty():
    run_interactive_demo(best_models, encode_texts)
