# -*- coding: utf-8 -*-
"""
COMP 262: Natural Language Processing - Group Project - Phase #2
Group: 5 | Dataset: Gift Cards (Amazon Product Reviews)
Text Representation: Universal Language Representation (DistilBERT contextual embeddings)
Models: Logistic Regression & MLP (Softmax) — both probabilistic (predict_proba)
"""

import html
import os
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
)
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ['Negative', 'Neutral', 'Positive']

# -----------------------------------------------------------------------------
# 1. LOAD FULL DATASET & SELECT STRATIFIED SUBSET (>= 2000 reviews required)
# Note: Unlike TF-IDF, DistilBERT relies on full grammar, punctuation, and
# negations ("not good"), so we only decode HTML, strip URLs/tags, and normalize spaces.
# -----------------------------------------------------------------------------
DATA_PATH = "Gift_Cards.json" if os.path.exists("Gift_Cards.json") else "Gift_Cards.json.gz"
full_df = pd.read_json(DATA_PATH, lines=True)

# Stratified 3,000-review subset from the full dataset (preserves real 1-5 star distribution)
df, _ = train_test_split(full_df, train_size=3000, random_state=42, stratify=full_df['overall'])
df = df.reset_index(drop=True)

df['sentiment'] = df['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral', 2: 'Negative', 1: 'Negative'})
df['raw_text'] = (df['summary'].fillna('') + ' ' + df['reviewText'].fillna('')).str.strip()

def clean_for_bert(text):
    text = html.unescape(str(text))
    text = re.sub(r'http\S+|www\S+|<.*?>', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

df['bert_text'] = df['raw_text'].apply(clean_for_bert)
print(f"Loaded {len(full_df):,} reviews from {DATA_PATH} -> stratified subset: {len(df)} reviews.")
print(f"Subset class distribution: {df['sentiment'].value_counts().to_dict()}")

# -----------------------------------------------------------------------------
# 2. TEXT REPRESENTATION: SENTIMENT-AWARE DISTILBERT EMBEDDINGS (768-dim)
# Universal Language Representation (Module 2 - WLO #3)
# -----------------------------------------------------------------------------
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
CACHE_FILE = "distilbert_sst2_full3k_embeddings.npy"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert = AutoModel.from_pretrained(MODEL_NAME)
bert.eval()

def encode_texts(texts, batch_size=64):
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i:i + batch_size])
            enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            hidden = bert(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vecs.append(pooled.numpy())
    return np.vstack(vecs)

if os.path.exists(CACHE_FILE):
    X_emb = np.load(CACHE_FILE)
else:
    print("Computing DistilBERT contextual embeddings (cached for future runs)...")
    X_emb = encode_texts(df['bert_text'].tolist())
    np.save(CACHE_FILE, X_emb)
print(f"Embeddings shape: {X_emb.shape} (dense contextual vectors)")

# -----------------------------------------------------------------------------
# 3. STRATIFIED 70/30 SPLIT (by rating) + TRAIN-ONLY UPSAMPLING (Zero Data Leakage)
# -----------------------------------------------------------------------------
y = df['sentiment'].values
idx_train, idx_test = train_test_split(
    np.arange(len(df)), test_size=0.30, random_state=42, stratify=df['overall'].values
)
X_train, X_test = X_emb[idx_train], X_emb[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

def upsample_train(X, y_arr, target=400, seed=42):
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [X], [y_arr]
    for cls in ['Negative', 'Neutral']:
        cls_idx = np.where(y_arr == cls)[0]
        needed = max(0, target - len(cls_idx))
        if needed > 0:
            picked = rng.choice(cls_idx, size=needed, replace=True)
            # Tiny Gaussian jitter prevents exact duplicate memorization
            X_parts.append(X[picked] + rng.normal(0, 0.01, size=(needed, X.shape[1])))
            y_parts.append(np.full(needed, cls))
    return np.vstack(X_parts), np.concatenate(y_parts)

X_train_bal, y_train_bal = upsample_train(X_train, y_train, target=400)
print(f"Train split: {len(y_train)} -> upsampled to {len(y_train_bal)} | Test split (untouched): {len(y_test)}")

# -----------------------------------------------------------------------------
# 4. PROBABILISTIC MODELS (predict_proba): LOGISTIC REGRESSION & MLP (SOFTMAX)
# -----------------------------------------------------------------------------
lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight='balanced', C=0.1, max_iter=1000, random_state=42)
)
lr_model.fit(X_train, y_train)

# MLP uses Softmax activation in its 3-class output layer -> predict_proba()
mlp_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.1, max_iter=300, early_stopping=True, random_state=42)
)
mlp_model.fit(X_train_bal, y_train_bal)

# -----------------------------------------------------------------------------
# 5. EVALUATION ON 30% TEST SET (Precision, Recall, Macro F1, Confusion Matrix)
# -----------------------------------------------------------------------------
def report_model(name, clf, X_te, y_te):
    preds = clf.predict(X_te)
    print(f"\n{'=' * 55}\n{name} (30% TEST SET)\n{'=' * 55}")
    print(classification_report(y_te, preds, labels=LABELS, zero_division=0))
    print("Confusion Matrix (rows=True, cols=Pred [Neg, Neu, Pos]):\n", confusion_matrix(y_te, preds, labels=LABELS))

report_model("LOGISTIC REGRESSION (DistilBERT + class_weight=balanced)", lr_model, X_test, y_test)
report_model("MLP CLASSIFIER (DistilBERT + Softmax + Upsampling)", mlp_model, X_test, y_test)

# -----------------------------------------------------------------------------
# 6. MANDATORY CONTEXT & PROBABILITY CHECK ("good" vs "not good")
# -----------------------------------------------------------------------------
print("\n" + "=" * 55)
print("CONTEXT & PROBABILITY TEST (predict_proba)")
print("=" * 55)
test_sentences = [
    "This product is good.",
    "This product is not good.",
    "The gift card was okay, nothing special."
]
test_vecs = encode_texts([clean_for_bert(s) for s in test_sentences])

for model_name, clf in [("Logistic Regression", lr_model), ("MLP (Softmax)", mlp_model)]:
    print(f"\n[{model_name}]")
    probs = clf.predict_proba(test_vecs)
    classes = list(clf.classes_)
    for sent, p in zip(test_sentences, probs):
        pred = classes[int(np.argmax(p))]
        prob_str = " | ".join(f"{c}: {p[classes.index(c)]*100:.1f}%" for c in LABELS)
        print(f"  \"{sent}\"\n    -> Pred: {pred:8s} ({prob_str})")

# -----------------------------------------------------------------------------
# 7. APPLES-TO-APPLES EXPERIMENT (1,000 TEST REVIEWS FROM PHASE 1)
# -----------------------------------------------------------------------------
print("\n" + "=" * 55)
print("APPLES-TO-APPLES EXPERIMENT (1,000 TEST REVIEWS)")
print("=" * 55)
test_1k_idx = df.sample(n=1000, random_state=42).index.values
train_rem_idx = np.setdiff1d(np.arange(len(df)), test_1k_idx)

X_tr_exp, y_tr_exp = X_emb[train_rem_idx], y[train_rem_idx]
X_te_exp, y_te_exp = X_emb[test_1k_idx], y[test_1k_idx]
X_tr_exp_bal, y_tr_exp_bal = upsample_train(X_tr_exp, y_tr_exp, target=400)

lr_exp = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', C=0.1, max_iter=1000, random_state=42)).fit(X_tr_exp, y_tr_exp)
mlp_exp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.1, max_iter=300, early_stopping=True, random_state=42)).fit(X_tr_exp_bal, y_tr_exp_bal)

sia = SentimentIntensityAnalyzer()
vader_preds = df.iloc[test_1k_idx]['raw_text'].apply(
    lambda t: 'Positive' if sia.polarity_scores(str(t))['compound'] >= 0.05
    else ('Negative' if sia.polarity_scores(str(t))['compound'] <= -0.05 else 'Neutral')
).values

rows = []
for name, preds in [("VADER (Phase 1 Lexicon)", vader_preds),
                    ("Logistic Regression (DistilBERT)", lr_exp.predict(X_te_exp)),
                    ("MLP Softmax (DistilBERT)", mlp_exp.predict(X_te_exp))]:
    rec = precision_recall_fscore_support(y_te_exp, preds, labels=LABELS, average=None, zero_division=0)[1]
    macro_f1 = precision_recall_fscore_support(y_te_exp, preds, labels=LABELS, average='macro', zero_division=0)[2]
    wt_f1 = precision_recall_fscore_support(y_te_exp, preds, labels=LABELS, average='weighted', zero_division=0)[2]
    rows.append({
        'Model': name,
        'Neg Recall': f"{rec[0]:.2f}",
        'Neu Recall': f"{rec[1]:.2f}",
        'Macro F1': f"{macro_f1:.2f}",
        'Weighted F1': f"{wt_f1:.2f}",
        'Accuracy': f"{accuracy_score(y_te_exp, preds):.2f}",
    })
print(pd.DataFrame(rows).to_string(index=False))

# -----------------------------------------------------------------------------
# 8. REVIEW SCORE ENHANCEMENT (Recommender Systems)
# Formula: enhanced_rating = clip(overall + alpha * sentiment_compound, 1.0, 5.0)
# -----------------------------------------------------------------------------
print("\n" + "=" * 55)
print("REVIEW SCORE ENHANCEMENT SAMPLE")
print("=" * 55)
df['sentiment_compound'] = df['raw_text'].apply(lambda t: sia.polarity_scores(str(t))['compound'])
df['enhanced_rating'] = (df['overall'] + 0.5 * df['sentiment_compound']).clip(1.0, 5.0)
print(df[['overall', 'sentiment_compound', 'enhanced_rating', 'summary']].head(5).to_string(index=False))

# -----------------------------------------------------------------------------
# 9. LLM TASKS PREPARATION (10 long reviews >100 words + 1 question review)
# -----------------------------------------------------------------------------
print("\n" + "=" * 55)
print("LLM TASKS PREPARATION")
print("=" * 55)
df['word_len'] = df['reviewText'].fillna('').apply(lambda t: len(t.split()))
long_reviews = df[df['word_len'] > 100].head(10)
question_review = df[df['reviewText'].fillna('').str.contains(r'\?', regex=True)].iloc[0]['reviewText']
print(f"Selected {len(long_reviews)} reviews (>100 words) for 50-word summarization and 1 question review:")
print(f"  Sample long review #1: \"{long_reviews.iloc[0]['reviewText'][:120]}...\"")
print(f"  Sample question review: \"{question_review}\"")
