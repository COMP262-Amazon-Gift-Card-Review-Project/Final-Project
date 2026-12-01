# -*- coding: utf-8 -*-
"""
Phase 2 Experiment: Text Data Augmentation for Imbalanced Classes (Negative & Neutral)
Augments ONLY the 70% training split (zero data leakage) to boost minority recall.
"""

import html
import os
import random
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, recall_score, f1_score, accuracy_score

random.seed(42)

# 1. Load & preprocess (preserving negations)
DATA_PATH = "Gift_Cards_5.json" if os.path.exists("Gift_Cards_5.json") else "Gift_Cards_5.json.gz"
df = pd.read_json(DATA_PATH, lines=True)
df['sentiment'] = df['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral', 2: 'Negative', 1: 'Negative'})
df['raw_text'] = (df['summary'].fillna('') + ' ' + df['reviewText'].fillna('')).str.strip()

KEEP = {'not', 'no', 'nor', 'never', 'neither', 'hardly', 'barely', 'but', 'however', 'without', 'cannot'}
STOP = set(ENGLISH_STOP_WORDS) - KEEP
CONTRACTIONS = [(r"\bwon't\b", "will not"), (r"\bcan't\b", "cannot"), (r"n't\b", " not")]

def clean(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r'http\S+|www\S+|<.*?>', ' ', text)
    for pat, repl in CONTRACTIONS:
        text = re.sub(pat, repl, text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return ' '.join(w for w in text.split() if w not in STOP and len(w) > 1)

df['text'] = df['raw_text'].apply(clean)

# 2. Stratified 70/30 split FIRST (test set stays 100% real & untouched)
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['sentiment'], test_size=0.30, random_state=42, stratify=df['sentiment']
)

# 3. Simple Text Augmentation (EDA: random word swap + random word drop)
def augment_text(text):
    words = text.split()
    if len(words) < 3:
        return text
    if random.random() < 0.5:  # random swap
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    else:                      # random deletion (keep >= 2 words)
        words = [w for w in words if random.random() > 0.15] or words[:2]
    return ' '.join(words)

def augment_minority(X, y, target_per_class=400):
    train_df = pd.DataFrame({'text': X, 'sentiment': y})
    extra_rows = []
    for cls in ['Negative', 'Neutral']:
        cls_texts = train_df[train_df['sentiment'] == cls]['text'].tolist()
        needed = max(0, target_per_class - len(cls_texts))
        for _ in range(needed):
            extra_rows.append({'text': augment_text(random.choice(cls_texts)), 'sentiment': cls})
    aug_df = pd.concat([train_df, pd.DataFrame(extra_rows)], ignore_index=True)
    return aug_df['text'], aug_df['sentiment']

X_train_aug, y_train_aug = augment_minority(X_train, y_train, target_per_class=400)

print("Train distribution BEFORE augmentation:\n", y_train.value_counts().to_dict())
print("Train distribution AFTER  augmentation:\n", y_train_aug.value_counts().to_dict())

# 4. Compare Baseline vs Augmented on the SAME untouched 30% test set (Negative-Recall Priority)
labels = ['Negative', 'Neutral', 'Positive']

def predict_neg_priority(clf, X, neg_th=0.20, neu_th=0.35):
    probs = clf.predict_proba(X)
    idx = {c: i for i, c in enumerate(clf.classes_)}
    return ['Negative' if p[idx['Negative']] >= neg_th else ('Neutral' if p[idx['Neutral']] >= neu_th else 'Positive') for p in probs]

def evaluate(tag, X_tr, y_tr):
    vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X_tr_v = vec.fit_transform(X_tr)
    X_te_v = vec.transform(X_test)

    models = [
        ('LogReg', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42), 0.20),
        ('NaiveBayes', MultinomialNB(alpha=0.2, fit_prior=False), 0.25),
    ]
    rows = []
    for name, clf, neg_th in models:
        clf.fit(X_tr_v, y_tr)
        preds = predict_neg_priority(clf, X_te_v, neg_th=neg_th, neu_th=0.35)
        rec = recall_score(y_test, preds, labels=labels, average=None, zero_division=0)
        rows.append({
            'Setup': f"{tag} - {name}",
            'Neg Recall': f"{rec[0]:.2f}",
            'Neu Recall': f"{rec[1]:.2f}",
            'Pos Recall': f"{rec[2]:.2f}",
            'Macro F1': f"{f1_score(y_test, preds, labels=labels, average='macro', zero_division=0):.2f}",
            'Accuracy': f"{accuracy_score(y_test, preds):.2f}",
        })
    return rows

results = evaluate("Baseline", X_train, y_train) + evaluate("Augmented", X_train_aug, y_train_aug)
print("\n" + "=" * 72)
print("COMPARISON ON UNTOUCHED 30% TEST SET (10 Neg, 10 Neu, 872 Pos)")
print("=" * 72)
print(pd.DataFrame(results).to_string(index=False))
