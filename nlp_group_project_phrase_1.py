# -*- coding: utf-8 -*-
"""
COMP 262: Natural Language Processing - Group Project - Phase #1
Group: 5 | Dataset: Gift Cards 5-core
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# -----------------------------------------------------------------------------
# 0. SETUP
# -----------------------------------------------------------------------------
for res in ['stopwords', 'wordnet', 'omw-1.4', 'vader_lexicon']:
    nltk.download(res, quiet=True)

PLOTS_DIR = "output_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

def save_fig(fname):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, fname), dpi=300)
    plt.close()

# -----------------------------------------------------------------------------
# 1. LOAD DATA
# -----------------------------------------------------------------------------
data_file = next((f for f in ["Gift_Cards_5.json", "Gift_Cards_5.json.gz"] if os.path.exists(f)), None)
if not data_file:
    raise FileNotFoundError("Gift_Cards_5.json(.gz) not found in directory.")

df = pd.read_json(data_file, lines=True)
print(f"Loaded {len(df)} reviews across {df.shape[1]} columns.")

# -----------------------------------------------------------------------------
# 2. EDA (EXPLORATORY DATA ANALYSIS)
# -----------------------------------------------------------------------------
# 2.1 Basic counts & distributions
print(f"Products: {df['asin'].nunique()} | Reviewers: {df['reviewerID'].nunique()}")
print(f"Avg rating: {df['overall'].mean():.2f} +/- {df['overall'].std():.2f}")

rating_counts = df['overall'].value_counts().sort_index()
plt.figure(figsize=(7, 4))
rating_counts.plot(kind='bar', color='#3498db', edgecolor='black')
plt.title("Rating Distribution")
plt.xlabel("Stars")
plt.ylabel("Reviews")
save_fig("01_rating_distribution.png")

# 2.2 Reviews per product & user
plt.figure(figsize=(7, 4))
plt.hist(df.groupby('asin').size(), bins=30, color='#2ecc71', edgecolor='black')
plt.title("Reviews per Product")
save_fig("02_reviews_per_product.png")

plt.figure(figsize=(7, 4))
plt.hist(df.groupby('reviewerID').size(), bins=25, color='#9b59b6', edgecolor='black')
plt.title("Reviews per User")
save_fig("03_reviews_per_user.png")

# 2.3 Review Length & Outliers
df['word_count'] = df['reviewText'].fillna('').apply(lambda x: len(str(x).split()))
q1, q3 = df['word_count'].quantile(0.25), df['word_count'].quantile(0.75)
upper_outlier = q3 + 1.5 * (q3 - q1)
print(f"IQR Upper bound: {upper_outlier:.1f} words. Outliers: {(df['word_count'] > upper_outlier).sum()}")

plt.figure(figsize=(7, 4))
sns.boxplot(x='overall', y='word_count', data=df, palette='Blues', showmeans=True)
plt.ylim(0, 150)
plt.title("Review Length across Ratings")
save_fig("05_review_length_by_rating.png")

# 2.4 Verified purchase & Duplicates
print(f"Exact duplicates: {df.astype(str).duplicated().sum()} | Dupl texts: {df['reviewText'].dropna().duplicated().sum()}")
plt.figure(figsize=(6, 4))
sns.barplot(x='verified', y='overall', data=df, palette='coolwarm')
plt.title("Rating: Verified vs Unverified")
plt.ylim(4.0, 5.0)
save_fig("06_verified_vs_rating.png")

# -----------------------------------------------------------------------------
# 3. PRE-PROCESSING & SAMPLING
# -----------------------------------------------------------------------------
# Label ground truth: 4,5 -> Positive, 3 -> Neutral, 1,2 -> Negative
df['sentiment'] = df['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral', 2: 'Negative', 1: 'Negative'})

# Merge summary and reviewText
df['clean_text'] = (df['summary'].fillna('') + ' ' + df['reviewText'].fillna('')).str.strip()

# Classical NLP normalizer (stopwords with negations preserved + lemmatization)
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english')) - {'not', 'no', 'nor', 'never', 'neither', 'hardly', 'barely'}

def normalize_text(text):
    text = re.sub(r'http\S+|<.*?>|[^a-zA-Z\s]', ' ', str(text))
    return ' '.join(lemmatizer.lemmatize(w) for w in text.lower().split() if w not in stop_words and len(w) > 1)

df['text_norm'] = df['clean_text'].apply(normalize_text)

# Sample 1,000 reviews (reproducible seed)
sample = df.sample(n=1000, random_state=42).copy().reset_index(drop=True)
print("\nSample sentiment distribution:\n", sample['sentiment'].value_counts())

# -----------------------------------------------------------------------------
# 4. LEXICON MODELING (VADER & TEXTBLOB)
# -----------------------------------------------------------------------------
# VADER: uses raw text with punctuation/casing for sentiment intensity
sia = SentimentIntensityAnalyzer()
def pred_vader(txt):
    score = sia.polarity_scores(str(txt))['compound']
    return 'Positive' if score >= 0.05 else ('Negative' if score <= -0.05 else 'Neutral')

# TextBlob: continuous polarity threshold
def pred_textblob(txt):
    pol = TextBlob(str(txt)).sentiment.polarity
    return 'Positive' if pol > 0.1 else ('Negative' if pol < -0.1 else 'Neutral')

sample['vader_pred'] = sample['clean_text'].apply(pred_vader)
sample['textblob_pred'] = sample['clean_text'].apply(pred_textblob)

# -----------------------------------------------------------------------------
# 5. EVALUATION & METRICS
# -----------------------------------------------------------------------------
labels = ['Negative', 'Neutral', 'Positive']
y_true = sample['sentiment']

v_acc = accuracy_score(y_true, sample['vader_pred'])
tb_acc = accuracy_score(y_true, sample['textblob_pred'])
v_p, v_r, v_f1, _ = precision_recall_fscore_support(y_true, sample['vader_pred'], labels=labels, average='weighted', zero_division=0)
tb_p, tb_r, tb_f1, _ = precision_recall_fscore_support(y_true, sample['textblob_pred'], labels=labels, average='weighted', zero_division=0)

comp_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
    'VADER': [f"{v_acc:.4f}", f"{v_p:.4f}", f"{v_r:.4f}", f"{v_f1:.4f}"],
    'TextBlob': [f"{tb_acc:.4f}", f"{tb_p:.4f}", f"{tb_r:.4f}", f"{tb_f1:.4f}"]
})
print("\n" + "=" * 40 + "\nMODEL COMPARISON\n" + "=" * 40)
print(comp_df.to_string(index=False))

print("\n--- VADER Classification Report ---")
print(classification_report(y_true, sample['vader_pred'], labels=labels, zero_division=0))

print("\n--- TextBlob Classification Report ---")
print(classification_report(y_true, sample['textblob_pred'], labels=labels, zero_division=0))

# Confusion matrices plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
sns.heatmap(confusion_matrix(y_true, sample['vader_pred'], labels=labels), annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax1, cbar=False)
ax1.set_title(f"VADER (Acc: {v_acc:.2%})")
sns.heatmap(confusion_matrix(y_true, sample['textblob_pred'], labels=labels), annot=True, fmt='d', cmap='Purples', xticklabels=labels, yticklabels=labels, ax=ax2, cbar=False)
ax2.set_title(f"TextBlob (Acc: {tb_acc:.2%})")
save_fig("08_confusion_matrices.png")

print(f"\nAll plots saved to ./{PLOTS_DIR}/")
