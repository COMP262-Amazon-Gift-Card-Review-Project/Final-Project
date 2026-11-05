# -*- coding: utf-8 -*-
"""
COMP 262: Natural Language Processing - Group Project - Phase #1
Group: 5 | Dataset: Gift Cards 5-core
"""

import os
import re
import tempfile

# Ensure a writable cache directory for Matplotlib in restricted environments
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'mpl_cache'))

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
# Silent, offline-safe NLTK resource check
for res, pkg in [
    ('corpora/stopwords', 'stopwords'),
    ('corpora/wordnet', 'wordnet'),
    ('corpora/omw-1.4', 'omw-1.4'),
    ('sentiment/vader_lexicon', 'vader_lexicon')
]:
    try:
        nltk.data.find(res)
    except LookupError:
        try:
            nltk.data.find(res + '.zip')
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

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
plt.xlabel("Number of Reviews per Product")
plt.ylabel("Number of Products")
save_fig("02_reviews_per_product.png")

plt.figure(figsize=(7, 4))
plt.hist(df.groupby('reviewerID').size(), bins=25, color='#9b59b6', edgecolor='black')
plt.title("Reviews per User")
plt.xlabel("Number of Reviews per User")
plt.ylabel("Number of Users")
save_fig("03_reviews_per_user.png")

# 2.3 Review Length & Outliers
df['word_count'] = df['reviewText'].fillna('').apply(lambda x: len(str(x).split()))
q1, q3 = df['word_count'].quantile(0.25), df['word_count'].quantile(0.75)
upper_outlier = q3 + 1.5 * (q3 - q1)
print(f"IQR Upper bound: {upper_outlier:.1f} words. Outliers: {(df['word_count'] > upper_outlier).sum()}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.hist(df['word_count'], bins=40, color='#e67e22', edgecolor='black')
ax1.set_title("Distribution of Review Word Counts")
ax1.set_xlabel("Word Count")
ax1.set_ylabel("Number of Reviews")
sns.boxplot(x=df['word_count'], ax=ax2, color='#f39c12')
ax2.set_title("Review Length Boxplot (Outliers)")
ax2.set_xlabel("Word Count")
save_fig("04_review_length_distribution.png")

plt.figure(figsize=(7, 4))
sns.boxplot(x='overall', y='word_count', hue='overall', data=df, palette='Blues', legend=False, showmeans=True)
plt.title("Review Length across Ratings")
plt.xlabel("Rating (Stars)")
plt.ylabel("Word Count")
plt.ylim(0, 150)
save_fig("05_review_length_by_rating.png")

# 2.4 Verified purchase & Duplicates
print(f"Exact duplicates: {df.astype(str).duplicated().sum()} | Dupl texts: {df['reviewText'].dropna().duplicated().sum()}")
plt.figure(figsize=(6, 4))
sns.barplot(x='verified', y='overall', hue='verified', data=df, palette='coolwarm', legend=False)
plt.title("Rating: Verified vs Unverified")
plt.xlabel("Verified Purchase")
plt.ylabel("Average Rating")
plt.ylim(4.0, 5.0)
save_fig("06_verified_vs_rating.png")

# 2.5 Temporal Trends
df['review_year'] = pd.to_datetime(df['unixReviewTime'], unit='s').dt.year
temporal = df.groupby('review_year').agg(reviews=('overall', 'count'), avg_rating=('overall', 'mean'))

fig, ax1 = plt.subplots(figsize=(8, 4))
ax2 = ax1.twinx()
ax1.bar(temporal.index - 0.15, temporal['reviews'], width=0.3, color='#34495e', label='Review Count')
ax2.plot(temporal.index + 0.15, temporal['avg_rating'], color='#e74c3c', marker='o', linewidth=2, label='Avg Rating')
ax1.set_xlabel("Year")
ax1.set_ylabel("Number of Reviews", color='#34495e')
ax2.set_ylabel("Average Rating (Stars)", color='#e74c3c')
ax2.set_ylim(4.5, 5.0)
plt.title("Review Volume and Average Rating Trend")
save_fig("07_temporal_trend.png")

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

# Sample 1,000 reviews (reproducible seed)
sample = df.sample(n=1000, random_state=42).copy().reset_index(drop=True)
print("\nSample sentiment distribution:\n", sample['sentiment'].value_counts())

# Note: VADER and TextBlob perform best on raw text (clean_text) which retains
# punctuation, capitalization, and syntactic context; text_norm demonstrates
# normalized representation per project requirements.
sample['text_norm'] = sample['clean_text'].apply(normalize_text)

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
ax1.set_xlabel("Predicted")
ax1.set_ylabel("True Ground Truth")

sns.heatmap(confusion_matrix(y_true, sample['textblob_pred'], labels=labels), annot=True, fmt='d', cmap='Purples', xticklabels=labels, yticklabels=labels, ax=ax2, cbar=False)
ax2.set_title(f"TextBlob (Acc: {tb_acc:.2%})")
ax2.set_xlabel("Predicted")
ax2.set_ylabel("True Ground Truth")
save_fig("08_confusion_matrices.png")

# Comparison metrics plot
comp_plot = pd.DataFrame({
    'Metric': ['Accuracy', 'Weighted Precision', 'Weighted Recall', 'Weighted F1'],
    'VADER': [v_acc, v_p, v_r, v_f1],
    'TextBlob': [tb_acc, tb_p, tb_r, tb_f1]
}).melt(id_vars='Metric', var_name='Model', value_name='Score')

plt.figure(figsize=(8, 4))
ax = sns.barplot(x='Metric', y='Score', hue='Model', data=comp_plot, palette=['#3498db', '#9b59b6'])
plt.title("Lexicon Models Performance Comparison")
plt.ylim(0, 1.1)
plt.xlabel("Metric")
plt.ylabel("Score")
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h),
                    ha='center', va='bottom', fontsize=9, xytext=(0, 2),
                    textcoords='offset points')
save_fig("09_models_comparison_metrics.png")

print(f"\nAll plots saved to ./{PLOTS_DIR}/")

# -----------------------------------------------------------------------------
# 6. LIVE DEMO
# -----------------------------------------------------------------------------
def test_review(text):
    print(f"\nReview: \"{text}\"")
    print(f"VADER   : {pred_vader(text)} ({sia.polarity_scores(str(text))['compound']:+.4f})")
    print(f"TextBlob: {pred_textblob(text)} ({TextBlob(str(text)).sentiment.polarity:+.4f})")

test_review("This gift card is amazing!")

while True:
    txt = input("\nEnter review to test (or Enter to quit): ").strip()
    if not txt:
        break
    test_review(txt)

