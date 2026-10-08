# -*- coding: utf-8 -*-
"""
COMP 262: Natural Language Processing - Group Project - Phase #1
Group: 5
Dataset: Gift Cards (Amazon Product Review Dataset 5-core)

Phase #1 Deliverables:
1. Dataset Data Exploration (Counts, averages, distributions, relationships, outliers, duplicates)
2. Text Basic Pre-Processing (Labeling, attribute selection & merging, text cleaning, lemmatization)
3. Lexicon Selection & Justification (VADER & TextBlob vs SentiWordNet)
4. Sampling (Random selection of 1,000 reviews)
5. Modeling (Lexicon-based sentiment classifiers: VADER & TextBlob)
6. Testing & Evaluation (Accuracy, Precision, Recall, F1-Score, Confusion Matrices, Comparison Table)
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from textblob import TextBlob
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# -----------------------------------------------------------------------------
# 0. SETUP & DIRECTORIES
# -----------------------------------------------------------------------------
# Ensure required NLTK resources are downloaded
for resource in ['stopwords', 'wordnet', 'omw-1.4', 'punkt', 'punkt_tab', 'vader_lexicon']:
    try:
        nltk.download(resource, quiet=True)
    except Exception as e:
        print(f"Note downloading {resource}: {e}")

# Create output folder for generated plots
PLOTS_DIR = "output_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Set visualization style
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11, 'figure.autolayout': True})

def show_or_save(filename):
    """Saves plot to disk and displays it inline if in Jupyter/Colab, closes if in standalone script."""
    filepath = os.path.join(PLOTS_DIR, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    print(f"  -> Saved figure to: {filepath}")
    try:
        get_ipython()
        plt.show()
    except NameError:
        plt.close()

# -----------------------------------------------------------------------------
# 1. LOADING THE DATASET
# -----------------------------------------------------------------------------
# Support local execution, local gzip, and Google Colab environments
possible_paths = [
    "Gift_Cards_5.json",
    "Gift_Cards_5.json.gz",
    "/content/Gift_Cards_5.json.gz",
    "/content/Gift_Cards_5.json"
]

file_path = None
for path in possible_paths:
    if os.path.exists(path):
        file_path = path
        break

if file_path is None:
    raise FileNotFoundError(
        "Could not find Gift_Cards_5.json or Gift_Cards_5.json.gz. "
        "Please place the file in the project directory."
    )

print(f"Loading dataset from: {file_path}")
df = pd.read_json(file_path, lines=True)

print("=" * 70)
print("DATASET LOADED SUCCESSFULLY")
print(f"Number of rows (reviews): {len(df)}")
print(f"Number of columns: {df.shape[1]}")
print("=" * 70)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
df.info()

print("\n--- Descriptive Summary of All Columns ---")
print(df.describe(include='all'))

# -----------------------------------------------------------------------------
# 2. COMPREHENSIVE DATASET DATA EXPLORATION
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 1: COMPREHENSIVE DATA EXPLORATION")
print("=" * 70)

# 2.1 Basic Counts & Averages
print("\n1.1 Key Dataset Counts & Summary:")
print(f"- Total number of reviews: {len(df)}")
print(f"- Unique products (asin): {df['asin'].nunique()}")
print(f"- Unique reviewers (reviewerID): {df['reviewerID'].nunique()}")
print(f"- Average rating: {df['overall'].mean():.4f}")
print(f"- Median rating: {df['overall'].median():.1f}")
print(f"- Standard deviation of rating: {df['overall'].std():.4f}")

# 2.2 Missing Values Exploration
print("\n1.2 Missing Values Analysis per Attribute:")
missing_df = pd.DataFrame({
    'Missing_Count': df.isnull().sum(),
    'Percentage (%)': (df.isnull().sum() / len(df) * 100).round(2)
})
print(missing_df)

# 2.3 Rating Distribution
rating_counts = df['overall'].value_counts().sort_index()
print("\n1.3 Rating Distribution (1 to 5 stars):")
for star, count in rating_counts.items():
    pct = (count / len(df)) * 100
    print(f"  {star} Stars: {count:5d} reviews ({pct:5.2f}%)")

plt.figure(figsize=(8, 5))
bars = plt.bar(rating_counts.index, rating_counts.values, color='#3498db', edgecolor='black')
plt.title("Distribution of Product Ratings (Gift Cards)", fontsize=14, fontweight='bold')
plt.xlabel("Rating (Stars)", fontsize=12)
plt.ylabel("Number of Reviews", fontsize=12)
plt.xticks([1, 2, 3, 4, 5])
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 30, f"{yval} ({yval/len(df)*100:.1f}%)", ha='center', va='bottom', fontsize=10)
show_or_save("01_rating_distribution.png")

# 2.4 Reviews per Product Distribution
reviews_per_product = df.groupby('asin').size()
print("\n1.4 Reviews per Product Statistics:")
print(reviews_per_product.describe())

print("\nTop 10 Products with Most Reviews:")
print(reviews_per_product.sort_values(ascending=False).head(10))

print("\nBottom 10 Products with Least Reviews:")
print(reviews_per_product.sort_values().head(10))

print(f"- Products with 1-5 reviews: {(reviews_per_product <= 5).sum()} ({(reviews_per_product <= 5).mean()*100:.2f}%)")
print(f"- Products with more than 10 reviews: {(reviews_per_product > 10).sum()} ({(reviews_per_product > 10).mean()*100:.2f}%)")

plt.figure(figsize=(9, 5))
plt.hist(reviews_per_product, bins=30, color='#2ecc71', edgecolor='black')
plt.title("Distribution of Number of Reviews per Product", fontsize=14, fontweight='bold')
plt.xlabel("Number of Reviews", fontsize=12)
plt.ylabel("Number of Products", fontsize=12)
show_or_save("02_reviews_per_product.png")

# 2.5 Reviews per User Distribution
reviews_per_user = df.groupby('reviewerID').size()
print("\n1.5 Reviews per User Statistics:")
print(reviews_per_user.describe())

print("\nTop 10 Most Active Reviewers:")
print(reviews_per_user.sort_values(ascending=False).head(10))

plt.figure(figsize=(9, 5))
plt.hist(reviews_per_user, bins=25, color='#9b59b6', edgecolor='black')
plt.title("Distribution of Reviews per User", fontsize=14, fontweight='bold')
plt.xlabel("Number of Reviews Written", fontsize=12)
plt.ylabel("Number of Users", fontsize=12)
show_or_save("03_reviews_per_user.png")

# 2.6 Review Length Analysis & Outlier Identification
df['review_length_words'] = df['reviewText'].fillna('').apply(lambda x: len(str(x).split()))
df['review_length_chars'] = df['reviewText'].fillna('').apply(lambda x: len(str(x)))

print("\n1.6 Review Length (Words) Summary Statistics:")
print(df['review_length_words'].describe())

# IQR Outlier Detection
Q1 = df['review_length_words'].quantile(0.25)
Q3 = df['review_length_words'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = max(0, Q1 - 1.5 * IQR)
upper_bound = Q3 + 1.5 * IQR

length_outliers = df[(df['review_length_words'] < lower_bound) | (df['review_length_words'] > upper_bound)]
print(f"IQR Outlier Bounds: [{lower_bound:.2f}, {upper_bound:.2f}] words")
print(f"Number of review-length outliers: {len(length_outliers)} ({len(length_outliers)/len(df)*100:.2f}%)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.hist(df['review_length_words'], bins=40, color='#e67e22', edgecolor='black')
ax1.set_title("Distribution of Review Word Counts", fontsize=13, fontweight='bold')
ax1.set_xlabel("Word Count", fontsize=11)
ax1.set_ylabel("Number of Reviews", fontsize=11)

sns.boxplot(x=df['review_length_words'], ax=ax2, color='#f39c12')
ax2.set_title("Boxplot of Review Lengths (Highlighting Outliers)", fontsize=13, fontweight='bold')
ax2.set_xlabel("Word Count", fontsize=11)
show_or_save("04_review_length_distribution.png")

# Top 5 extremely long reviews
print("\nTop 5 Longest Reviews (Outliers):")
print(df.sort_values('review_length_words', ascending=False)[
    ['reviewerID', 'asin', 'overall', 'review_length_words', 'summary']
].head(5))

# 2.7 Duplicate Detection
print("\n1.7 Duplicates Inspection:")
print(f"- Exact duplicate rows across all columns: {df.astype(str).duplicated().sum()}")
print(f"- Duplicate (reviewerID, asin) pairs: {df.duplicated(subset=['reviewerID', 'asin']).sum()}")
print(f"- Duplicate reviewText values: {df['reviewText'].dropna().duplicated().sum()}")

print("\nTop 10 Most Frequent Repeated Review Texts:")
print(df['reviewText'].value_counts().head(10))

# 2.8 Relationship Analysis Across Attributes
print("\n1.8 Relationship Analysis Between Attributes:")

# Relationship A: Rating vs Review Length
rating_length_rel = df.groupby('overall')['review_length_words'].agg(['count', 'mean', 'median', 'std']).round(2)
print("\nReview Length by Star Rating:")
print(rating_length_rel)

plt.figure(figsize=(9, 5))
sns.boxplot(x='overall', y='review_length_words', data=df, palette='Blues', showmeans=True)
plt.title("Review Word Count Across Product Ratings", fontsize=14, fontweight='bold')
plt.xlabel("Rating (Stars)", fontsize=12)
plt.ylabel("Word Count", fontsize=12)
plt.ylim(0, 200)  # limit for visual clarity
show_or_save("05_review_length_by_rating.png")

# Relationship B: Verified Purchase vs Overall Rating
verified_rel = df.groupby('verified')['overall'].agg(['count', 'mean', 'median', 'std']).round(3)
print("\nOverall Rating by Verified Purchase Status:")
print(verified_rel)

plt.figure(figsize=(7, 5))
sns.barplot(x='verified', y='overall', data=df, palette='coolwarm', capsize=0.1)
plt.title("Average Rating: Verified vs Non-Verified Purchases", fontsize=13, fontweight='bold')
plt.xlabel("Verified Purchase", fontsize=11)
plt.ylabel("Average Star Rating", fontsize=11)
plt.ylim(4.0, 5.0)
show_or_save("06_verified_vs_rating.png")

# Relationship C: Temporal Analysis (Review Volume and Rating over Time)
df['review_datetime'] = pd.to_datetime(df['unixReviewTime'], unit='s')
df['review_year'] = df['review_datetime'].dt.year
temporal_stats = df.groupby('review_year').agg(
    Review_Count=('overall', 'count'),
    Average_Rating=('overall', 'mean')
).round(3)
print("\nTemporal Review Volume and Average Rating by Year:")
print(temporal_stats)

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()
ax1.bar(temporal_stats.index - 0.15, temporal_stats['Review_Count'], width=0.3, color='#34495e', label='Review Count')
ax2.plot(temporal_stats.index + 0.15, temporal_stats['Average_Rating'], color='#e74c3c', marker='o', linewidth=2.5, label='Avg Rating')
ax1.set_xlabel("Year", fontsize=12)
ax1.set_ylabel("Number of Reviews", fontsize=12, color='#34495e')
ax2.set_ylabel("Average Rating (Stars)", fontsize=12, color='#e74c3c')
ax2.set_ylim(4.5, 5.0)
plt.title("Gift Card Reviews and Average Rating Trend (2012 - 2018)", fontsize=14, fontweight='bold')
show_or_save("07_temporal_trend.png")

# -----------------------------------------------------------------------------
# 3. TEXT BASIC PRE-PROCESSING & ATTRIBUTE SELECTION
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: TEXT PRE-PROCESSING & ATTRIBUTE SELECTION")
print("=" * 70)

# 3.1 Ground Truth Sentiment Labeling
# Based on project specification:
# Ratings 4, 5: Positive
# Rating 3:    Neutral
# Ratings 1, 2: Negative
def map_rating_to_sentiment(rating):
    if rating in [4, 5]:
        return 'Positive'
    elif rating == 3:
        return 'Neutral'
    elif rating in [1, 2]:
        return 'Negative'
    return np.nan

df['sentiment'] = df['overall'].apply(map_rating_to_sentiment)

print("\n2.1 Ground Truth Sentiment Label Distribution:")
sentiment_counts = df['sentiment'].value_counts()
for sent, count in sentiment_counts.items():
    print(f"  {sent:8s}: {count:5d} ({count/len(df)*100:5.2f}%)")

# 3.2 Attribute Selection & Concatenation Justification
# Justification:
# - 'summary': Contains concise emotional stance (e.g. "Great gift card", "Doesn't work").
# - 'reviewText': Contains descriptive context, details, and qualifiers.
# Combining both gives a complete sentiment signal and prevents null texts when reviewText is missing.
df['clean_text'] = (df['summary'].fillna('') + ' ' + df['reviewText'].fillna('')).str.strip()

# Check for empty combined reviews
empty_count = (df['clean_text'] == '').sum()
print(f"\n2.2 Selected Attributes: 'summary' + 'reviewText' -> 'clean_text'")
print(f"Number of completely empty combined reviews: {empty_count}")

# 3.3 Text Normalization & Preprocessing Functions
lemmatizer = WordNetLemmatizer()
# Preserving negation words so sentiment polarity is not inverted
stop_words = set(stopwords.words('english')) - {'not', 'no', 'nor', 'never', 'neither', 'hardly', 'barely'}

def clean_text_general(text):
    """
    Standard text pre-processing pipeline for classical NLP:
    - Strips HTML tags and URLs
    - Expands common contractions
    - Removes punctuation and special characters
    - Lowercases text
    - Removes stopwords (preserving negations)
    - Lemmatizes words
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Remove HTML and URLs
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # 2. Contractions expansion (common forms)
    text = re.sub(r"won\'t", "will not", text)
    text = re.sub(r"can\'t", "cannot", text)
    text = re.sub(r"n\'t", " not", text)
    text = re.sub(r"\'re", " are", text)
    text = re.sub(r"\'s", " is", text)
    text = re.sub(r"\'d", " would", text)
    text = re.sub(r"\'ll", " will", text)
    text = re.sub(r"\'t", " not", text)
    text = re.sub(r"\'ve", " have", text)
    text = re.sub(r"\'m", " am", text)
    
    # 3. Remove punctuation & non-alphabet characters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # 4. Lowercase and tokenize
    words = text.lower().split()
    
    # 5. Remove stopwords & Lemmatize
    cleaned_words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 1]
    
    return " ".join(cleaned_words)

def clean_text_for_vader(text):
    """
    Minimal pre-processing tailored specifically for VADER:
    - Removes HTML tags and URLs
    - Normalizes excessive whitespace
    - CRITICAL: Preserves punctuation (exclamations, question marks),
      emoticons, and UPPERCASE words, which VADER uses for intensity heuristics.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Apply preprocessing transformations
df['text_for_vader'] = df['clean_text'].apply(clean_text_for_vader)
df['text_normalized'] = df['clean_text'].apply(clean_text_general)

print("\n2.3 Sample Preprocessing Comparison:")
sample_idx = df[df['clean_text'].str.contains('!', regex=False)].index[0]
print(f"Original Raw Text : {df.loc[sample_idx, 'clean_text']}")
print(f"VADER Input Text  : {df.loc[sample_idx, 'text_for_vader']}")
print(f"Normalized NLP Text: {df.loc[sample_idx, 'text_normalized']}")

# -----------------------------------------------------------------------------
# 4. RANDOM SAMPLING (1,000 REVIEWS)
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: RANDOM SAMPLING OF 1,000 REVIEWS")
print("=" * 70)

# Project Requirement: Randomly select 1000 reviews from your dataset
RANDOM_SEED = 42
sample_df = df.sample(n=1000, random_state=RANDOM_SEED).copy().reset_index(drop=True)

print(f"Sample size: {len(sample_df)}")
print("\nSample Ground Truth Sentiment Distribution:")
sample_sent_counts = sample_df['sentiment'].value_counts()
for sent, count in sample_sent_counts.items():
    print(f"  {sent:8s}: {count:4d} ({count/len(sample_df)*100:5.2f}%)")

# -----------------------------------------------------------------------------
# 5. MODELING: LEXICON APPROACH (VADER & TEXTBLOB)
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: MODELING - LEXICON APPROACH")
print("=" * 70)

# Lexicon Selection Justification:
# We studied the 3 assigned packages:
# 1. VADER (Valence Aware Dictionary and sEntiment Reasoner):
#    - Specialized for customer reviews and social media texts.
#    - Accounts for capitalization (e.g. GREAT vs great), exclamation marks, emojis, and booster words.
# 2. TextBlob:
#    - Rule-based sentiment engine providing continuous polarity [-1.0, 1.0] and subjectivity [0.0, 1.0].
#    - Fast, robust, and effective for general domain consumer prose.
# 3. SentiWordNet (Why not chosen as primary):
#    - Requires word sense disambiguation (WSD) and POS tagging for synsets.
#    - Prone to noisy predictions when informal reviews lack complete syntactic structure.

# MODEL 1: VADER Sentiment Intensity Analyzer
vader_analyzer = SentimentIntensityAnalyzer()

def predict_vader_sentiment(text):
    """
    Computes VADER compound score and maps to categorical sentiment:
    - Compound >= 0.05  -> Positive
    - Compound <= -0.05 -> Negative
    - Otherwise         -> Neutral
    """
    scores = vader_analyzer.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        return 'Positive', compound
    elif compound <= -0.05:
        return 'Negative', compound
    else:
        return 'Neutral', compound

vader_results = sample_df['text_for_vader'].apply(predict_vader_sentiment)
sample_df['vader_pred'] = [r[0] for r in vader_results]
sample_df['vader_compound'] = [r[1] for r in vader_results]

# MODEL 2: TextBlob Sentiment Analyzer
def predict_textblob_sentiment(text):
    """
    Computes TextBlob polarity score [-1.0 to 1.0] and maps to sentiment:
    - Polarity > 0.1   -> Positive
    - Polarity < -0.1  -> Negative
    - Otherwise        -> Neutral
    """
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return 'Positive', polarity
    elif polarity < -0.1:
        return 'Negative', polarity
    else:
        return 'Neutral', polarity

textblob_results = sample_df['clean_text'].apply(predict_textblob_sentiment)
sample_df['textblob_pred'] = [r[0] for r in textblob_results]
sample_df['textblob_polarity'] = [r[1] for r in textblob_results]

print("\nModel predictions completed for all 1,000 samples.")
print("\nVADER Predicted Distribution:")
print(sample_df['vader_pred'].value_counts())

print("\nTextBlob Predicted Distribution:")
print(sample_df['textblob_pred'].value_counts())

# -----------------------------------------------------------------------------
# 6. TESTING, VALIDATION & COMPARISON
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: TESTING, VALIDATION & COMPARISON")
print("=" * 70)

labels_order = ['Negative', 'Neutral', 'Positive']
y_true = sample_df['sentiment']

# 6.1 Performance Metrics Calculation
vader_acc = accuracy_score(y_true, sample_df['vader_pred'])
tb_acc = accuracy_score(y_true, sample_df['textblob_pred'])

vader_p_macro, vader_r_macro, vader_f1_macro, _ = precision_recall_fscore_support(
    y_true, sample_df['vader_pred'], labels=labels_order, average='macro', zero_division=0
)
vader_p_wt, vader_r_wt, vader_f1_wt, _ = precision_recall_fscore_support(
    y_true, sample_df['vader_pred'], labels=labels_order, average='weighted', zero_division=0
)

tb_p_macro, tb_r_macro, tb_f1_macro, _ = precision_recall_fscore_support(
    y_true, sample_df['textblob_pred'], labels=labels_order, average='macro', zero_division=0
)
tb_p_wt, tb_r_wt, tb_f1_wt, _ = precision_recall_fscore_support(
    y_true, sample_df['textblob_pred'], labels=labels_order, average='weighted', zero_division=0
)

# 6.2 Comparison Table
comparison_table = pd.DataFrame({
    'Metric': [
        'Accuracy',
        'Precision (Macro)',
        'Recall (Macro)',
        'F1-Score (Macro)',
        'Precision (Weighted)',
        'Recall (Weighted)',
        'F1-Score (Weighted)'
    ],
    'VADER': [
        f"{vader_acc:.4f}",
        f"{vader_p_macro:.4f}",
        f"{vader_r_macro:.4f}",
        f"{vader_f1_macro:.4f}",
        f"{vader_p_wt:.4f}",
        f"{vader_r_wt:.4f}",
        f"{vader_f1_wt:.4f}"
    ],
    'TextBlob': [
        f"{tb_acc:.4f}",
        f"{tb_p_macro:.4f}",
        f"{tb_r_macro:.4f}",
        f"{tb_f1_macro:.4f}",
        f"{tb_p_wt:.4f}",
        f"{tb_r_wt:.4f}",
        f"{tb_f1_wt:.4f}"
    ]
})

print("\n--- MODEL COMPARISON TABLE ---")
print(comparison_table.to_string(index=False))

# 6.3 Detailed Classification Reports
print("\n--- VADER Classification Report ---")
print(classification_report(y_true, sample_df['vader_pred'], labels=labels_order, zero_division=0))

print("\n--- TextBlob Classification Report ---")
print(classification_report(y_true, sample_df['textblob_pred'], labels=labels_order, zero_division=0))

# 6.4 Confusion Matrix Visualizations
vader_cm = confusion_matrix(y_true, sample_df['vader_pred'], labels=labels_order)
tb_cm = confusion_matrix(y_true, sample_df['textblob_pred'], labels=labels_order)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(vader_cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=labels_order, yticklabels=labels_order, cbar=False)
ax1.set_title(f"VADER Confusion Matrix\nAccuracy: {vader_acc:.2%}", fontsize=13, fontweight='bold')
ax1.set_xlabel("Predicted Label", fontsize=11)
ax1.set_ylabel("True Ground Truth Label", fontsize=11)

sns.heatmap(tb_cm, annot=True, fmt='d', cmap='Purples', ax=ax2,
            xticklabels=labels_order, yticklabels=labels_order, cbar=False)
ax2.set_title(f"TextBlob Confusion Matrix\nAccuracy: {tb_acc:.2%}", fontsize=13, fontweight='bold')
ax2.set_xlabel("Predicted Label", fontsize=11)
ax2.set_ylabel("True Ground Truth Label", fontsize=11)

show_or_save("08_confusion_matrices.png")

# 6.5 Summary Metrics Bar Chart
metrics_names = ['Accuracy', 'Macro Precision', 'Macro Recall', 'Macro F1', 'Weighted F1']
vader_vals = [vader_acc, vader_p_macro, vader_r_macro, vader_f1_macro, vader_f1_wt]
tb_vals = [tb_acc, tb_p_macro, tb_r_macro, tb_f1_macro, tb_f1_wt]

x = np.arange(len(metrics_names))
width = 0.35

plt.figure(figsize=(10, 5))
plt.bar(x - width/2, vader_vals, width, label='VADER', color='#2980b9')
plt.bar(x + width/2, tb_vals, width, label='TextBlob', color='#8e44ad')
plt.title("Lexicon Models Performance Comparison", fontsize=14, fontweight='bold')
plt.ylabel("Score", fontsize=12)
plt.xticks(x, metrics_names, fontsize=11)
plt.ylim(0, 1.1)
plt.legend(fontsize=11)
for i in range(len(metrics_names)):
    plt.text(i - width/2, vader_vals[i] + 0.02, f"{vader_vals[i]:.2f}", ha='center', fontsize=9)
    plt.text(i + width/2, tb_vals[i] + 0.02, f"{tb_vals[i]:.2f}", ha='center', fontsize=9)
show_or_save("09_models_comparison_metrics.png")

# -----------------------------------------------------------------------------
# 7. QUALITATIVE ERROR ANALYSIS & INSIGHTS
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6: ERROR & MISCLASSIFICATION ANALYSIS")
print("=" * 70)

# Reviews where VADER was Correct and TextBlob Failed
vader_correct_tb_wrong = sample_df[
    (sample_df['vader_pred'] == sample_df['sentiment']) &
    (sample_df['textblob_pred'] != sample_df['sentiment'])
][['clean_text', 'sentiment', 'vader_pred', 'textblob_pred', 'vader_compound', 'textblob_polarity']]

print(f"\nReviews where VADER was CORRECT but TextBlob FAILED (Total: {len(vader_correct_tb_wrong)}):")
for idx, row in vader_correct_tb_wrong.head(3).iterrows():
    print(f"\n- Text: \"{row['clean_text']}\"")
    print(f"  Ground Truth: {row['sentiment']} | VADER: {row['vader_pred']} (compound: {row['vader_compound']:.2f}) | TextBlob: {row['textblob_pred']} (polarity: {row['textblob_polarity']:.2f})")

# Reviews where Both Models Failed
both_failed = sample_df[
    (sample_df['vader_pred'] != sample_df['sentiment']) &
    (sample_df['textblob_pred'] != sample_df['sentiment'])
][['clean_text', 'sentiment', 'vader_pred', 'textblob_pred', 'vader_compound', 'textblob_polarity']]

print(f"\nReviews where BOTH Models FAILED (Total: {len(both_failed)}):")
for idx, row in both_failed.head(3).iterrows():
    print(f"\n- Text: \"{row['clean_text']}\"")
    print(f"  Ground Truth: {row['sentiment']} | VADER: {row['vader_pred']} | TextBlob: {row['textblob_pred']}")

print("\n" + "=" * 70)
print("PHASE #1 ANALYSIS COMPLETE - ALL DELIVERABLES GENERATED")
print(f"All evaluation plots have been saved to the folder: '{PLOTS_DIR}'")
print("=" * 70)
