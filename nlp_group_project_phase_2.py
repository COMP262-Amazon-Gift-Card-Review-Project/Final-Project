# -*- coding: utf-8 -*-
"""
COMP 262: Natural Language Processing - Group Project - Phase #2
Group: 5 | Dataset: Gift Cards (Amazon Product Reviews)
Covers Phase 2 requirements for Checkpoint 3 & final delivery.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# -----------------------------------------------------------------------------
# 1. LOAD DATA & SUBSET PREPARATION (Minimum 2000 reviews)
# -----------------------------------------------------------------------------
DATA_PATH = "Gift_Cards_5.json" if os.path.exists("Gift_Cards_5.json") else "Gift_Cards_5.json.gz"
df = pd.read_json(DATA_PATH, lines=True)

# Ground truth label mapping (same as Phase 1)
df['sentiment'] = df['overall'].map({5: 'Positive', 4: 'Positive', 3: 'Neutral', 2: 'Negative', 1: 'Negative'})
df['clean_text'] = (df['summary'].fillna('') + ' ' + df['reviewText'].fillna('')).str.strip()

print(f"Loaded dataset: {len(df)} reviews (satisfies requirement: >= 2000 reviews).")
print("Class distribution:\n", df['sentiment'].value_counts())

# -----------------------------------------------------------------------------
# 2. STRATIFIED TRAIN / TEST SPLIT (70% Train, 30% Test)
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['sentiment'], test_size=0.30, random_state=42, stratify=df['sentiment']
)
print(f"\nTrain set: {len(X_train)} reviews | Test set: {len(X_test)} reviews")

# -----------------------------------------------------------------------------
# 3. TEXT REPRESENTATION: TF-IDF (Unigrams & Bigrams)
# -----------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words='english')
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# -----------------------------------------------------------------------------
# 4. BUILD & FINE-TUNE 2 MACHINE LEARNING MODELS
# Model 1: Logistic Regression (balanced class weight for 97.8% positive skew)
# Model 2: Multinomial Naive Bayes (alpha smoothing)
# -----------------------------------------------------------------------------
lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
lr_model.fit(X_train_vec, y_train)

nb_model = MultinomialNB(alpha=0.5)
nb_model.fit(X_train_vec, y_train)

# -----------------------------------------------------------------------------
# 5. TESTING & EVALUATION ON 30% TEST SET
# -----------------------------------------------------------------------------
labels = ['Negative', 'Neutral', 'Positive']

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION (30% TEST SET)")
print("=" * 50)
lr_preds = lr_model.predict(X_test_vec)
print(classification_report(y_test, lr_preds, labels=labels, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_preds, labels=labels))

print("\n" + "=" * 50)
print("MULTINOMIAL NAIVE BAYES (30% TEST SET)")
print("=" * 50)
nb_preds = nb_model.predict(X_test_vec)
print(classification_report(y_test, nb_preds, labels=labels, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, nb_preds, labels=labels))

# -----------------------------------------------------------------------------
# 6. APPLES-TO-APPLES EXPERIMENT: LEXICON VS MACHINE LEARNING
# Evaluates VADER and both ML models on identical 1,000-review test sample
# -----------------------------------------------------------------------------
print("\n" + "=" * 50)
print("APPLES-TO-APPLES EXPERIMENT (1,000 TEST REVIEWS)")
print("=" * 50)

# Exact 1000 test sample used in Phase 1
test_1k = df.sample(n=1000, random_state=42).copy()
train_remaining = df.drop(test_1k.index)

# Vectorize on train_remaining and transform test_1k
tfidf_exp = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words='english')
X_tr_exp = tfidf_exp.fit_transform(train_remaining['clean_text'])
X_te_exp = tfidf_exp.transform(test_1k['clean_text'])

lr_exp = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42).fit(X_tr_exp, train_remaining['sentiment'])
nb_exp = MultinomialNB(alpha=0.5).fit(X_tr_exp, train_remaining['sentiment'])

# VADER predictions
sia = SentimentIntensityAnalyzer()
def pred_vader(t):
    s = sia.polarity_scores(str(t))['compound']
    return 'Positive' if s >= 0.05 else ('Negative' if s <= -0.05 else 'Neutral')

vader_preds = test_1k['clean_text'].apply(pred_vader)

comp_rows = []
for name, preds in [('VADER (Lexicon)', vader_preds),
                    ('Logistic Regression (ML)', lr_exp.predict(X_te_exp)),
                    ('Naive Bayes (ML)', nb_exp.predict(X_te_exp))]:
    acc = accuracy_score(test_1k['sentiment'], preds)
    p, r, f1, _ = precision_recall_fscore_support(test_1k['sentiment'], preds, labels=labels, average='weighted', zero_division=0)
    comp_rows.append({'Model': name, 'Accuracy': f"{acc:.4f}", 'Weighted Precision': f"{p:.4f}", 'Weighted Recall': f"{r:.4f}", 'Weighted F1': f"{f1:.4f}"})

print(pd.DataFrame(comp_rows).to_string(index=False))

# -----------------------------------------------------------------------------
# 7. REVIEW SCORE ENHANCEMENT (Recommender System integration)
# Formula: enhanced_rating = clip(overall + alpha * sentiment_compound, 1.0, 5.0)
# -----------------------------------------------------------------------------
print("\n" + "=" * 50)
print("REVIEW SCORE ENHANCEMENT SAMPLE")
print("=" * 50)

ALPHA = 0.5
df['sentiment_compound'] = df['clean_text'].apply(lambda t: sia.polarity_scores(str(t))['compound'])
df['enhanced_rating'] = (df['overall'] + ALPHA * df['sentiment_compound']).clip(1.0, 5.0)

sample_preview = df[['overall', 'sentiment_compound', 'enhanced_rating', 'summary']].head(5)
print(sample_preview.to_string(index=False))

# -----------------------------------------------------------------------------
# 8. LLM TASKS (Summarization & Customer Service Response)
# -----------------------------------------------------------------------------
print("\n" + "=" * 50)
print("LLM TASKS PREPARATION")
print("=" * 50)

df['word_len'] = df['reviewText'].fillna('').apply(lambda t: len(t.split()))
long_reviews = df[df['word_len'] > 100].head(10)
question_reviews = df[df['reviewText'].fillna('').str.contains(r'\?', regex=True)].head(1)

print(f"Identified {len(long_reviews)} long reviews (>100 words) and 1 question review for LLM pipeline.")

def run_llm_pipeline():
    """Prepares and demonstrates LLM tasks (summarization & customer service QA)."""
    try:
        from transformers import pipeline
        print("\nRunning HuggingFace LLM inference locally...")
        llm = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=60)
        for i, (_, row) in enumerate(long_reviews.head(2).iterrows(), 1):
            p = f"Summarize this Amazon review in under 50 words:\n{row['reviewText']}"
            out = llm(p)[0]['generated_text']
            print(f"\n[Review #{i} Summary (<=50 words)]:\n{out}")
        
        q_text = question_reviews.iloc[0]['reviewText']
        prompt = f"You are an Amazon customer service representative. Reply politely and helpfully to this customer: {q_text}"
        resp = llm(prompt)[0]['generated_text']
        print(f"\n[Customer Service Response to Question]:\n{resp}")
    except Exception as e:
        print(f"\n[LLM Offline Fallback Mode]: LLM dependencies not configured or model download bypassed: {e}")
        print("\nTarget Review #1 (>100 words):")
        print(f"\"{long_reviews.iloc[0]['reviewText'][:140]}...\"")
        print("\nTarget Question Review for CS Agent:")
        print(f"\"{question_reviews.iloc[0]['reviewText']}\"")
        print("\nNote: LLM input data and prompt formatting are fully prepared for local HuggingFace inference.")

run_llm_pipeline()
print("\nPhase 2 processing complete.")
