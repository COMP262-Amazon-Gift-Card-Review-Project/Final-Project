# COMP 262: Natural Language Processing and Recommender Systems
## Project Phase #1 Report: Lexicon-Based Sentiment Analysis on Amazon Reviews
**Course:** COMP 262 — Natural Language Processing  
**Semester:** Winter 2024 / Centennial College  
**Group Number:** 5  
**Assigned Dataset:** Amazon Gift Cards (`Gift_Cards_5.json.gz`)  
**Publisher Reference:** Ni, J., Li, J., & McAuley, J. (2019). *Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects*. EMNLP-IJCNLP.  

---

## Table of Contents
1. [Executive Summary & Introduction](#1-executive-summary--introduction)
2. [Dataset Description & Comprehensive Exploratory Data Analysis (EDA)](#2-dataset-description--comprehensive-exploratory-data-analysis-eda)
   - 2.1 Overview & Key Counts
   - 2.2 Complete Attribute Inventory & Missing Value Analysis
   - 2.3 Product & Reviewer Distribution Analysis
   - 2.4 Review Length & Statistical Outlier Identification (IQR)
   - 2.5 Duplicate Inspection
   - 2.6 Multi-Attribute Relationship Analysis
3. [Text Basic Pre-Processing & Attribute Selection](#3-text-basic-pre-processing--attribute-selection)
   - 3.1 Ground Truth Sentiment Labeling
   - 3.2 Attribute Selection & Concatenation Justification
   - 3.3 Text Normalization & Cleaning Pipeline
   - 3.4 Tailored Pre-Processing for Distinct Lexicon Models
4. [Study and Selection of Lexicon Packages](#4-study-and-selection-of-lexicon-packages)
   - 4.1 Comparative Evaluation: VADER, TextBlob, and SentiWordNet
   - 4.2 Selection Justification
5. [Sampling Strategy (1,000 Reviews)](#5-sampling-strategy-1000-reviews)
6. [Lexicon Sentiment Modeling & Implementation](#6-lexicon-sentiment-modeling--implementation)
   - 6.1 Model 1: VADER (SentimentIntensityAnalyzer)
   - 6.2 Model 2: TextBlob Sentiment Engine
7. [Testing, Validation & Comprehensive Comparative Results](#7-testing-validation--comprehensive-comparative-results)
   - 7.1 Quantitative Evaluation Metrics
   - 7.2 Confusion Matrix Heatmap Analysis
   - 7.3 Detailed Classification Reports
8. [Qualitative Error Analysis & Discussion](#8-qualitative-error-analysis--discussion)
   - 8.1 Strengths of VADER over TextBlob
   - 8.2 Shared Failure Modes & The Neutral Sentiment Challenge
   - 8.3 Impact of Class Imbalance
9. [Conclusions & Roadmap for Phase #2](#9-conclusions--roadmap-for-phase-2)
10. [Assumptions & Limitations](#10-assumptions--limitations)
11. [References](#11-references)
12. [Appendix 1: Project Plan](#appendix-1-project-plan)
13. [Appendix 2: Team Meeting Register](#appendix-2-team-meeting-register)

---

## 1. Executive Summary & Introduction
The goal of this project is to design, implement, and benchmark an automated sentiment analysis pipeline for customer product reviews from the Amazon eCommerce platform. As designated for Group 5, our assigned product category is **Gift Cards** (5-core subset).

Phase #1 focuses on two fundamental milestones:
1. **In-depth Exploratory Data Analysis (EDA):** Establishing statistical baselines across all 12 attributes, investigating distributions, uncovering relationships between user purchasing behavior and review patterns, and addressing text length outliers.
2. **Lexicon-Based Modeling:** Formulating a robust text pre-processing and sentiment classification architecture using rule-based and lexicon packages (VADER and TextBlob) on a representative sample of 1,000 reviews, validated against ground-truth ratings.

Our findings establish that while customer sentiment in the Gift Cards category is overwhelmingly positive (97.78% 4- and 5-star ratings), lexicon approaches exhibit distinct behavioral strengths: VADER achieved **86.50% overall accuracy** and an **F1-Score (weighted) of 0.9120**, significantly outperforming TextBlob (**77.10% accuracy**, **0.8552 weighted F1-score**), primarily due to VADER's heuristic sensitivity to exclamation marks, capitalizations, and review-specific polarity modifiers.

---

## 2. Dataset Description & Comprehensive Exploratory Data Analysis (EDA)

### 2.1 Overview & Key Counts
The dataset analyzed is the 5-core subset of Amazon Gift Card reviews, where every reviewer and product has at least 5 reviews.
- **Total Reviews:** 2,972
- **Unique Products (`asin`):** 148
- **Unique Reviewers (`reviewerID`):** 1,288
- **Mean Product Rating:** 4.8853 (Std Dev: 0.4851, Median: 5.0)

### 2.2 Complete Attribute Inventory & Missing Value Analysis
The dataset contains 12 attributes. A full missing value audit was performed:

| Attribute | Data Type | Meaning / Purpose | Missing Count | Missing % |
|:---|:---|:---|:---|:---|
| `overall` | float64 | Rating assigned by reviewer (1.0 to 5.0 stars) | 0 | 0.00% |
| `verified` | bool | Boolean indicating whether purchase was verified by Amazon | 0 | 0.00% |
| `reviewTime` | string | Formatted date string (e.g., "05 1, 2017") | 0 | 0.00% |
| `reviewerID` | string | Unique alphanumeric identifier of customer | 0 | 0.00% |
| `asin` | string | Amazon Standard Identification Number of product | 0 | 0.00% |
| `style` | dict / str | Metadata regarding gift card design, denomination, delivery | 2,108 | 70.93% |
| `reviewerName`| string | Display name of reviewer | 0 | 0.00% |
| `reviewText` | string | Body text of the customer review | 6 | 0.20% |
| `summary` | string | Headline / summary title of review | 0 | 0.00% |
| `unixReviewTime`| int64 | Epoch timestamp of review submission | 0 | 0.00% |
| `vote` | float64 | Number of helpful votes given by other shoppers | 2,764 | 93.00% |
| `image` | list | URLs of customer-submitted product images | 2,960 | 99.60% |

*Key finding:* Critical review text fields (`reviewText` and `summary`) are almost 100% populated (only 6 reviews lack body text, while all 2,972 have a summary). The `vote` column has 93% missing values, representing reviews with 0 helpful votes.

### 2.3 Product & Reviewer Distribution Analysis
- **Reviews per Product:**
  - Range: 5 to 191 reviews per product.
  - Mean: 20.08 reviews; Median: 13.0 reviews.
  - 16.89% of products have 1–5 reviews; 60.14% have over 10 reviews.
  - The top 3 products alone account for over 450 total reviews.
- **Reviews per User:**
  - Range: 1 to 21 reviews per user.
  - Mean: 2.31 reviews; Median: 2.0 reviews.
  - The vast majority of users purchased and reviewed between 1 and 3 gift cards.

### 2.4 Review Length & Statistical Outlier Identification (IQR)
Review length was computed based on word count:
- **Min:** 0 words | **25th Percentile:** 2 words | **Median:** 5 words | **Mean:** 12.79 words | **75th Percentile:** 14 words | **Max:** 461 words
- **Interquartile Range (IQR):**
  $$\text{IQR} = Q3 - Q1 = 14.0 - 2.0 = 12.0 \text{ words}$$
  $$\text{Upper Bound} = Q3 + 1.5 \times \text{IQR} = 14.0 + 18.0 = 32.0 \text{ words}$$
- **Outliers Identified:** 252 reviews (8.48%) contain more than 32 words.
- Extreme outliers (>100 words) almost exclusively represent dispute reports or complex customer service narratives regarding delivery delays, fraudulent redemptions, or denomination activation failures.

### 2.5 Duplicate Inspection
- **Exact duplicate rows across all 12 columns:** 0 (none).
- **Duplicate `(reviewerID, asin)` pairs:** 7 (reviewers who updated or submitted multiple reviews on the same gift card).
- **Duplicate `reviewText` occurrences:** 1,029 reviews.
  - Analysis revealed that these are not fraudulent spam, but rather frequent short positive customer phrases: *"great"* (35 times), *"Great gift"* (34 times), *"Gift"* (27 times), *"fast delivery and card worked"* (21 times), *"good"* (21 times).

### 2.6 Multi-Attribute Relationship Analysis
1. **Review Word Count vs. Star Rating:**
   - **1-Star Reviews:** Mean length = **45.73 words** (Median: 19.0)
   - **2-Star Reviews:** Mean length = **45.09 words** (Median: 49.0)
   - **3-Star Reviews:** Mean length = **23.82 words** (Median: 12.0)
   - **4-Star Reviews:** Mean length = **17.68 words** (Median: 7.0)
   - **5-Star Reviews:** Mean length = **11.99 words** (Median: 5.0)
   *Insight:* Unhappy customers write significantly longer explanations detailing what went wrong with their order (nearly 4x longer on average than satisfied buyers).
2. **Verified Purchase vs. Rating:**
   - Verified purchases: Mean rating = **4.890** (Std: 0.458) across 2,838 reviews.
   - Non-verified purchases: Mean rating = **4.776** (Std: 0.873) across 134 reviews.
   *Insight:* Non-verified purchases demonstrate twice the variance and a noticeably lower rating floor.
3. **Temporal Trend (2012 to 2018):**
   - Review volume accelerated dramatically from 2014 (187 reviews) to peaks in 2016 (947 reviews) and 2017 (1,007 reviews), with consistent average ratings remaining between 4.83 and 4.91 stars.

---

## 3. Text Basic Pre-Processing & Attribute Selection

### 3.1 Ground Truth Sentiment Labeling
In accordance with project guidelines, reviews were mapped into three discrete classes based on product rating:
- **Positive:** Ratings 4 and 5 $\rightarrow$ 2,906 reviews (**97.78%**)
- **Neutral:** Rating 3 $\rightarrow$ 33 reviews (**1.11%**)
- **Negative:** Ratings 1 and 2 $\rightarrow$ 33 reviews (**1.11%**)

### 3.2 Attribute Selection & Concatenation Justification
We selected and combined two textual attributes: `summary` and `reviewText`.
$$\text{clean\_text} = \text{summary} + \text{" "} + \text{reviewText}$$
**Justification:**
1. The `summary` field acts as the emotional headline (e.g., *"Worst purchase ever! Empty card."* or *"Loved the gift tin"*). It captures the customer's sentiment stance with high density.
2. The `reviewText` provides supporting narrative, specific qualifiers, and context.
3. Combining both resolves the 6 missing values in `reviewText` (because all 2,972 rows possess a non-null `summary`), yielding 0 empty review entries.

### 3.3 Text Normalization & Cleaning Pipeline
Our classical NLP pre-processing pipeline consists of:
1. **HTML & URL Stripping:** Eliminating artifacts using regular expressions (`<.*?>`, `http\S+`).
2. **Contraction Expansion:** Expanding negative contractions (e.g., *won't* $\rightarrow$ *will not*, *can't* $\rightarrow$ *cannot*, *didn't* $\rightarrow$ *did not*) so that explicit negation words are preserved.
3. **Punctuation & Character Removal:** Stripping special symbols while retaining alphabetical tokens.
4. **Lowercasing & Tokenization:** Standardizing case.
5. **Selective Stopword Removal:** Standard NLTK English stopwords were pruned, but **negation words** (`not`, `no`, `nor`, `never`, `neither`, `hardly`, `barely`) were explicitly preserved to avoid inverting polarity.
6. **Lemmatization:** Reducing tokens to base dictionary forms using NLTK `WordNetLemmatizer`.

### 3.4 Tailored Pre-Processing for Distinct Lexicon Models
A critical heuristic finding in NLP is that different lexicon algorithms require distinct input formats:
- **For VADER:** Aggressive pre-processing (such as lowercasing and stripping punctuation) significantly **harms** VADER's rule engine. VADER relies on:
  - Exclamation points (e.g., *"Great!"* is more positive than *"Great"*).
  - All-caps capitalization (e.g., *"LOVED IT"* expresses higher intensity).
  - Emoticons and emojis.
  *Therefore, VADER received clean raw text with HTML stripped, but casing and punctuation preserved.*
- **For TextBlob / Classical models:** Normalized, lowercased, and cleaned text was utilized.

---

## 4. Study and Selection of Lexicon Packages

### 4.1 Comparative Evaluation: VADER, TextBlob, and SentiWordNet
We evaluated the three candidate packages:
1. **VADER (Valence Aware Dictionary and sEntiment Reasoner):**
   - Specially constructed for social media and consumer review text.
   - Employs a hand-curated gold-standard sentiment lexicon combining polarity scores with 5 generalizable grammatical/syntactical heuristic rules (degree modifiers, capitalization, punctuation, contrastive conjunctions *"but"*, and tri-gram negation).
2. **TextBlob:**
   - Built on Pattern's sentiment lexicon.
   - Averages polarity scores of recognized adjectives and adverbs to produce continuous polarity $[-1.0, 1.0]$ and subjectivity $[0.0, 1.0]$.
   - Computationally lightweight and widely utilized for general domain text.
3. **SentiWordNet:**
   - Extension of WordNet assigning positivity, negativity, and objectivity scores to individual synsets.
   - **Limitations for this task:** Requires explicit Part-of-Speech (POS) tagging and Word Sense Disambiguation (WSD). On short, colloquial eCommerce reviews without full syntactic parse trees, SentiWordNet often selects incorrect synsets, leading to noisy and degraded classifications.

### 4.2 Selection Justification
We selected **VADER** and **TextBlob** because:
- Customer gift card reviews are predominantly short, informal expressions where tone, punctuation, and capitalization convey essential emotional intensity.
- VADER is natively tuned to this domain.
- TextBlob provides a robust comparative baseline utilizing continuous polarity thresholds.

---

## 5. Sampling Strategy (1,000 Reviews)
Per project guidelines: *"Randomly select 1000 reviews from your dataset."*
We performed random sampling using a fixed pseudo-random seed (`random_state=42`) for full scientific reproducibility:
- **Sample Size:** 1,000 reviews
- **Sample Distribution:**
  - **Positive:** 977 (97.70%)
  - **Negative:** 13 (1.30%)
  - **Neutral:** 10 (1.00%)
The sample perfectly mirrors the underlying population distribution of the Gift Cards category (97.78% positive, 1.11% negative, 1.11% neutral).

---

## 6. Lexicon Sentiment Modeling & Implementation

### 6.1 Model 1: VADER (SentimentIntensityAnalyzer)
VADER computes a normalized compound score ranging from $-1.0$ (most extreme negative) to $+1.0$ (most extreme positive). We implemented the standard threshold heuristic:
$$\text{Sentiment} = \begin{cases} \text{Positive}, & \text{if } \text{compound} \ge 0.05 \\ \text{Negative}, & \text{if } \text{compound} \le -0.05 \\ \text{Neutral}, & \text{otherwise } (-0.05 < \text{compound} < 0.05) \end{cases}$$

### 6.2 Model 2: TextBlob Sentiment Engine
TextBlob outputs a continuous polarity score in $[-1.0, 1.0]$. To establish a reliable 3-class boundary:
$$\text{Sentiment} = \begin{cases} \text{Positive}, & \text{if } \text{polarity} > 0.10 \\ \text{Negative}, & \text{if } \text{polarity} < -0.10 \\ \text{Neutral}, & \text{otherwise } (-0.10 \le \text{polarity} \le 0.10) \end{cases}$$

---

## 7. Testing, Validation & Comprehensive Comparative Results

### 7.1 Quantitative Evaluation Metrics
Both models were evaluated on the exact same 1,000 sample reviews against the ground-truth rating labels:

| Metric | VADER | TextBlob | Winner |
|:---|:---:|:---:|:---:|
| **Overall Accuracy** | **0.8650 (86.50%)** | 0.7710 (77.10%) | **VADER (+9.40%)** |
| **Precision (Weighted)** | 0.9667 | **0.9691** | TextBlob |
| **Recall (Weighted)** | **0.8650** | 0.7710 | **VADER** |
| **F1-Score (Weighted)** | **0.9120** | 0.8552 | **VADER (+5.68%)** |
| **Precision (Macro)** | 0.4092 | **0.4208** | TextBlob |
| **Recall (Macro)** | 0.4722 | **0.5798** | TextBlob |
| **F1-Score (Macro)** | **0.4208** | 0.4137 | **VADER** |

### 7.2 Detailed Classification Reports

#### VADER Classification Report
```
              precision    recall  f1-score   support

    Negative       0.24      0.54      0.33        13
     Neutral       0.00      0.00      0.00        10
    Positive       0.99      0.88      0.93       977

    accuracy                           0.86      1000
   macro avg       0.41      0.47      0.42      1000
weighted avg       0.97      0.86      0.91      1000
```

#### TextBlob Classification Report
```
              precision    recall  f1-score   support

    Negative       0.25      0.46      0.32        13
     Neutral       0.02      0.50      0.05        10
    Positive       0.99      0.78      0.87       977

    accuracy                           0.77      1000
   macro avg       0.42      0.58      0.41      1000
weighted avg       0.97      0.77      0.86      1000
```

### 7.3 Confusion Matrix Heatmap Analysis
- **VADER:** Successfully identified 863 out of 977 positive reviews (88.3% recall), 7 out of 13 negative reviews (53.8% recall), and misclassified 10 neutral reviews as either positive or neutral.
- **TextBlob:** Predicted 762 out of 977 positive reviews (78.0% recall), predicting 207 reviews as Neutral (frequently misattributing purely factual positive statements like *"card arrived on time"* as neutral).

---

## 8. Qualitative Error Analysis & Discussion

### 8.1 Strengths of VADER over TextBlob
In 137 reviews, VADER correctly classified positive reviews that TextBlob incorrectly flagged as neutral:
- Example: *"Five Stars This was the cutest box."*
  - VADER compound: `+0.59` $\rightarrow$ **Positive** (detected *"cutest"* and *"Five Stars"*).
  - TextBlob polarity: `0.00` $\rightarrow$ **Neutral** (failed to score *"cutest"* without comparative lexicon mapping).
- Example: *"Always a good gift option How can you go wrong with a gift card..."*
  - VADER compound: `+0.68` $\rightarrow$ **Positive**.
  - TextBlob polarity: `0.10` $\rightarrow$ **Neutral** (threshold cutoff).

### 8.2 Shared Failure Modes & The Neutral Sentiment Challenge
In 92 reviews, both models failed:
- **Factual Satisfaction:** Customer reviews such as *"Five Stars Item as described, arrived on time."* or *"worked as intended"* carry 5-star ratings, but contain purely objective, functional prose without emotive sentiment adjectives. Both models scored compound/polarity near zero.
- **Subtle / Mixed 3-Star Reviews:** Neutral reviews (e.g., *"It's okay, nothing special"*) were frequently mapped to weak positive or weak negative because lexicon rules struggle to balance mild criticisms against functional satisfaction.

### 8.3 Impact of Extreme Class Imbalance
The Gift Cards dataset exhibits severe class imbalance (97.78% positive). While weighted metrics remain exceptionally strong (>91% F1 for VADER), macro metrics reflect the difficulty of classifying the small minority classes (13 negative and 10 neutral reviews). This insight directly justifies the need for **supervised machine learning models with class weighting / resampling in Phase #2**.

---

## 9. Conclusions & Roadmap for Phase #2

### Key Conclusions:
1. **EDA Success:** All 12 attributes have been thoroughly explored. A key finding is that negative reviews are 4x longer than positive reviews, indicating that dissatisfied customers write extensive post-mortems.
2. **Pre-Processing Validation:** Combining `summary` and `reviewText` resolved all null entries and enhanced context. Preserving casing/punctuation for VADER proved essential to maximize intensity scoring.
3. **Lexicon Superiority:** VADER outperforms TextBlob across overall accuracy (86.50% vs 77.10%) and weighted F1-score (0.9120 vs 0.8552) for eCommerce gift card reviews.

### Roadmap for Phase #2:
- **Scale:** Expand to the full dataset (or $\ge 2,000$ reviews).
- **Text Representations:** Implement TF-IDF and word embeddings (Word2Vec / BERT).
- **Machine Learning Classifiers:** Build and fine-tune Logistic Regression, Support Vector Machines (SVM), and Naïve Bayes using stratified 70/30 train/test splitting.
- **Fair Comparison:** Benchmark the Phase #1 VADER model against the Phase #2 ML models on the identical test split.
- **Recommender System:** Formulate score enhancement algorithms and deploy local LLM summarization.

---

## 10. Assumptions & Limitations
1. **Rating-to-Sentiment Mapping:** We assumed that 4–5 star ratings represent genuine positive sentiment, 3 stars neutral, and 1–2 stars negative. While standard in academic literature, customer expectations vary.
2. **Threshold Linearity:** Standard threshold boundaries ($\pm 0.05$ for VADER, $\pm 0.10$ for TextBlob) were applied without exhaustive hyperparameter grid search, preserving the baseline nature of lexicon testing.
3. **Hardware & Execution:** All code executes in under 15 seconds on standard CPU hardware without GPU acceleration requirements.

---

## 11. References
1. Hutto, C. J., & Gilbert, E. E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text*. Eighth International AAAI Conference on Weblogs and Social Media (ICWSM-14).
2. Loria, S. (2018). *TextBlob: Simplified Text Processing*. Secondary TextBlob Documentation.
3. Ni, J., Li, J., & McAuley, J. (2019). *Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects*. Empirical Methods in Natural Language Processing (EMNLP-IJCNLP).
4. Esuli, A., & Sebastiani, F. (2006). *SENTIWORDNET: A High-Coverage Lexical Resource for Opinion Mining*. LREC 2006.

---

## Appendix 1: Project Plan
| Week | Milestone / Activity | Responsible Members | Status |
|:---:|:---|:---:|:---:|
| Week 3 | Team Assembly & Dataset Selection (Gift Cards 5-core) | All Members | Completed |
| Week 4 | Data Ingestion, Missing Value Audits & Initial EDA | Group 5 | Completed |
| Week 5 | Relationship Analysis, Length Outliers, Duplicate Checks | Group 5 | Completed |
| Week 6 | Pre-Processing Pipelines & Lexicon Evaluation (VADER & TextBlob) | Group 5 | Completed |
| Week 7 | Comparative Testing, Plot Generation & Report Compilation | Group 5 | Completed |
| Week 8 | Phase #1 Presentation & Colab Notebook Submission | Group 5 | Ready |
| Week 9–14 | Phase #2 Machine Learning, TF-IDF, LLMs & Recommender Enhancement | Group 5 | Upcoming |

---

## Appendix 2: Team Meeting Register
| Meeting Date & Time | Attendees | Subjects Discussed | Action Items Assigned |
|:---:|:---|:---|:---|
| Jan 28, 2024 (14:00 - 15:30) | All Group 5 Members | Dataset exploration strategy & initial statistics | Split attribute analysis and duplicate checks |
| Feb 04, 2024 (15:00 - 16:30) | All Group 5 Members | Text pre-processing choices (`summary` + `reviewText`) | Implement cleaning and contraction handling |
| Feb 11, 2024 (13:30 - 15:00) | All Group 5 Members | VADER vs TextBlob lexicon thresholds and testing | Compute confusion matrices and metrics |
| Feb 18, 2024 (14:00 - 16:00) | All Group 5 Members | Report finalization, plot review, presentation prep | Draft slides and assemble submission files |
