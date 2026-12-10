# COMP 262 - Natural Language Processing
## Group Project (Group 5) — Amazon Gift Cards Sentiment Analysis
Dataset: Amazon Gift Cards 5-core subset (`Gift_Cards_5.json`, 2,972 reviews)

### Setup & Installation
```bash
pip install pandas numpy matplotlib seaborn nltk textblob vaderSentiment scikit-learn transformers torch
```

### Phase 1 — EDA & Lexicon Models (VADER vs TextBlob)
Runs dataset exploration, text pre-processing, 1,000-review lexicon evaluation, and an interactive live demo:
```bash
python nlp_group_project_phase_1.py
```
Plots are saved automatically to `output_plots/`.

### Phase 2 — Contextual Embeddings & Probabilistic ML Models
Uses the full Amazon Gift Cards dataset (`Gift_Cards.json.gz`, 147,194 reviews; downloaded automatically on first run, not stored in git). After removing duplicates, the **largest balanced subset** is built: every neutral review (2,965) plus the same number of negative and positive reviews, 8,895 in total, sampled in proportion to star rating within each class, since a natural-mix sample has only ~2% neutral reviews.

- **Representation:** DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english`, 768-dim mean-pooled contextual embeddings)
- **Models (tuned with 5-fold GridSearchCV on macro-F1):** Logistic Regression and MLP Classifier (Softmax output), both with `predict_proba()`
- 70/30 split stratified on rating; precision, recall, macro-F1, confusion matrices; results also re-weighted to the natural class mix
- `"This product is good."` vs `"This product is not good."` probability check
- Lexicon (VADER, TextBlob) vs ML on Phase 1's exact 1,000 lexicon test reviews (removed from ML training)
- Review score enhancement on the 8,895-review subset, with before/after stats and plots
- Local Hugging Face LLM (`Qwen/Qwen2.5-0.5B-Instruct`): 50-word summaries of 10 long reviews and a customer-service reply to a question review

```bash
python nlp_group_project_phase_2.py
```
*(First run downloads the dataset and caches embeddings to `distilbert_sst2_balanced_*.npy`; later runs skip that step.)*
