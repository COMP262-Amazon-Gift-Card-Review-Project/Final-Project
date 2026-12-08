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
Uses **DistilBERT** (`distilbert-base-uncased-finetuned-sst-2-english`, 768-dim contextual embeddings — Universal Language Representation) with two probabilistic classifiers supporting `predict_proba()`:
- **Logistic Regression** (`class_weight='balanced'`)
- **MLP Classifier** (Softmax output + train-only minority upsampling)

Includes 70/30 stratified evaluation (Precision, Recall, Macro F1, Confusion Matrices), the `"This product is good."` vs `"This product is not good."` probability check, an Apples-to-Apples comparison against VADER (1,000 reviews), review score enhancement, and LLM task preparation:
```bash
python nlp_group_project_phase_2.py
```
*(First run caches embeddings to `distilbert_sst2_embeddings.npy`; subsequent runs finish in ~2s.)*

### Imbalance / Data Augmentation Experiment (Optional)
Compares baseline vs train-only EDA text augmentation (random word swap/drop) on the untouched 30% test split:
```bash
python phase_2_augmentation_experiment.py
```
