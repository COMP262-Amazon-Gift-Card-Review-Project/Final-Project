# COMP 262 - Natural Language Processing
## Group Project - Phase #1 (Group 5)
Dataset: Amazon Gift Cards Review Dataset (5-core subset)

### Setup & Installation
```bash
pip install pandas numpy matplotlib seaborn nltk textblob vaderSentiment scikit-learn sentence-transformers transformers torch
```

### Execution
Run the complete Phase 1 exploration, pre-processing, and lexicon evaluation:
```bash
python nlp_group_project_phrase_1.py
```
Outputs and plots are automatically generated into `output_plots/`.


## Phase #2
Dataset: full Gift Cards file (147k reviews), balanced subset of 2,965 reviews per class.
The file (`data_full/Gift_Cards.json.gz`, 11 MB) is not in git; the script downloads it on first run.

```bash
python nlp_group_project_phase_2.py
```
Takes ~4-5 min (embeddings + local LLM). Outputs go to `output_plots/`.
