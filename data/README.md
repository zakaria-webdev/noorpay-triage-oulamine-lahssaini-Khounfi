# NoorPay — Complaint Triage Pipeline

Master 1 AICE · AI System Design · FST Marrakech

## Overview

NoorPay is a fictional Moroccan mobile wallet. The project aims to classify complaints in English and Moroccan Darija, assign their urgency and identify the responsible support team. The main objective is to detect suspected fraud quickly and reduce manual sorting. Fraud Recall is the primary evaluation metric.

## Dataset

The supplied data pack contains real customer-service queries from BANKING77 and ArBanking77, relabelled for NoorPay.

| File | Records | Purpose |
|---|---:|---|
| `data/train.jsonl` | 12,434 | Training and internal validation |
| `data/dev.jsonl` | 601 | Evaluation only (300 English, 301 Darija) |
| `data/taxonomy.md` | — | Fixed categories, urgency rules and routing table |

The 77 original intents map to six categories: `transfer_problem`, `card_problem`, `fee_dispute`, `account_access`, `suspected_fraud` and `other`. Urgency levels are high, normal and low.

The labelled data contain id, text, language, intent, category, urgency and team. The classifier receives only id and text. The original labels and taxonomy remain unchanged.

Darija makes up 22.8% of training complaints and 50.1% of development complaints. Some labels are ambiguous, translations or paraphrases may occur across splits, and amounts, dates and transaction IDs are often absent. See [data.md](data.md) for data exploration.

## Classification methods

### Keyword baseline

The baseline uses ordered English and Darija keyword rules. It predicts the category, urgency and team. The strength of matched rules determines its confidence, and uncertain complaints are flagged for human review.

### Machine Learning

We trained 77 one-vs-rest Logistic Regression intent classifiers. TF-IDF word bigrams and character n-grams capture English and Darija vocabulary and spelling variations. Intent probabilities are aggregated into the six categories. The most likely intent in the selected category determines urgency and team using the fixed labels in the training data. Predicted fraud always has high urgency and team fraud.

**Design versus implementation:** The initial design proposed a multilingual sentence encoder. The tested implementation uses TF-IDF because it is lightweight, runs entirely locally, and needs no external model weights. The optional sentence-embedding backend is available in the code but has not been trained or evaluated here. The tables below are TF-IDF results. No complaint text is sent to an external API.

## Training strategy

- A fixed stratified 80/20 split of the training data was used to select confidence thresholds, then the classifier was refit on all training examples.
- The development set was reserved for evaluation only.
- The comparison uses the baseline file with Git blob SHA `0f27557e2fd34e32fa428ed2628338f2ffafa820`.
- The fraud threshold is selected to favor recall while controlling false positives. The human-review threshold is chosen to target 15% review on internal validation. These confidence estimates are not calibrated guarantees.

Selected fraud threshold: 0.28. Human-review threshold: 0.7742.

## Evaluation results

Both methods were evaluated on the same 601 development complaints.

| Metric | Keyword baseline | TF-IDF + Logistic Regression |
|---|---:|---:|
| **Fraud Recall (primary)** | 85.1% | 89.4% |
| Fraud Recall — English | 87.5% | 91.7% |
| Fraud Recall — Darija | 82.6% | 87.0% |
| Macro F1 | 74.8% | 93.9% |
| Macro F1 — English | 79.9% | 96.6% |
| Macro F1 — Darija | 69.4% | 91.1% |
| Classification Accuracy | 75.0% | 94.0% |
| Fraud Precision | 83.3% | 91.3% |
| Urgency Accuracy | 73.2% | 93.5% |
| Human-Review Rate | 14.6% | 19.5% |
| Human-Review Rate — English | 10.3% | 8.7% |
| Human-Review Rate — Darija | 18.9% | 30.2% |

### Accuracy per category (recall)

Recall measures the proportion of actual complaints in each category correctly classified.

| Category | Keyword recall | ML recall |
|---|---:|---:|
| transfer_problem | 72.3% | 95.3% |
| card_problem | 81.6% | 94.4% |
| fee_dispute | 74.3% | 92.4% |
| account_access | 63.3% | 100.0% |
| suspected_fraud | 85.1% | 89.4% |
| other | 67.1% | 91.8% |

The supervised classifier detected 42 of 47 fraud cases, with five missed cases and four false alarms. The keyword baseline detected 40 with seven missed cases and eight false alarms. Classification and urgency accuracy improved. The human-review rate is within the overall design target of 10–20%, but Darija requires more review than English. This is an important limitation to monitor. Exact text duplicates have been checked in Phase 2, but translated or paraphrased examples may occur across splits.

![Baseline vs. Machine Learning](figures/ml_comparison.png)

![Recall by category](figures/ml_recall_by_category.png)

### Runtime and cost

Measured warm classifier inference for 601 complaints: 0.08 seconds in the test environment. This excludes model loading, guardrails, extraction and writing results, so it is not the end-to-end SLA measurement. The final pipeline still needs latency p50/p95 and cost evaluation. No paid API calls are required for the tested TF-IDF classifier; local computation still consumes hardware and electricity.

## Run locally

From the repository root, with the original data pack in `data/`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy scikit-learn joblib threadpoolctl matplotlib

# Keyword baseline
python baseline_keywords.py
python plot_evaluation.py

# Machine Learning
python classifier.py train
python classifier.py evaluate
python plot_ml_comparison.py
```

The training command creates models/noorpay_classifier.joblib locally. Add models/ to .gitignore; do not commit trained model binaries. Evaluation saves `results/ml_comparison.json` and `results/ml_predictions.jsonl`. The plotting scripts save PNG charts in `figures/`.

### Optional semantic embedding model (untested here)

Install sentence-transformers, download the pretrained public weights and encode complaints locally. Use a different artifact filename to preserve the tested TF-IDF model. Re-evaluate this version before reporting its results. The evaluation command overwrites the comparison outputs, so re-run the default TF-IDF evaluation to restore those results.

```bash
python -m pip install sentence-transformers
python classifier.py train --backend embeddings --model models/noorpay_embeddings.joblib
python classifier.py evaluate --model models/noorpay_embeddings.joblib
```

## Pipeline integration

```python
import pandas as pd
from classifier import ComplaintClassifier

# Load once, after startup.
model = ComplaintClassifier()
batch = pd.DataFrame([{"id": "c-001", "text": "My card was stolen."}])
predictions = model.predict(batch[["id", "text"]])
```

The model returns id, intent, category, urgency, team, confidence and needs_human. The pipeline must still apply pre-model privacy and injection protection, field extraction, summary, output validation, timeout/fallback and regression tests. The extra intent field is useful internally and may be omitted from the required final schema.

When the full pipeline is integrated, document and verify:

```bash
python triage.py complaints.jsonl
python evaluate.py
python evaluate.py --regression
```

See [design.md](design.md) for the architecture and guardrails. Report end-to-end metrics and limitations in report.md, and error analysis, evaluator choice and regression tests in eval.md. The classification metrics above do not establish that every pipeline requirement is satisfied.

## Reproducibility

Tested with Python 3.12, pandas 2.2.3, scikit-learn 1.8.0, NumPy 2.3.5 and joblib 1.5.3. Training and evaluation were completed using the supplied dataset without changing the taxonomy or labels. The optional embedding path requires its own measured results. AI assistance was used in preparing parts of the project and documentation; its extent should be disclosed in report.md.

## Sources and licence

- English: **BANKING77**, Casanueva et al., *Efficient Intent Detection with Dual Sentence
  Encoders*, NLP4ConvAI 2020. Licence CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- Darija: **ArBanking77** (Moroccan test set), Jarrar et al., *ArBanking77: Intent Detection Neural
  Model and a New Dataset in Modern and Dialectical Arabic*, ArabicNLP 2023. Licence CC BY-SA 4.0.
  https://github.com/SinaLab/ArBanking77

Changes made for this course: exact duplicates removed, the 77 intents mapped to 6 categories with
an urgency and a team, and the data split into the files above. This pack is shared under
**CC BY-SA 4.0**, with credit to both sources.

Keep the original data pack and its documentation unchanged in the data/ directory.
