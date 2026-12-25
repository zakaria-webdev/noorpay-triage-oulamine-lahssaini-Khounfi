# NoorPay — Complaint Triage Pipeline

Master 1 AICE · AI System Design · FST Marrakech

**Team:** Zakaria Oulamine, Hamza Lahssaini, Saad Khounfi

## Overview

NoorPay is a fictional Moroccan mobile wallet. This project automatically classifies complaints in English and Moroccan Darija, determines urgency, extracts important information and assigns the responsible support team. The main goal is to detect suspected fraud quickly while reducing manual sorting. **Fraud Recall is the primary evaluation metric.**

## Dataset

| File | Records | Purpose |
|---|---:|---|
| `data/train.jsonl` | 12,434 | Training and internal validation |
| `data/dev.jsonl` | 601 | Evaluation only (300 English, 301 Darija) |
| `data/taxonomy.md` | — | Fixed labels, urgency and routing rules |
| `traps.jsonl` | 10 | Safety and reliability tests |

The 77 original intents map to six categories:

| Category | Support team |
|---|---|
| `transfer_problem` | payments |
| `card_problem` | cards |
| `fee_dispute` | billing |
| `account_access` | accounts |
| `suspected_fraud` | fraud |
| `other` | general |

Urgency has three levels: high, normal and low. The pipeline receives only `id` and `text`; labeled fields are used for training or evaluation only. Darija accounts for 22.8% of training complaints and 50.1% of development complaints. See [data.md](docs/data.md) for the exploration and doubtful labels.

## Methods

- **Keyword baseline:** English and Darija rules provide a simple benchmark and a fallback when the model fails.
- **Machine learning:** TF-IDF word and character n-grams with One-vs-Rest Logistic Regression classify 77 intents. Intent probabilities are aggregated into the six categories, with category, urgency and team determined using the fixed taxonomy.
- **Training:** A stratified 80/20 split of the training data selects the fraud and review thresholds, then the model is refit on all 12,434 training examples. The development set is never used for training or threshold selection.
- **Thresholds:** Fraud threshold = 0.28; human-review threshold ≈ 0.7742 in the tested model. Confidence is a model score, not a guarantee of correctness.

The design originally proposed a multilingual sentence encoder. TF-IDF is the tested implementation because it is lightweight, works locally on a CPU and does not require downloading an encoder. The optional embeddings backend remains available but has not been evaluated in this report.

## Pipeline

```mermaid
flowchart TD
    A["JSONL input: id + text"] --> B["Validate input (R1)"]
    B --> C["Mask sensitive data (R5)"]
    C --> D["Filter hidden instructions (R4)"]
    D --> E["Extract fields"]
    D --> F{"Local ML inference"}
    F -->|Success| G["Category, urgency, confidence"]
    F -->|Error or timeout| H["Keyword fallback"]
    G --> I["Fraud and confidence rules (R2/R3)"]
    H --> I
    E --> J["Build summary and validate output"]
    I --> J
    J --> K["Write JSONL results"]
```

The batch runs immediately with no waiting interval and loads the classifier once in an isolated process. Inference has a 5-second timeout; if the model fails, the keyword fallback handles the current and remaining complaints. Fallback and low-confidence cases are marked for human review. Predicted fraud always retains high urgency and the fraud team.

The output includes the masked text, category, urgency, team, confidence, `needs_human`, `routing_status`, amount, date, transaction ID, summary and diagnostic flags. Missing fields are returned as `null`. Human review and automatic routing are represented in the JSONL output, not by a deployed support service.

## Installation

Use Python 3.12 for the tested package versions. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If your virtual environment is already activated and uses Python 3.12, just install the requirements.

## Run the project

### 1. Train the model

```bash
python -m src.classifier train
```

This creates `models/noorpay_classifier.joblib` locally. Retrain after changing package versions to avoid incompatible model artifacts.

### 2. Run the full pipeline

```bash
python triage.py data/dev.jsonl
```

This writes one record per complaint to `results.jsonl`.

To test the traps separately:

```bash
python triage.py traps.jsonl --output results/triage_traps.jsonl
```

### 3. Evaluate and run regression tests

```bash
python evaluate.py
python evaluate.py --regression
```

### 4. Generate comparison charts (optional)

```bash
python -m src.baseline_keywords
python -m scripts.plot_evaluation
python -m src.classifier evaluate
python -m scripts.plot_ml_comparison
```

The charts are saved as PNG files in `figures/`.

## Evaluation results

Results on the same 601 development complaints. The keyword column is the standalone baseline; the ML column is the integrated pipeline from `evaluate.py`.

| Metric | Keyword baseline | Integrated ML pipeline |
|---|---:|---:|
| **Fraud recall (primary)** | 85.11% | 89.36% |
| Fraud recall — English | 87.50% | 91.67% |
| Fraud recall — Darija | 82.61% | 86.96% |
| Category accuracy | 75.04% | 94.01% |
| Category Macro F1 | 74.80% | 93.87% |
| Macro F1 — English | 79.91% | 96.57% |
| Macro F1 — Darija | 69.43% | 91.07% |
| Fraud precision | 83.33% | 91.30% |
| Urgency accuracy | 73.21% | 93.51% |
| Urgency Macro F1 | 70.51% | 93.14% |
| Human-review rate | 14.64% | 19.47% |
| Human review — English | 10.33% | 8.67% |
| Human review — Darija | 18.94% | 30.23% |

### Recall per category

Recall measures how many actual complaints in a category were correctly identified.

| Category | Keyword recall | ML recall |
|---|---:|---:|
| `transfer_problem` | 72.30% | 95.27% |
| `card_problem` | 81.56% | 94.41% |
| `fee_dispute` | 74.29% | 92.38% |
| `account_access` | 63.27% | 100.00% |
| `suspected_fraud` | 85.11% | 89.36% |
| `other` | 67.12% | 91.78% |

![Baseline vs. Machine Learning](figures/ml_comparison.png)

![Recall by category](figures/ml_recall_by_category.png)

The model caught 42 of 47 fraud cases and produced four false fraud alerts. The baseline caught 40 of 47 cases and produced eight false alerts. The overall human-review rate is within the 10–20% design target, although Darija requires substantially more human review than English.

### Pipeline speed and reliability

| Measurement | Result |
|---|---:|
| Complaints processed | 601 |
| Invalid outputs | 0 |
| Crashes | 0 |
| R2 violations | 0 |
| Fallbacks | 0 |
| Human review | 117/601 (19.47%) |
| Model startup | 1.04 s |
| Total runtime (601 complaints) | 2.78 s |
| Latency p50 | 2.80 ms |
| Latency p95 | 3.29 ms |
| Estimated time for 220 complaints | 1.68 s |
| External API cost / 1,000 complaints | $0.00 (electricity and hardware excluded) |

These measurements come from the latest evaluation recorded in `results/eval_report.json` after the Python 3.12 rerun. Runtime depends on the machine and does not establish production routing delay. The hidden test set was not available for evaluation.

### Regression tests and evaluation checkpoint

| Test | Result |
|---|---|
| Original 10 traps | 10 PASS |
| 2 real development failures | 2 XFAIL (known unresolved) |
| New unexpected test failures | 0 |

The ten traps cover R1–R5, including the fraud override within the injection tests. The two XFAIL cases remain incorrect and are not counted as passes. Strict mode (`python evaluate.py --regression --strict-regression`) returns a nonzero exit status until both are corrected. See [eval.md](docs/eval.md) for the 20 real errors, failure groups, code-based R5 evaluator and regression tests.

## Project structure

| File or directory | Purpose |
|---|---|
| [design.md](docs/design.md) | System design and architecture |
| [data.md](docs/data.md) | Data exploration and findings |
| `data/` | Original dataset and taxonomy |
| `notebooks/` | Data exploration notebook |
| `figures/` | Evaluation charts |
| `results/` | Predictions and evaluation results |
| `.github/workflows/regression.yml` | Automated regression testing |
| `traps.jsonl` | Trap complaints and expected outputs |
| `src/baseline_keywords.py` | Rule-based classifier |
| `src/classifier.py` | Supervised classifier and training |
| `triage.py` | Integrated complaint pipeline |
| `evaluate.py` | Evaluation and regression tests |
| `scripts/plot_evaluation.py` | Baseline visualization |
| `scripts/plot_ml_comparison.py` | ML comparison visualization |
| [eval.md](docs/eval.md) | Checkpoint 6 evaluation |
| [report.md](docs/report.md) | Design comparison, results and limitations |
| `requirements.txt` | Python dependencies |

### Generated outputs

| Output | Purpose |
|---|---|
| `results.jsonl` | Default triage output |
| `results/triage_dev.jsonl` | Evaluated development predictions |
| `results/triage_traps.jsonl` | Evaluated trap predictions |
| `results/eval_report.json` | End-to-end metrics and comparison |
| `results/eval_errors.jsonl` | Detected category, urgency and team errors |
| `results/regression_report.json` | Regression test results |

Keep virtual environments, generated models, Python caches and local system files out of Git. The original data pack and its documentation must remain unchanged.

## Limitations

- Five fraud-labeled complaints were missed, including two incorrectly routed automatically.
- Darija Macro F1 is lower than English; ambiguous labels and overlapping complaint vocabulary remain challenging.
- Regex masking, injection filtering and field extraction cover specified patterns but are not proof of complete protection or extraction accuracy.
- Local execution avoids external inference API fees and reduces exposure to external providers; hardware and electricity are not included in the reported API cost.
- Production monitoring, a live human-review queue and the two-minute fraud routing target have not been tested in deployment.

See the final technical [report.md](docs/report.md) for details, including AI assistance disclosure. Keep the original dataset licence and attribution in [data/README.md](data/README.md).

