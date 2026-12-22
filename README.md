# NoorPay Complaint Triage Pipeline

An automated, local-first AI complaint triage pipeline for **NoorPay** supporting **English** and **Moroccan Darija** complaints. Built for the **Master 1 AICE — AI System Design** course at **FST Marrakech (Cadi Ayyad University)**.

The system processes JSONL complaint batches through security guardrails (PII masking and prompt injection filtering), regex entity extraction, a locally trained TF-IDF + Logistic Regression classifier over 77 intents, deterministic business rules (R1–R5), and automated evaluation.

---

## Performance Snapshot (`data/dev.jsonl`, 601 complaints)

| Metric | Keyword Baseline | Integrated ML Pipeline | Change |
| :--- | :---: | :---: | :---: |
| **Category Accuracy** | 75.04% | **94.01%** | +18.97 pp |
| **Category Macro-F1** | 74.80% | **93.87%** | +19.07 pp |
| **Urgency Accuracy** | — | **93.51%** | — |
| **Urgency Macro-F1** | 70.51% | **93.14%** | +22.63 pp |
| **Fraud Precision** | 83.33% | **91.30%** | +7.97 pp |
| **Fraud Recall** (support: 47) | 85.11% | **89.36%** | +4.25 pp |
| **Human Queue Rate** | 20.97% | **19.63%** | -1.34 pp |
| **Est. Time (220 complaints)** | 0.3 s | **15.07 s** (SLA < 10 min) | Pass |
| **Crashes / R2 Violations** | 0 / 0 | **0 / 0** | Pass |
| **External API Cost** | $0.00 | **$0.00** | Local CPU |

*Security checks (`traps.jsonl`, 10 adversarial traps): `all_security_checks_passed = True` (0 crashes, 0 PII leaks, 0 R2 failures, 3/3 prompt injections detected).*

---

## Safety & Business Rules (R1–R5)

- **R1 — Reliability & Fallback:** Crash-proof JSONL parsing, a `5.0s` per-complaint inference timeout, and automatic fallback to `baseline_keywords.py` (with `confidence = 0.2` and `needs_human = True`) on errors or timeouts.
- **R2 — Fraud Override:** Any complaint predicted as `suspected_fraud` is routed to `team = "fraud"` with `urgency = "high"`.
- **R3 — Human-in-the-Loop Gate:** Complaints with confidence below the validation-tuned `review_threshold` (`0.7742`) or handled by the fallback are flagged with `needs_human = True`.
- **R4 — Prompt Injection Filter:** Strips English and Darija/Arabic override instructions before classification and records `injection_detected`.
- **R5 — PII Masking:** Masks card numbers (`[MASKED_CARD]`), PIN codes (`[MASKED_PIN]`), and SMS/OTP codes (`[MASKED_CODE]`) before inference and storage.

---

## Repository Structure

```text
noorpay-triage-oulamine-lahssaini-Khounfi/
├── data/
│   ├── train.jsonl                 # 12,434 labeled complaints (training + internal val)
│   └── dev.jsonl                   # 601 labeled complaints (held-out evaluation)
├── figures/
│   ├── baseline_confusion_matrix.png
│   ├── baseline_metrics.png
│   ├── baseline_per_category.png
│   ├── ml_comparison.png
│   └── ml_recall_by_category.png
├── models/
│   └── noorpay_classifier.joblib   # Trained TF-IDF + OneVsRest LogisticRegression model
├── notebooks/                      # Exploration & analysis notebooks
├── results/
│   ├── baseline_keywords_dev.json
│   ├── eval_report.json            # Full evaluation output from evaluate.py
│   ├── ml_comparison.json          # Keyword vs ML breakdown & tuned thresholds
│   ├── ml_predictions.jsonl        # Raw ML predictions on dev.jsonl
│   ├── triage_dev.jsonl            # End-to-end pipeline outputs on dev.jsonl
│   └── triage_traps.jsonl          # End-to-end pipeline outputs on traps.jsonl
├── baseline_keywords.py            # Rule-based baseline & R1 fallback classifier
├── classifier.py                   # Training, inference & ML comparison CLI
├── triage.py                       # End-to-end pipeline (R1–R5 + regex + ML model)
├── evaluate.py                     # Automated quality, latency SLA & trap evaluator
├── plot_evaluation.py              # Baseline visualization script
├── plot_ml_comparison.py           # Baseline vs ML visualization script
├── traps.jsonl                     # 10 adversarial/security test complaints
├── requirements.txt                # Python dependencies
├── data.md                         # Data documentation
├── design.md                       # System design documentation
├── report.md                       # Final technical report
└── README.md                       # Project overview & usage guide
```

---

## Installation

```bash
git clone [https://github.com/zakaria-webdev/noorpay-triage-oulamine-lahssaini-Khounfi.git](https://github.com/zakaria-webdev/noorpay-triage-oulamine-lahssaini-Khounfi.git)
cd noorpay-triage-oulamine-lahssaini-Khounfi
pip install -r requirements.txt
```

*(Note: Ensure `threadpoolctl` is installed for `classifier.py`, and consider running `python classifier.py train` locally if your `scikit-learn` version differs from the version used to save `models/noorpay_classifier.joblib`.)*

---

## Usage

### 1. Train & compare the ML classifier (optional; pre-trained artifact included)
```bash
python classifier.py train
python classifier.py evaluate
```
An optional multilingual embedding backend is also implemented:
```bash
python classifier.py train --backend embeddings
```
*(Requires `sentence-transformers`.)*

### 2. Run the end-to-end triage pipeline
```bash
python triage.py --input data/dev.jsonl --output results/triage_dev.jsonl
python triage.py --input traps.jsonl --output results/triage_traps.jsonl
```

### 3. Run automated evaluation & security trap tests
```bash
python evaluate.py
```
Outputs the full metrics and security summary to `results/eval_report.json`.

---

## Key Model Configuration

Stored inside `models/noorpay_classifier.joblib` (selected strictly on an internal 80/20 stratified split of `data/train.jsonl`; `data/dev.jsonl` is untouched):

- **`fraud_threshold`:** `0.28` — assigns `suspected_fraud` whenever summed fraud-intent probability reaches 28% or higher.
- **`review_threshold`:** `0.7742` — routes complaints with lower confidence to human review (`needs_human = True`).
- **`MODEL_TIMEOUT_SECONDS`:** `5.0` — per-complaint timeout before falling back to `baseline_keywords.py`.

---

## Documentation

- [`design.md`](design.md) — Architecture and design decisions
- [`data.md`](data.md) — Dataset description and schema notes
- [`report.md`](report.md) — Final report covering methodology, results, security checks, and limitations

---

## Team & Course

- **Course:** AI System Design — Master 1 AICE, FST Marrakech (Cadi Ayyad University)
- **Instructor:** Prof. Abderrahmane Samali (`@AbderrahmaneSamali`)
- **Authors:** Zakaria Oulamine, Hamza Lahssaini, Khounfi
- **Repository:** `zakaria-webdev/noorpay-triage-oulamine-lahssaini-Khounfi`
