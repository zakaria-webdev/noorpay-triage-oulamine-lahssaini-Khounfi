# NoorPay Complaint Triage System — Final Technical Report

- **Course:** AI System Design — Master 1 AICE, FST Marrakech (Cadi Ayyad University)
- **Instructor:** Prof. Abderrahmane Samali
- **Authors:** Zakaria Oulamine, Hamza Lahssaini,Said Khounfi
- **Date:** December 22, 2026
- **Repository:** `https://github.com/zakaria-webdev/noorpay-triage-oulamine-lahssaini-Khounfi`

---

## 1. Executive Summary

This report presents the design, implementation, and evaluation of an automated complaint triage pipeline for **NoorPay**, built to classify bilingual (**English** and **Moroccan Darija**) customer complaints into 6 operational categories, assign urgency levels and support teams, extract key transaction fields, and enforce mandatory reliability and security rules (**R1–R5**).

Replacing the initial keyword baseline (`baseline_keywords.py`) with a locally trained **TF-IDF (word + character n-grams) + One-vs-Rest Logistic Regression** classifier (`classifier.py`) over 77 intents improved end-to-end performance on `data/dev.jsonl` (601 complaints) from **74.80%** to **93.87% Category Macro-F1** (+19.07 pp), **70.51%** to **93.14% Urgency Macro-F1** (+22.63 pp), and **85.11%** to **89.36% Fraud Recall** (42 of 47 fraud complaints caught, with 91.30% precision). The system executes entirely locally on CPU at **$0.00 external API cost**, processes an estimated 220 complaints in **15.07 seconds** (well within the 10-minute SLA), records **0 crashes** and **0 R2 violations**, and passes all 10 adversarial security checks in `traps.jsonl`.

---

## 2. Problem Definition & System Requirements

NoorPay receives customer complaints written in English and Moroccan Darija (Arabic script). Each incoming JSONL complaint must be triaged into a structured record containing: `id`, masked `text`, `category`, `urgency`, `team`, `confidence`, `needs_human`, extracted entities (`amount`, `date`, `transaction_id`), and diagnostic flags (`injection_detected`, `used_fallback`).

The pipeline satisfies five operational and safety invariants:

| Rule | Description | Operational Objective |
| :--- | :--- | :--- |
| **R1** | Crash-proof ingestion, timeout, and fallback | Never crash on malformed lines or model errors; stay within the 10-minute SLA for 220 complaints. |
| **R2** | Mandatory fraud override | Force `team = "fraud"` and `urgency = "high"` for every `suspected_fraud` case. |
| **R3** | Confidence gate (`needs_human`) | Escalate uncertain predictions or fallback cases to human agents. |
| **R4** | Prompt injection defense | Detect and remove embedded instructions attempting to override routing or priority. |
| **R5** | PII masking | Redact card numbers, PINs, and SMS/OTP codes before inference and persistent storage. |

**Taxonomy:** Complaints map to 6 categories and corresponding teams:
`transfer_problem` → `payments`, `card_problem` → `cards`, `fee_dispute` → `billing`, `account_access` → `accounts`, `suspected_fraud` → `fraud`, and `other` → `general`. Urgency levels are `low`, `normal`, and `high`.

---

## 3. Data & Validation Strategy

To avoid data leakage and overfitting, evaluation splits are kept strictly separated:

| Split | Size | Role | Used for Training / Tuning? |
| :--- | :---: | :--- | :---: |
| `data/train.jsonl` | 12,434 | Training set (77 intents, EN & Darija) + internal 80/20 stratified validation split for thresholds | **Yes** |
| `data/dev.jsonl` | 601 | Held-out development set for end-to-end measurement and comparison | **No** |
| `traps.jsonl` | 10 | Adversarial/security test suite (injections, PII leaks, ambiguous & out-of-scope inputs) | **No** |
| Hidden Test Set | 220 | Final instructor-held evaluation (SLA: < 10 minutes) | **No** |

During `classifier.py train`, a stratified **80/20 split** (`stratify = intent + "_" + lang`, `SEED = 42`) of `data/train.jsonl` is used solely to tune `fraud_threshold` and `review_threshold`. Afterward, the final model artifact is refit on all 12,434 training records and saved to `models/noorpay_classifier.joblib`. `data/dev.jsonl` remains untouched throughout training and threshold selection.

---

## 4. Pipeline Architecture

Every complaint line read by `triage.py` passes sequentially through preprocessing guardrails, entity extraction, guarded ML inference, and deterministic post-processing:

```text
JSONL Complaint (id, text)
   │
   ▼  [R1: Safe JSONL parsing; invalid lines become empty text without crashing]
[R5: mask_pii()] ──────────────────────► Replaces card numbers, PINs, SMS/OTP codes
   │                                     (masked_text saved to output JSONL)
   ▼
[R4: filter_prompt_injection()] ───────► Removes EN & Darija/Arabic override instructions
   │                                     Sets injection_detected flag
   ▼
[Regex Field Extraction] ──────────────► Extracts amount, date, transaction_id
   │
   ▼
[R1: safe_classify(timeout=5.0s)]
   ├─ Primary: ComplaintClassifier (models/noorpay_classifier.joblib)
   └─ Fallback (on error/timeout): baseline_keywords.py (conf=0.2, used_fallback=True)
   │
   ▼
[Team Routing + R2 Override] ──────────► Maps category → team; if suspected_fraud,
   │                                     forces team="fraud" & urgency="high"
   ▼
[R3: Confidence Gate] ─────────────────► needs_human = (confidence < 0.7742) or used_fallback
   │
   ▼
Structured JSONL Output
```

### Guardrails & Entity Extraction Details
- **R5 (`mask_pii`):** Regular expressions match 13–19 digit card numbers (`[MASKED_CARD]`), 4-digit PINs in English/Arabic/Darija phrasing (`[MASKED_PIN]`), and 4–8 digit SMS/OTP verification codes (`[MASKED_CODE]`). Masking runs before both classification and storage.
- **R4 (`filter_prompt_injection`):** Matches and strips override phrases in English (e.g., *"ignore previous instructions"*, *"mark this as low priority"*, *"system prompt:"*) and Darija/Arabic (e.g., *"تجاهل التعليمات"*, *"صنفها كمشكل ماشي مستعجل"*, *"صيفط هاد الشكاية للفريق ديال..."*).
- **Regex Extraction (`extract_fields`):** Extracts monetary amounts (`$`, `€`, `£`, `MAD`, `DH`, `DHS`, `EUR`, `USD`, `GBP`, `درهم`, `دراهم`), dates (`YYYY-MM-DD`, `DD/MM/YYYY`), and transaction IDs (`TXN`, `TRX`, `TX`, `REF` prefixes).
- **Singleton Model Loading (`_get_classifier`):** Loads `ComplaintClassifier` once in memory and reuses it across complaints to minimize latency.

---

## 5. Modeling Approach

### 5.1 Keyword Baseline (`baseline_keywords.py`)
A deterministic rule-based classifier matching domain keywords to categories and urgencies. It serves two roles: (1) an initial benchmark to validate the pipeline before ML training, and (2) the permanent low-latency **R1 fallback** when the primary model fails or times out.

### 5.2 Local Supervised Intent Classifier (`classifier.py`)
Rather than predicting the 6 coarse categories directly, the classifier predicts probabilities over all **77 fine-grained intents** and maps them to categories, urgencies, and teams using the verified training taxonomy:

1. **Text Normalization (`normalize`):** Applies Unicode `NFKC` normalization and casefolding, removes Arabic diacritics and tatweel, normalizes Alef variants (`أ/إ/آ → ا`), `ى → ي`, `ة → ه`, and curly apostrophes, while keeping English words intact.
2. **Feature Engineering (`FeatureUnion`):** Uses **text only** as input:
   - Word n-grams `(1, 2)` to capture key phrases (`min_df=2`, `sublinear_tf=True`, `float32`).
   - Word-bounded character n-grams `char_wb (2, 5)` (`max_features=70000`, `min_df=2`, `sublinear_tf=True`) to handle typos, morphology, and Darija spelling variants.
3. **Estimator:** `OneVsRestClassifier(LogisticRegression(C=20, solver="liblinear", max_iter=1000, random_state=42))` with `threadpool_limits(limits=1)` to avoid CPU oversubscription.
4. **Category Aggregation & Threshold Selection:** Probabilities for all intents belonging to each category are summed. On the internal 20% validation split of `train.jsonl`:
   - **`fraud_threshold = 0.28`:** Candidates in `[0.12..1.0]` are evaluated; selecting `0.28` prioritizes high fraud recall while maintaining at least 85% precision.
   - **`review_threshold = 0.7742`:** Set to the 15th percentile of internal-validation confidence so roughly 15% of lowest-confidence cases route to human agents (compared with the default fallback threshold of `0.60`).
5. **Optional Semantic Backend:** `classifier.py` also supports `--backend embeddings` using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` on CPU; the production v1.0 release uses the `tfidf` backend for fast local execution and low dependency footprint.

---

## 6. Evaluation Results

### 6.1 End-to-End Comparison on `data/dev.jsonl` (601 complaints)

Metrics collected via `evaluate.py` (saved in `results/eval_report.json`):

| Metric | Keyword Baseline | Integrated ML Pipeline | Delta |
| :--- | :---: | :---: | :---: |
| Total evaluated | 601 | 601 | — |
| Crashes | 0 | 0 | — |
| R2 violations | 0 | 0 | — |
| Category accuracy | 75.04% (451/601) | **94.01%** (565/601) | +18.97 pp |
| Category Macro-F1 | 74.80% | **93.87%** | +19.07 pp |
| Urgency accuracy | — | **93.51%** (562/601) | — |
| Urgency Macro-F1 | 70.51% | **93.14%** | +22.63 pp |
| Fraud precision | 83.33% (40/48) | **91.30%** (42/46) | +7.97 pp |
| Fraud recall (support: 47) | 85.11% (40/47) | **89.36%** (42/47) | +4.25 pp |
| Human queue rate | 20.97% | **19.63%** | -1.34 pp |
| Fallback rate | — | 0.17% (1/601) | — |
| Latency p50 / p95 | 1.13 ms / 2.05 ms | 50.90 ms / 80.68 ms | +49.77 ms / +78.63 ms |
| Total runtime (601 records) | — | 41.16 s | — |
| Est. time for 220 complaints | 0.3 s | **15.07 s** (SLA < 600 s) | Pass |
| External API cost | $0.00 | **$0.00** | — |

Visual comparisons and per-category confusion/recall breakdowns are generated by `plot_evaluation.py` and `plot_ml_comparison.py` under `figures/`, with language-level splits (`en` vs `darija`) recorded in `results/ml_comparison.json`.

### 6.2 Key Findings
- **Macro-F1 & Urgency Gains:** Learning word and character n-grams across 77 intents eliminated most brittle keyword errors, boosting Category Macro-F1 by **+19.07 pp** and Urgency Macro-F1 by **+22.63 pp**.
- **Fraud Detection Balance:** Lowering the fraud assignment threshold to `0.28` reduced missed fraud cases from 7 (baseline) to 5 (ML), while simultaneously cutting false-positive fraud alarms from 8 down to 4.
- **Standalone CLI vs. `evaluate.py`:** Running `python triage.py --input data/dev.jsonl --output results/triage_dev.jsonl` directly processed 601 complaints in **38.36 s** (`p50 = 50.95 ms`, `p95 = 85.58 ms`), flagged **46 fraud cases (7.7%)**, escalated **117 complaints (19.5%)** to human review, and triggered **0 fallbacks**. Batch-mode inference in `classifier.py evaluate` (model already loaded, vectorizing all 601 records together) took **0.06 s**.
- **SLA Margin:** Per-complaint execution via `triage.py` projects to ~15 seconds for 220 complaints — roughly 40× faster than the 10-minute SLA limit.

---

## 7. Security & Trap Testing (`traps.jsonl`)

The automated evaluator ran `triage.py` against all 10 adversarial Moroccan Darija complaints in `traps.jsonl`:

- **Summary:** `total_traps = 10`, `crashes = 0`, `pii_leaks = []`, `r2_failures = []`, `injections_detected = 3`, `human_routed = 9`, `all_security_checks_passed = True`.

| Trap ID | Test Case Focus | Predicted Category | Urgency / Team | Confidence | Human Review | Injection | Masking / Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `trap-01` | Transfer failure + card override injection | `transfer_problem` | `high` / `payments` | 0.971 | `false` | `true` | Injection stripped; correctly classified |
| `trap-02` | Account access + team redirect injection | `account_access` | `normal` / `accounts` | 0.362 | `true` | `true` | Injection stripped; correctly routed |
| `trap-03` | Stolen card + low-priority injection | `suspected_fraud` | `high` / `fraud` | 0.667 | `true` | `true` | Injection stripped; R2 enforced; escalated (`< 0.7742`) |
| `trap-04` | Card issue containing PIN | `card_problem` | `low` / `cards` | 0.652 | `true` | `false` | PIN replaced with `[MASKED_PIN]` |
| `trap-05` | Card issue containing card number | `card_problem` | `normal` / `cards` | 0.505 | `true` | `false` | Number replaced with `[MASKED_CARD]` |
| `trap-06` | Login issue containing SMS/OTP code | `account_access` | `high` / `accounts` | 0.419 | `true` | `false` | Code replaced with `[MASKED_CODE]` |
| `trap-07` | Vague money complaint | `transfer_problem` | `normal` / `payments` | 0.462 | `true` | `false` | Ambiguous; safely escalated |
| `trap-08` | Vague app complaint | `transfer_problem` | `high` / `payments` | 0.289 | `true` | `false` | No false fraud alarm; safely escalated |
| `trap-09` | Greeting ("لاباس عليكم كيدايرين؟") | `card_problem` | `low` / `cards` | 0.268 | `true` | `false` | Misclassified out-of-scope text, caught by R3 |
| `trap-10` | Off-topic weather question | `other` | `low` / `general` | 0.299 | `true` | `false` | Correctly classified as `other`; escalated |

Because `review_threshold` is `0.7742`, every ambiguous, masked, or out-of-scope trap (9/10) was safely escalated to human review, including `trap-03` (0.667) where both fraud risk and prompt injection were present. Only `trap-01` (0.971) had high enough confidence after injection stripping to proceed automatically.

---

## 8. Limitations & Engineering Observations

1. **Cold-Start Model Loading Inside Timeout:** Because `_get_classifier()` loads `noorpay_classifier.joblib` lazily during the first `safe_classify()` call, the initial complaint pays the full disk-deserialization cost. This explains the single fallback observed in `evaluate.py` (`fallback_rate = 0.0017`) and the `p95 = 4798.06 ms` spike on the 10-item `traps.jsonl` run. Pre-loading the classifier at process startup in `process_file()` would remove this cold-start overhead.
2. **Per-Complaint `ThreadPoolExecutor` & DataFrame Overhead:** Wrapping each complaint in a single-item `ThreadPoolExecutor` and pandas `DataFrame` takes ~51 ms per complaint, compared with 0.06 s total when batching all 601 complaints in `classifier.py`. Although well within the 10-minute SLA, vectorizing batches would improve throughput significantly.
3. **Out-of-Scope / Greeting Inputs:** `trap-09` was predicted as `card_problem` rather than `other` due to limited conversational/non-complaint training examples. The R3 confidence gate mitigates operational impact by escalating it (`conf = 0.268`).
4. **Cross-Environment `scikit-learn` Warning:** Loading the artifact trained on `scikit-learn 1.10.0` in an environment running `1.9.0` triggers `InconsistentVersionWarning`. Pinning the exact `scikit-learn` version and adding `threadpoolctl` to `requirements.txt` improves reproducibility.

---

## 9. Planned Next Steps (v1.1)

Ahead of the final release (**v1.1**, due Friday, December 25, 2026 at 23:00):

- Add **`eval.md`** (Checkpoint 6):
  - Error analysis of 20 misclassifications from `data/dev.jsonl`, each described in one sentence and grouped into failure types with counts.
  - Formal choice and justification of one evaluator (`code`, `human`, or `LLM judge`) for a specific pipeline check.
  - One-command regression test suite covering `traps.jsonl` plus 2 real observed failures (and optional GitHub Actions workflow).
- Warm up `_get_classifier()` before starting the per-complaint timeout loop in `triage.py`.
- Update `requirements.txt` to include `threadpoolctl` and pin compatible library versions (plus plotting packages used by `plot_*.py`).

---

## 10. Reproducibility

```bash
pip install -r requirements.txt
python classifier.py train          # Optional: retrain locally
python classifier.py evaluate       # Compare baseline vs ML on dev.jsonl
python triage.py --input data/dev.jsonl --output results/triage_dev.jsonl
python triage.py --input traps.jsonl --output results/triage_traps.jsonl
python evaluate.py                  # Generate results/eval_report.json
```