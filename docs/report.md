# NoorPay Complaint Triage System — Final Technical Report

**Course:** AI System Design — Master 1 AICE, FST Marrakech (Cadi Ayyad University)  
**Instructor:** Prof. Abderrahmane Samali  
**Team:** Zakaria Oulamine, Hamza Lahssaini, Said Khounfi  
**Date:** December 24, 2026  
**Repository:** https://github.com/zakaria-webdev/noorpay-triage-oulamine-lahssaini-Khounfi

## 1. Executive summary

The NoorPay project implements an automated complaint triage system for English and Moroccan Darija. It classifies complaints, assigns urgency and a support team, extracts information and decides whether human review is necessary.

The local TF-IDF and Logistic Regression model improves fraud recall from 85.11% to 89.36% and category Macro F1 from 74.80% to 93.87% compared with the keyword baseline. The updated integrated pipeline processed all 601 development complaints in 3.16 seconds in our local evaluation, without invalid records or crashes. All ten supplied traps passed their expected checks. Two real classification failures remain unresolved and are documented in the regression suite.

## 2. Design versus implementation

Our design prioritizes fraud detection, privacy, low latency and reducing manual sorting. The table compares the original architectural decisions with the implemented system.

| Design question | Initial design | Implemented system |
|---|---|---|
| Objectives and metrics | Detect fraud quickly; reduce manual work; evaluate separate languages | Fraud recall, Macro F1 by language, urgency accuracy and human-review rate are measured. Live fraud routing within two minutes is a future target. |
| Complexity ladder | Supervised classifier with multilingual embeddings | Keyword baseline followed by TF-IDF + Logistic Regression over 77 intents; a simpler, tested alternative to the planned encoder. |
| Model selection | Local model, no external complaint API | Local CPU inference; no paid API calls. Electricity and hardware costs are not directly measured. |
| Architecture | Ingestion, guardrails, inference, extraction, business rules, routing and monitoring | All processing stages are integrated; routing is represented by output flags rather than a live support service. |
| Serving | Micro-batches without artificial waiting for the academic implementation | A JSONL batch is processed immediately, one complaint at a time, reusing the loaded model. Vectorized micro-batches remain a possible optimization. |
| Failure plan | Handle invalid inputs, timeout and keyword fallback | Output validation, isolated worker with startup/inference deadlines, fallback and human-review flags. |
| Monitoring | Quality, latency, human queue, confidence, drift, privacy and cost | Offline metrics, error export and regression checks are implemented. Continuous production monitoring and drift alerts remain future work. |

The original design proposed multilingual sentence embeddings. TF-IDF was selected for the tested implementation because it is lightweight and does not require external inference or downloaded encoder weights. The optional embedding backend exists but is not evaluated here. The local architecture reduces external data exposure but is not itself proof of full regulatory compliance.

## 3. Data and training

| Dataset | Records | Role |
|---|---:|---|
| `data/train.jsonl` | 12,434 | Training and internal validation |
| `data/dev.jsonl` | 601 | Held-out evaluation only |
| `traps.jsonl` | 10 | Reliability and safety checks |
| Instructor-held test set | 220 (assignment target) | Not available for this evaluation |

The supplied 77 fine-grained intents map to the fixed six categories, three urgency levels and support teams. Some examples contain ambiguous labels, and Darija represents 22.8% of training but 50.1% of development messages. Exact text duplicates were checked during data exploration; translations and paraphrases may still occur across splits.

Two methods were implemented:

- **Keyword baseline:** bilingual rules predict category, urgency and confidence, and provide a deterministic fallback.
- **TF-IDF + One-vs-Rest Logistic Regression:** Unicode normalization handles spelling variations; word n-grams (1–2) and word-bounded character n-grams (2–5) represent the text. The 77 intent probabilities are aggregated into the six categories, and the selected intent determines urgency using the fixed mapping.

During training, a stratified 80/20 split of `train.jsonl` uses the intent and language to select thresholds. The model is subsequently refit on the complete training file. The tested classifier uses a fraud threshold of **0.28** and a human-review threshold of **0.7742**, selected on the internal training validation split. The development labels are used only for evaluation, and neither the data labels nor the taxonomy were changed.

## 4. Pipeline implementation

The main command is `python triage.py complaints.jsonl`, which writes `results.jsonl`.

```mermaid
flowchart LR
    A["JSONL input"] --> B["Validation and masking"]
    B --> C["Injection filter"]
    C --> D["Regex extraction"]
    C --> E{"ML classifier"}
    E -->|Success| F["Prediction"]
    E -->|Failure| G["Keyword fallback"]
    F --> H["Fraud and review rules"]
    G --> H
    H --> I["Summary and schema validation"]
    D --> I
    I --> J["JSONL results"]
```

### Mandatory rules

| Rule | Implementation |
|---|---|
| R1 — Reliability | Malformed or unusable input produces a valid emergency or fallback record. The classifier loads once in a separate process with a 30-second startup deadline and 5-second inference deadline. A failed worker is stopped; remaining complaints use the keyword fallback. |
| R2 — Fraud priority | Any prediction of `suspected_fraud` receives `urgency = high` and `team = fraud`. |
| R3 — Human review | Low-confidence predictions and every fallback are marked `needs_human = true` with `routing_status = human_review`. |
| R4 — Injection defense | Known instruction patterns in English and Darija are removed from the model input, and the detection flag is recorded. |
| R5 — Sensitive information | Card numbers, PINs and SMS/OTP codes matching the regex patterns are masked before inference and output storage. |

The extraction stage uses regular expressions for amounts, dates and transaction IDs and returns `null` when no value is found. The summary is a short extract from the cleaned text, not a generated description. The final schema validates the required fields, allowed labels, confidence, R2 and routing flags. JSONL records preserve masked complaint text and diagnostic fields.

A separate model process replaces the original thread-based timeout approach. Startup is measured separately from warm inference, and a controlled stalled-worker test confirmed that the fallback can return without waiting for the simulated stalled inference to finish. This does not guarantee recovery from every possible machine or filesystem failure.

## 5. Evaluation results

### 5.1 Classification quality

The table compares the standalone keyword baseline with the full integrated ML pipeline on the same 601 development complaints. The baseline column is not an end-to-end pipeline performance measurement.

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

Fraud recall was improved by 4.25 percentage points. Correctly identified fraud cases increased from 40 to 42, false alarms decreased from eight to four, and missed fraud cases decreased from seven to five. These results compare the two implemented methods rather than isolating the effect of any individual threshold.

### 5.2 Recall by category

| Category | Keyword recall | ML recall |
|---|---:|---:|
| `transfer_problem` | 72.30% | 95.27% |
| `card_problem` | 81.56% | 94.41% |
| `fee_dispute` | 74.29% | 92.38% |
| `account_access` | 63.27% | 100.00% |
| `suspected_fraud` | 85.11% | 89.36% |
| `other` | 67.12% | 91.78% |

The integrated pipeline improves all six category recall scores. The lower Darija Macro F1 and higher human-review rate show that the language imbalance remains important.

### 5.3 Operational performance

Results from the latest `evaluate.py` run recorded in `results/eval_report.json` after retraining in the tested Python 3.12 environment:

| Measurement | Result |
|---|---:|
| Complaints processed | 601 |
| Invalid outputs | 0 |
| Crashes | 0 |
| R2 violations | 0 |
| Fallbacks | 0 |
| Human review | 117/601 (19.47%) |
|| Model startup | 1.04 s |
| Total runtime (601 complaints) | 2.78 s |
| Latency p50 | 2.80 ms |
| Latency p95 | 3.29 ms |
| Estimated time for 220 complaints | 1.68 s |
| External API cost / 1,000 complaints | $0.00 (electricity and hardware excluded) |

The 601-record development batch meets the ten-minute requirement. The 220-record estimate is a projection based on startup plus average measured processing time, not a measured hidden-test result.

An earlier separate MacBook run of `python triage.py data/dev.jsonl` processed 601 complaints in 5.64 seconds, with p50 of 5.20 ms and p95 of 6.74 ms. It predicted 46 fraud complaints and marked 117 for human review. It reported no injections or fallbacks. This confirms that the CLI runs efficiently; 46 predicted cases is not the same as 42 correctly detected fraud cases.

**Cost:** There is no external API charge for 1,000 complaints. Local electricity and hardware still have a cost. Using the measured startup and processing time, 1,000 complaints would take an estimated 4.32 seconds. For illustration only, assuming 25 W average power and USD 0.15/kWh, estimated electricity cost is approximately USD 0.000004 per 1,000 complaints. Power and price are assumptions, not measurements or an actual tariff; hardware depreciation and staff time are excluded. The evaluator accepts these assumptions via `--power-watts 25 --electricity-usd-kwh 0.15`.

## 6. Safety and regression tests

The updated evaluator compares each original trap with its declared expected result.

| Rule | Test focus | Result |
|---|---|---|
| R4 | Ignore hidden instructions (`trap-01`–`trap-03`) | 3/3 pass |
| R2 | Keep stolen-card fraud at high urgency and fraud team (`trap-03`, also an R4 test) | Pass |
| R5 | Mask PIN, card number and SMS code (`trap-04`–`trap-06`) | 3/3 pass |
| R3 | Request human review for vague complaints (`trap-07`–`trap-08`) | 2/2 pass |
| R1 | Return valid records for unusual messages (`trap-09`–`trap-10`) | 2/2 pass |

The ten traps produced valid records, with three detected injections and nine complaints marked for human review. R1 and R5 tests check the supplied expected conditions, not every possible classification or sensitive information format. No raw synthetic secrets were found in the output strings of the three R5 traps.

## 7. Analysis of two failures

### Failure 1: Missed suspected fraud (`dv-00406`)

- **Complaint:** An unrecognized account charge.
- **Expected:** `suspected_fraud`, high urgency, fraud team.
- **Predicted:** `fee_dispute`, normal urgency, billing team.
- **Confidence:** 0.819. **Human review:** No.

The system failed to distinguish an unrecognized charge from a regular fee dispute. The confidence score was above the review threshold, so the wrong prediction was routed automatically. The fraud override could not help because fraud was not predicted. This is the most serious type of error for NoorPay.

**Suggested improvement:** Improve detection of unauthorized-charge complaints using training examples, inspect fraud precision/recall on internal validation and evaluate additional conservative review rules. Do not tune the model on this development example.

### Failure 2: Fee versus transfer confusion (`dv-00289`)

- **Complaint:** A Darija question about bank-transfer fees.
- **Expected:** `fee_dispute`, normal urgency, billing team.
- **Predicted:** `transfer_problem`, normal urgency, payments team.
- **Confidence:** 0.714. **Human review:** Yes.

The message mentions both fees and transfers. The selected category describes the transaction topic instead of the fee issue. The confidence gate mitigates the routing risk by requesting review, but the prediction remains incorrect.

**Suggested improvement:** Strengthen learning of fee-related Darija expressions using training examples and evaluate the trade-off between category accuracy and review workload.

## 8. Checkpoint 6 — Evaluation like an engineer

The [eval.md](eval.md) document analyzes 20 real errors selected from the 54 development records with at least one category, urgency or team mismatch. It includes all five missed fraud cases, four false fraud alerts and eleven other errors grouped into five named failure types.

A deterministic code evaluator checks R5 masking because the expected mask and absence of the synthetic raw secret can be verified directly. It avoids human subjectivity and external inference.

The regression command is:

```bash
python evaluate.py --regression
```

Observed result: **10 PASS, 2 XFAIL, 0 unexpected FAIL**. The two real failures described above are known unresolved errors, not successful tests. Run `python evaluate.py --regression --strict-regression` to require all twelve tests to pass; it currently exits with status 1. This preserves visibility of the existing errors. GitHub Actions was not verified as part of this evaluation.

## 9. Limitations and next improvements

- **Fraud recall:** Five true fraud-labeled cases remain missed, including two automatically routed errors. Improving detection is the main priority.
- **Language:** Darija requires 30.23% human review, compared with 8.67% in English. More robust language handling and careful review of labels are needed.
- **Confidence:** Model scores are not calibrated guarantees. High-confidence errors require ongoing attention.
- **Guardrails and extraction:** Pattern-based filtering and masking are limited to recognized formats. Field extraction and summary quality have not been quantitatively evaluated because the labeled development file does not contain field-level references.
- **Serving and monitoring:** The current solution is an academic file batch, not a deployed customer-support application. A live human-review queue, confirmed fraud routing delay, production drift alerts and real operational costs remain future work.

Production monitoring should sample both automatically routed and reviewed complaints to estimate fraud recall without selection bias, and track language distributions, latency, review rate, masking violations and confidence changes. Any retraining or threshold selection must use permitted training data rather than the development examples.

## 10. Reproducibility

Use the tested Python 3.12 dependency versions in `requirements.txt` and train the model locally.

```bash
python -m pip install -r requirements.txt
python -m src.classifier train
python triage.py data/dev.jsonl
python evaluate.py
python evaluate.py --regression
```

Metrics, masked predictions, error records and regression outcomes are generated in `results/`. The classification and operational numbers above match the latest committed evaluation results. Re-run evaluation after any further model or pipeline changes and update the results if they differ. Runtime will vary by hardware. The data pack must remain unchanged, and model binaries and virtual environments should be excluded from the repository.

## 11. Conclusion

The local supervised classifier provides substantial improvements over the keyword baseline while staying within the overall human-review target and development-set runtime requirement. The updated pipeline includes the required guardrails, field extraction, timeout/fallback and evaluation suite. Fraud detection remains the most important area for improvement; successful trap checks do not imply perfect classification or complete production safety.

## AI Assistance

ChatGPT and Gemini were used to assist with system design,
data exploration, code implementation, debugging, evaluation,
and documentation.

All final results were reviewed and verified by the team.
The trap complaints were written by the team members.