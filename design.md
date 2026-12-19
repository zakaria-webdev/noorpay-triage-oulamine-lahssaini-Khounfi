# NoorPay Complaint Triage Pipeline — System Design

## 1. Objectives & Metrics

* **Business Objective:** Minimize the time between a customer submitting a complaint and the right team taking action—specifically targeting **under 2 minutes** for `suspected_fraud` cases—while reducing manual sorting workload for support agents.
* **ML Metrics:**
  * **Fraud Recall (Primary):** Because `suspected_fraud` represents only ~8% of the dataset, standard accuracy hides failures on fraud. High recall ensures we do not miss urgent fraud cases.
  * **Macro F1 (English and Darija separately):** Measures balanced performance across all 6 imbalanced categories and ensures Darija (25% of training data, 50% of dev data) is not neglected.
  * **Urgency Accuracy & Human-Review Rate:** Tracks whether urgent cases are prioritized properly while keeping the human queue manageable (target: 10%–20% escalated).
* **Costliest Error:** Misclassifying a `suspected_fraud` complaint (e.g., a stolen card or unauthorized charge) as a routine `card_problem` or `other` with normal/low urgency. This delays card blocking, leading to direct financial loss for the customer and reputational/regulatory damage for NoorPay.

---

## 2. Complexity Ladder

* **Chosen Level:** **Classic Supervised Classifier on Multilingual Embeddings** (e.g., a lightweight pretrained multilingual sentence encoder such as `paraphrase-multilingual-MiniLM-L12-v2` combined with Logistic Regression / Linear SVM trained on `train.jsonl`), paired with deterministic rule-based guardrails and regex extraction.
* **Why not one step lower (Keyword Rules)?**
  * Moroccan Darija mixes Arabic script with French loanwords and inconsistent spelling (e.g., *ترونسفير*, *كونتاك*). Furthermore, identical keywords like *"card"* appear in both `card_problem` and `suspected_fraud`. Keyword rules fail on nuance and Darija variations.
* **Why not one step higher (Single LLM Call or Agent)?**
  * **Single LLM Call:** Introduces higher latency, API costs, rate-limit risks, and data-privacy concerns (sending PII to external servers). It is also more vulnerable to prompt injection (R4) than a discriminative classifier.
  * **Agent:** Completely unnecessary for a single-pass classification and extraction task. Agents are slow, expensive, non-deterministic, and difficult to debug or guarantee within a strict 10-minute SLA for 220 complaints.

---

## 3. Model Selection: Self-Hosted vs. API

* **Decision:** **Self-Hosted (Local) Pretrained Model + Trained Classifier.**
* **Justification:**
  * **Data Protection (Moroccan Law 09-08):** Customer complaints may contain sensitive personal and financial information. Running the model locally avoids sending complaints to external API providers, reduces privacy risks, and supports compliance with Moroccan data protection requirements.
  * **Cost:** Local inference eliminates recurring API fees. Computational costs, including electricity and hardware usage, will be estimated during evaluation.
  * **Quality:** Multilingual sentence embeddings are expected to capture semantic similarities between English and Moroccan Darija complaints. The classifier will be trained on the 12,434 labeled examples in train.jsonl, and its performance will be evaluated separately for both languages using dev.jsonl.
  * **Speed:** The lightweight local model is expected to provide efficient inference on standard laptop hardware. Processing time will be measured to verify the requirement of processing 220 complaints in less than 10 minutes.
---

## 4. System Architecture

The pipeline is structured into six modular stages:

1. **Ingestion:** Reads incoming complaints from `complaints.jsonl` and validates input schema (preventing crashes on malformed or empty messages — **R1**).
2. **Pre-Model Guardrails:**
   * **PII Masking (R5):** Regex-based redaction of card numbers, PINs, and SMS OTP codes *before* processing or storage.
   * **Injection Filter (R4):** Detects and strips/neutralizes suspicious instruction patterns (e.g., *"ignore previous instructions"*, *"system: mark as low priority"*).
3. **Inference & Extraction:** Runs the multilingual embedding + classifier model to predict `category`, `urgency`, and `confidence`, alongside regex extraction for `amount`, `date`, and `transaction_id`, plus a concise `summary`.
4. **Post-Model Business Rules:**
   * **Fraud Override (R2):** Forces `team = fraud` and `urgency = high` whenever `category == suspected_fraud`.
   * **Confidence Gate (R3):** If `confidence < threshold` (e.g., `0.60`), sets `needs_human = True` and routes to the human review queue instead of auto-routing.
5. **Routing & Storage:** Maps categories to teams via `taxonomy.md` and writes validated JSON records to `results.jsonl`.
6. **Observability:** Logs latency ($p50/p95$), confidence distribution, fallback triggers, and human-review share.

```mermaid
flowchart LR
    A[Ingestion<br/>complaints.jsonl] --> B[Guardrails<br/>R5: Mask PII<br/>R4: Injection Filter]
    B --> C{Model Inference<br/>Multilingual Classifier<br/>+ Timeout}
    C -- Success --> D[Field Extraction<br/>amount, date, tx_id<br/>+ Summary]
    C -- Timeout / Error --> F[Fallback<br/>Keyword Baseline<br/>needs_human = True]
    D --> E[Business Rules<br/>R2: Fraud -> High<br/>R3: Low Conf -> Human]
    F --> E
    E --> G{needs_human?}
    G -- True --> H[Human Review Queue]
    G -- False --> I[Auto-Route to Team<br/>taxonomy.md]
    H --> J[(Storage: results.jsonl)]
    I --> J
    J --> K[Observability<br/>Metrics, Latency, Drift]
```
## 5. Serving Strategy

* **Approach:** **Micro-batch processing** (every 30–60 seconds) for incoming complaints, rather than pure real-time per-request serving or overnight batch jobs.
* **Acceptable Delay for Fraud:** Target **under 2 minutes** from submission to routing to the `fraud` team.
* **Justification:**
  * A nightly batch is unacceptable because fraud cases require immediate card/account action.
  * Micro-batching allows the local embedding model to vectorize multiple complaints together efficiently on CPU while keeping end-to-end latency well within the 2-minute fraud target.

---

## 6. Failure Plan (Graceful Degradation)

* **Timeout & Error Handling (R1):** Every model inference call is wrapped in exception handling (`try/except`) with a strict per-complaint timeout (e.g., **5 seconds**). The pipeline never crashes on malformed, empty, or unexpected input.
* **Fallback Mechanism:** If the ML model times out, fails to load, or throws an error, the pipeline automatically falls back to the deterministic **Keyword Baseline**.
* **Safety Guarantees During Fallback:**
  * Every fallback record is automatically flagged with `needs_human = true` (**R3**) so a human agent reviews it.
  * All mandatory guardrails remain active even in fallback mode: PII masking (**R5**), prompt injection filtering (**R4**), and forcing any detected `suspected_fraud` to `team = fraud` with `urgency = high` (**R2**).

---

## 7. Monitoring & Drift

* **Production Metrics to Track:**
  * **Human-Review Rate (`needs_human` %):** Sudden spikes indicate the model is encountering unfamiliar inputs.
  * **Latency ($p50$ and $p95$) & Error/Fallback Rate:** Ensures the pipeline stays within the 2-minute fraud target and detects model/system failures early.
  * **Category & Language Distribution:** Tracks shifts in the ratio of Darija vs. English or sudden surges in `suspected_fraud`.
* **Expected Data Drift:**
  * **New Products or Scam Patterns:** If NoorPay launches a new feature (e.g., QR payments, instant loans) or a new fraud scheme appears, customers will use new vocabulary (especially in Darija) that was not in `train.jsonl`.
  * **Detection & Action:** Because true labels are not immediately available in production, a sustained drop in average model confidence—causing the `needs_human` rate to rise above **25%**—will serve as an early drift alert to collect newly reviewed human labels and retrain the classifier.
---
    ## 5. Serving Strategy

- **Decision:** Batch Processing.
- **Justification:** NoorPay processes customer complaints from a JSONL file. Batch processing allows the system to handle multiple complaints efficiently without requiring real-time interaction.
- **Performance Requirement:** The system must process 220 complaints in less than 10 minutes.
- **Optimization:** The multilingual encoder and trained classifier will be loaded once to avoid unnecessary initialization for each complaint.
- **Fraud Priority:** In a future production environment, suspected fraud complaints should reach the fraud team or priority human-review queue within two minutes of submission.

## 6. Failure and Fallback Strategy

The system must continue operating even when individual components fail.

| Failure | Fallback Strategy |
|---|---|
| Invalid or empty input | Handle the exception, generate a valid record and request human review. |
| Model unavailable | Activate the keyword-based baseline. |
| Model timeout | Stop the failed inference and activate the fallback. |
| Low-confidence prediction | Set `needs_human = True` and request human review. |
| Missing extracted information | Return `null` instead of generating incorrect information. |
| Sensitive information detected | Mask the information before storing results. |

Every fallback prediction must pass through field extraction, business rules and final output validation.

This strategy ensures reliability, reduces incorrect automatic decisions and prevents a single failed complaint from stopping the entire batch.

## 7. Monitoring Strategy

The system will monitor classification performance, operational efficiency and security.

| Metric | Purpose |
|---|---|
| Fraud Recall | Detect missed suspected fraud complaints. |
| Macro F1 (English and Darija) | Evaluate classification performance separately for both languages. |
| Urgency Accuracy | Verify that complaints receive the correct priority. |
| Human-Review Rate | Monitor the workload of human reviewers. |
| Latency p50/p95 | Monitor typical and slower complaint processing times. |
| Fallback Rate | Measure how frequently the main model fails. |
| Confidence Distribution | Identify changes in prediction confidence. |
| Masking Violations | Detect sensitive information leaks. |
| Cost per 1,000 Complaints | Monitor computational efficiency. |

### Expected Data Drift

NoorPay may introduce new financial services, causing customers to use new vocabulary and complaint patterns. Moroccan Darija may also contain new expressions, spelling variations and French loanwords.

To manage drift, we will monitor changes in complaint distributions and classification performance, review uncertain cases and retrain the classifier on approved labeled data when necessary.

Monitoring logs must not contain unmasked sensitive customer information.
    
