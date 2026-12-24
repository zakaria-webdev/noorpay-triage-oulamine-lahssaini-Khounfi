# NoorPay Complaint Triage Pipeline — System Design

## 1. Objectives & Metrics

* **Business Objective:** Minimize the time between a customer submitting a complaint and the right team taking action—specifically targeting **under 2 minutes** for `suspected_fraud` cases—while reducing manual sorting workload for support agents.
* **ML Metrics:**
  * **Fraud Recall (Primary):** Because `suspected_fraud` represents only ~8% of the dataset, standard accuracy hides failures on fraud. High recall ensures we do not miss urgent fraud cases.
  * **Macro F1 (English and Darija separately):** Measures balanced performance across all 6 imbalanced categories and ensures Darija (approximately 23% of training data and 50% of development data) is not neglected.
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
* **Baseline and Evaluation:** The keyword-based approach will 
  be implemented as a baseline and compared with the supervised 
  classifier on the same development dataset. Model thresholds 
  will be selected using internal training validation.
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
   * **Priority Human Review:** Suspected fraud complaints requiring human review must retain high urgency and remain assigned to the fraud team.
5. **Routing & Storage:** Maps categories to teams via `taxonomy.md` and writes validated JSON records to `results.jsonl`.
6. **Observability:** Logs latency ($p50/p95$), confidence distribution, fallback triggers, and human-review share.

```mermaid
flowchart LR
    A[Ingestion<br/>complaints.jsonl] --> B[Guardrails<br/>R5: Mask PII<br/>R4: Injection Filter]
    B --> C{Model Inference<br/>Multilingual Classifier<br/>+ Timeout}
    C -- Success --> D[Field Extraction<br/>amount, date, tx_id<br/>+ Summary]
    C -- Timeout / Error --> F[Fallback<br/>Keyword Baseline<br/>needs_human = True]
    D --> E[Business Rules<br/>R2: Fraud -> High<br/>R3: Low Conf -> Human]
    F --> D
    E --> G{needs_human?}
    G -- True --> H[Human Review Queue]
    G -- False --> I[Auto-Route to Team<br/>taxonomy.md]
    H --> J[(Storage: results.jsonl)]
    I --> J
    J --> K[Observability<br/>Metrics, Latency, Drift]
```

---

   ## 5. Serving Strategy

- **Decision:** Micro-batch Processing.

- **Approach:** The system will process incoming complaints in small batches instead of processing each complaint individually or waiting for one large batch. In a future production environment, micro-batches will be processed every 30–60 seconds.

- - **Academic Implementation:** The final academic implementation processes complaints sequentially from a JSONL file without artificial waiting intervals. The local classifier is loaded once and reused throughout the batch.

- **Justification:** Micro-batching balances computational efficiency and response time. It allows the multilingual encoder to generate embeddings for multiple complaints simultaneously while reducing waiting time.

- **Performance Requirement:** The system must process 220 complaints in less than 10 minutes. The optimal batch size will be determined through performance testing.

- **Optimization:** The multilingual encoder and trained classifier will be loaded once and reused for all micro-batches, avoiding unnecessary initialization and reducing computational overhead.

- **Fraud Priority:** In a future production environment, the system aims to route suspected fraud complaints to the fraud team or priority human-review queue within two minutes of submission.
---

## 6. Failure Plan (Graceful Degradation)

- **Timeout & Error Handling (R1):** Model inference will use exception handling (`try/except`) and an explicit timeout mechanism. Invalid, empty or unexpected inputs will be handled without interrupting the entire pipeline.

- **Fallback Mechanism:** If the ML model times out, fails to load or encounters an error, the system will activate the deterministic Keyword Baseline.

- **Failure Scenarios:**

| Failure | Fallback Strategy |
|---|---|
| Invalid or empty input | Generate a valid record and request human review. |
| Model startup exceeds 30 seconds | Activate the Keyword Baseline. |
| Inference exceeds 5 seconds | Stop the worker process and activate the fallback. |
| Model unavailable or failed | Process remaining complaints using the Keyword Baseline. |
| Low-confidence prediction | Set `needs_human = true`. |
| Missing extracted information | Return `null`. |
| Fallback prediction | Require human review. |

- **Safety Rules During Fallback:**
  - **R2:** Detected suspected fraud must retain high urgency and be assigned to the fraud team.
  - **R3:** Every fallback prediction must be flagged with `needs_human = true`.
  - **R4:** Hidden instructions must be ignored.
  - **R5:** Sensitive information must be masked.

- **Final Validation:** Every fallback record must pass through field extraction, business rules, output validation and sensitive data masking before storage.

- **Performance:** The system aims to process 220 complaints in less than 10 minutes. Total batch execution time will be measured to verify this requirement.

This strategy aims to ensure that individual failures do not interrupt the entire pipeline while maintaining reliability, security and service availability.

---

## 7. Monitoring & Drift

The system will monitor classification quality, operational performance, reliability and data security.

### Production Metrics

| Metric | Purpose |
|---|---|
| Fraud Recall | Detect missed suspected fraud complaints. |
| Macro F1 (English and Darija) | Evaluate classification quality separately for both languages. |
| Urgency Accuracy | Verify that complaints receive the correct priority. |
| Human-Review Rate | Monitor human-review workload separately for English and Darija. |
| Latency (p50/p95) | Monitor processing speed and identify delays. |
| Error and Fallback Rate | Detect model and system failures. |
| Confidence Distribution | Detect changes in prediction confidence separately for both languages. |
| Category and Language Distribution | Detect changes in complaint patterns and language usage. |
| Masking Violations | Detect sensitive information leaks. |
| Cost per 1,000 Complaints | Monitor computational efficiency. |

Classification quality metrics, including Fraud Recall, Macro F1 and Urgency Accuracy, will be calculated using verified labels obtained from a representative sample of both automatically routed and human-reviewed complaints. This approach helps identify missed fraud cases and reduces evaluation bias. Fraud routing delay will also be monitored against the two-minute target.

### Expected Data Drift

- **New Products:** New services, such as QR payments or instant loans, may introduce unfamiliar vocabulary and complaint patterns.
- **New Fraud Patterns:** New types of fraud may reduce the classifier's detection performance.
- **Language Variations:** Moroccan Darija may introduce new expressions, spelling variations and French loanwords.

### Drift Detection and Corrective Actions

A sustained decrease in model confidence or a human-review rate above 25% will trigger a drift investigation.

The corrective actions are:

1. Investigate the cause of the alert.
2. Collect and verify new labels through human review.
3. Retrain the classifier on approved labeled data.
4. Evaluate the updated model before deployment.

Monitoring logs must not contain unmasked sensitive customer information.
