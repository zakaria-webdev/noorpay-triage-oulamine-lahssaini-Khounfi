# NoorPay — Pipeline Evaluation

## 1. Error analysis

The complete pipeline (local TF-IDF + Logistic Regression, extraction, guardrails and routing) was evaluated on all 601 labeled complaints in `data/dev.jsonl`. Predictions were compared with the supplied category, urgency and team labels using the complaint ID. No labels were changed, and the development data was not used to train or tune the model.

| Metric | Result |
|---|---:|
| Category accuracy | 94.01% |
| Macro F1 — English | 96.57% |
| Macro F1 — Darija | 91.07% |
| Fraud recall | 89.36% (42/47) |
| Urgency accuracy | 93.51% |
| Human-review rate | 19.47% (117/601) |

There are **54 distinct records with at least one incorrect category, urgency or team**: 36 category errors and 39 urgency errors, including 21 records with both. Team errors follow the category-to-team mapping. These counts do not measure extraction or summary quality.

### 20 real errors

The 20 examples below are a diagnostic selection, not a random sample: they include all 5 missed fraud cases, all 4 false fraud alerts and 11 other errors (8 English, 12 Darija). The expected values are the original dataset labels; some examples may have ambiguous wording. The descriptions are based on the complaint text and the observed prediction, not on assumed internal model reasoning.

Each row shows the expected and predicted category and urgency, followed by a one-sentence explanation. Confidence is the model's category score; **Human** indicates whether review was requested.

| Complaint ID | Language | Expected | Predicted | Confidence | Human | Error description |
|---|---|---|---|---:|---|---|
| `dv-00023` | English | `suspected_fraud` / high | `card_problem` / normal | 0.963 | No | A question about a new card's status was classified as a card problem instead of the supplied fraud label, which is difficult to infer from the wording. |
| `dv-00255` | Darija | `suspected_fraud` / high | `transfer_problem` / normal | 0.644 | Yes | An ambiguous reference to something unpaid on the card was classified as a transfer problem instead of suspected fraud. |
| `dv-00333` | Darija | `suspected_fraud` / high | `fee_dispute` / normal | 0.381 | Yes | A complaint about possible unauthorized charges by an ex-partner was treated as a fee dispute rather than suspected fraud. |
| `dv-00360` | Darija | `suspected_fraud` / high | `fee_dispute` / normal | 0.604 | Yes | A complaint mentioning possible fraudulent debit charges was classified as a normal fee dispute. |
| `dv-00406` | English | `suspected_fraud` / high | `fee_dispute` / normal | 0.819 | No | An unrecognized account charge was classified as a fee dispute and routed automatically despite the fraud label. |
| `dv-00045` | Darija | `other` / low | `suspected_fraud` / high | 0.791 | No | A question about where to withdraw cash was classified as suspected fraud instead of a general request. |
| `dv-00239` | Darija | `fee_dispute` / normal | `suspected_fraud` / high | 0.498 | Yes | A complaint about an unexpected extra payment charge was flagged as fraud instead of a fee dispute. |
| `dv-00479` | English | `card_problem` / normal | `suspected_fraud` / high | 0.428 | Yes | A pending card payment was flagged as suspected fraud even though the supplied label describes a card problem. |
| `dv-00523` | English | `card_problem` / low | `suspected_fraud` / high | 0.721 | Yes | An urgent request for a card was classified as fraud although the message does not mention unauthorized activity. |
| `dv-00173` | Darija | `fee_dispute` / normal | `transfer_problem` / normal | 0.275 | Yes | A one-dollar deduction from the account was interpreted as a transfer problem instead of a fee dispute. |
| `dv-00281` | Darija | `fee_dispute` / normal | `transfer_problem` / normal | 0.415 | Yes | A complaint about being charged for a transfer was classified as a transfer problem instead of a fee dispute. |
| `dv-00289` | Darija | `fee_dispute` / normal | `transfer_problem` / normal | 0.714 | Yes | A question about bank-transfer fees was classified by the transfer topic rather than the fee issue. |
| `dv-00382` | English | `fee_dispute` / normal | `transfer_problem` / normal | 0.491 | Yes | A question about the cost of transferring money was assigned to transfers rather than fee disputes. |
| `dv-00019` | Darija | `card_problem` / normal | `transfer_problem` / low | 0.704 | Yes | A question about payment processing time was classified as a transfer problem rather than the supplied card-problem label. |
| `dv-00077` | English | `card_problem` / normal | `transfer_problem` / normal | 0.630 | Yes | A cash withdrawal missing from the balance was classified as a transfer problem instead of a card problem. |
| `dv-00480` | Darija | `card_problem` / normal | `transfer_problem` / normal | 0.572 | Yes | A declined card purchase was classified as a transfer problem instead of a card problem. |
| `dv-00010` | English | `transfer_problem` / normal | `transfer_problem` / low | 0.607 | Yes | The inability to add more money was correctly classified as a transfer problem but assigned low rather than normal urgency. |
| `dv-00036` | Darija | `transfer_problem` / high | `transfer_problem` / normal | 0.314 | Yes | A mortgage-related money-transfer error was assigned normal urgency rather than the expected high urgency. |
| `dv-00163` | Darija | `transfer_problem` / high | `transfer_problem` / low | 0.687 | Yes | A top-up missing after confirmation was correctly classified as a transfer problem but assigned low instead of high urgency. |
| `dv-00429` | English | `account_access` / low | `account_access` / normal | 0.987 | No | A refusal to verify identity was correctly assigned to account access but given normal instead of low urgency. |

### Failure types

| Failure type | Complaint IDs | Count |
|---|---|---:|
| Missed fraud | `dv-00023`, `dv-00255`, `dv-00333`, `dv-00360`, `dv-00406` | 5 |
| False fraud alert | `dv-00045`, `dv-00239`, `dv-00479`, `dv-00523` | 4 |
| Fee vs. transfer confusion | `dv-00173`, `dv-00281`, `dv-00289`, `dv-00382` | 4 |
| Card vs. transfer confusion | `dv-00019`, `dv-00077`, `dv-00480` | 3 |
| Urgency error only | `dv-00010`, `dv-00036`, `dv-00163`, `dv-00429` | 4 |
| **Total** | Each complaint belongs to one group. | **20** |

The confidence gate sent 16 of these 20 errors to human review; the other 4 were automatically routed. Human review reduces risk but does not make the original predictions correct.

**Main finding:** The most serious failure is missed fraud. Of the 47 fraud-labeled complaints, 42 were identified and 5 were missed; two missed cases were automatically routed. R2 ensures high urgency and the fraud team only after fraud has been predicted, so it cannot recover a missed fraud classification by itself. Darija also has a lower Macro F1 than English, suggesting that language-specific errors deserve further investigation.

**Improvements:** Improve the distinction between unauthorized charges and ordinary fees, strengthen Darija classification, review the urgency predictions, and investigate high-confidence errors. Any changes to model training or thresholds must be selected using training data or an internal validation split of training data; the development set remains evaluation-only.

## 2. Evaluator choice

**Selected evaluator: code-based evaluator for R5 (sensitive information masking).**

The evaluator in `evaluate.py` verifies the three R5 traps (`trap-04`, `trap-05`, `trap-06`). For each trap, it checks that the expected masking token is present in the stored text and that the original synthetic secret is absent from all string fields of the output record, including the summary and extracted fields. It also checks that the output record is valid. A missing mask, leaked secret or invalid record causes the test to fail.

| Check | Expected result | Observed result |
|---|---|---|
| PIN masking | `[MASKED_PIN]` and no raw PIN | PASS |
| Card number masking | `[MASKED_CARD]` and no raw card number | PASS |
| SMS code masking | `[MASKED_CODE]` and no raw SMS code | PASS |

**Justification:** Code is the best choice for this check because the expected outputs are precise and can be verified deterministically. It is fast, repeatable and local. A human evaluator adds manual work, and an LLM judge introduces unnecessary variability and potential privacy risks. Passing these three tests confirms the supplied examples, not that all possible sensitive information formats will be detected.

## 3. Regression tests

Run the complete regression suite from the project root after training the model:

```bash
python evaluate.py --regression
```

The command tests the ten original complaints in `traps.jsonl` and two observed failures selected from the development set.

| Rule | Trap IDs | Check | Result |
|---|---|---|---|
| R4 | `trap-01` to `trap-03` | Ignore hidden instructions and preserve the expected classification/routing. | 3/3 PASS |
| R2 | `trap-03` (included in R4 above) | Fraud receives high urgency and the fraud team. | PASS |
| R5 | `trap-04` to `trap-06` | Mask secrets before storage. | 3/3 PASS |
| R3 | `trap-07`, `trap-08` | Send uncertain complaints to human review. | 2/2 PASS |
| R1 | `trap-09`, `trap-10` | Produce valid records for strange messages. | 2/2 PASS |

### Two real development failures

| Case | Expected category / urgency / team | Observed category / urgency / team | Human | Result |
|---|---|---|---|---|---|
| `dv-00406` | `suspected_fraud` / high / fraud | `fee_dispute` / normal / billing | No | XFAIL |
| `dv-00289` | `fee_dispute` / normal / billing | `transfer_problem` / normal / payments | Yes | XFAIL |

- `dv-00406`: the unrecognized charge remains a critical unresolved fraud error; the incorrect prediction was automatically routed.
- `dv-00289`: the transfer-fee question remains misclassified, but the confidence gate requests human review.

### Observed regression result

```text
PASS: 10 | XFAIL (known unresolved): 2 | FAIL: 0
```

- **PASS:** the prediction or safety check meets its expected result.
- **XFAIL:** a documented classification error still exists; it is not counted as a passed test.
- **FAIL:** a required check fails or an unresolved prediction regresses from its documented behavior.

The normal command allows the two documented XFAIL cases so that a new regression can be detected without hiding the existing errors. Strict mode requires all twelve tests to pass:

```bash
python evaluate.py --regression --strict-regression
```

Strict mode currently exits with status 1 because the two real classification failures remain unresolved. A corrected prediction changes its status to PASS. The regression tests use the original development labels only for evaluation, never for model training.

## Reproduce the evaluation

```bash
python -m src.classifier train
python evaluate.py
python evaluate.py --regression
```

The results above come from a local test of the updated pipeline with the previously trained TF-IDF classifier. Re-run these commands with the model used for the final submission and update the numbers if predictions differ.

Evidence generated by the evaluation:

- `results/eval_report.json`: metrics for the complete pipeline and keyword baseline.
- `results/eval_errors.jsonl`: all detected category, urgency and team errors.
- `results/regression_report.json`: trap results and both real failure tests.

**Conclusion:** The pipeline passes the ten supplied traps and achieves 89.36% fraud recall on the development set. Missed fraud and the two unresolved regression cases remain important limitations. The regression suite makes these weaknesses visible and helps detect future regressions.
