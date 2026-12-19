# NoorPay complaint data analysis


Card and transfer problems account for **54.2%** of training complaints. Suspected fraud accounts for **7.9%**. Darija rises from **22.8%** of training messages to **50.1%** of development messages. These differences make fraud recall and separate language scores essential for evaluation.


## Category and language counts

| category | Train EN | Train Darija | Train total | Dev EN | Dev Darija | Dev total |
| --- | --- | --- | --- | --- | --- | --- |
| account_access | 743 | 243 | 986 | 23 | 26 | 49 |
| card_problem | 2764 | 884 | 3648 | 86 | 93 | 179 |
| fee_dispute | 1808 | 449 | 2257 | 57 | 48 | 105 |
| other | 1116 | 355 | 1471 | 35 | 38 | 73 |
| suspected_fraud | 767 | 219 | 986 | 24 | 23 | 47 |
| transfer_problem | 2400 | 686 | 3086 | 75 | 73 | 148 |
| All | 9598 | 2836 | 12434 | 300 | 301 | 601 |

## Data quality

Both files have complete fields, unique IDs and no blank or repeated messages. No IDs or exact texts appear in both files. This check cannot rule out translations or paraphrases.

Each of the 77 training intents maps consistently to one category, urgency and team. All fraud records in both files have high urgency and the fraud team.

## Five Doubtful Training Labels

The following complaints have potentially ambiguous labels.
We suggest alternative categories without modifying the original dataset.

| ID | Text | Intent | Original category | Suggested category | Reason for review |
|---|---|---|---|---|---|
| tr-02560 | I need a Visa card | visa_or_mastercard | other | card_problem | The customer may want to order a Visa card. |
| tr-06039 | There is a €1 fee on my account I didn't authorize | extra_charge_on_statement | fee_dispute | suspected_fraud | The customer did not authorize the charge. |
| tr-01295 | I want a refund on a direct debit. | direct_debit_payment_not_recognised | suspected_fraud | fee_dispute | The customer requests a refund without mentioning fraud. |
| tr-09747 | Do you accept cash? | top_up_by_cash_or_cheque | transfer_problem | other | The customer asks a general question about cash acceptance. |
| tr-06260 | How do i verify my card? | verify_top_up | transfer_problem | card_problem | The customer asks about card verification. |

Some complaints can have different interpretations. For example,
an unauthorized fee may indicate fraud, while a refund request
may be a fee dispute. These examples show the importance of
understanding the customer's intent. 

## Language and message length

The median training message has 7 words in Darija and 10 in English. Only 1.76% of training messages contain digits.

## Design implications

- **Classification.** A failed transfer and a disputed transfer fee share vocabulary but require different teams. Compare keyword rules with the multilingual classifier on these confusing cases.
- **Language.** Short Darija messages can mix Arabic script with French loanwords. Spelling variations can reduce keyword coverage. Measure macro F1 separately for each language.
- **Fraud.** Track fraud recall alongside per-category accuracy. Route detected fraud to the fraud team with high urgency, including cases flagged for human review.
- **Extraction.** Return empty values when transaction details are absent. Test extraction and masking with the team’s own synthetic cases.
- **Urgency.** Complaints within the same category can have
  different urgency levels. The system must consider the
  customer's specific issue.
- **Human review.** Ambiguous complaints and low-confidence
  predictions should be reviewed by a human to reduce
  classification errors.
---
## Conclusion

The analysis reveals class imbalance, language differences
and ambiguous labels. These findings support the use of a
multilingual classifier, separate evaluation for each language,
fraud detection rules and human review for uncertain predictions.
