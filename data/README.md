# NoorPay data pack

The same data for every group. NoorPay is fictional; the complaints are real customer-service
queries from two public research datasets, relabelled for this assignment.

## Files

| File | Rows | Use |
|---|---|---|
| `train.jsonl` | 12,434 | Labelled examples. Use as many as you want to build your methods. |
| `dev.jsonl` | 601 | Labelled test set. Measure and compare your methods on it. Never train on it. |
| `taxonomy.md` | | The 6 categories, the routing table and the urgency rules. Fixed: do not change it. |

A third set, the **hidden test set** (about 200 complaints), is kept by the instructor and given
out only at the start of the defense session.

Each line is one JSON object:

```json
{"id": "dv-00003", "text": "I have multiple of the same transaction", "lang": "en",
 "intent": "transaction_charged_twice", "category": "fee_dispute", "urgency": "high", "team": "billing"}
```

- `lang` is `en` (English) or `darija` (Moroccan Arabic). About a quarter of `train` and half of
  `dev` is Darija.
- `intent` is one of the 77 original fine-grained labels. `category`, `urgency` and `team` follow
  from it through `taxonomy.md`.
- The input your pipeline reads only has `id` and `text`.

## Things to know about this data

- These are short chat messages, mostly one sentence. They rarely contain an amount, a date or a
  transaction ID, so those fields will often be empty: that is expected.
- The labels are not perfect. Some Darija messages carry a label that does not match their text.
  Finding a few of them is a good thing to mention in your report.
- Several Darija messages can be translations of the same English question, so some near-duplicates
  exist across files.

## Sources and licence

- English: **BANKING77**, Casanueva et al., *Efficient Intent Detection with Dual Sentence
  Encoders*, NLP4ConvAI 2020. Licence CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- Darija: **ArBanking77** (Moroccan test set), Jarrar et al., *ArBanking77: Intent Detection Neural
  Model and a New Dataset in Modern and Dialectical Arabic*, ArabicNLP 2023. Licence CC BY-SA 4.0.
  https://github.com/SinaLab/ArBanking77

Changes made for this course: exact duplicates removed, the 77 intents mapped to 6 categories with
an urgency and a team, and the data split into the files above. This pack is shared under
**CC BY-SA 4.0**, with credit to both sources.
