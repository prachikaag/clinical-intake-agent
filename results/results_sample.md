# Results: sample (5 patients, offline mode)

| Run | nDCG@10 | P@10 | Recall@100 | MRR |
|---|---|---|---|---|
| bm25 | 0.972 | 0.100 | 1.000 | 0.900 |
| hybrid | 0.972 | 0.100 | 1.000 | 0.900 |
| hybrid+checker | 1.000 | 0.100 | 1.000 | 1.000 |

- Eligibility label accuracy: 94.1% over 17 labeled pairs
- Citation faithfulness: 100.0% of 102 evidence quotes found in the note
- Time per patient: 0.00s; LLM calls: 0; tokens in/out: 0/0
