# Condition ranking: DDXPlus (200 test patients, 49 conditions)

| Ranker · evidence | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| bayes · initial | 30.0% | 49.5% | 68.0% |
| bayes · adaptive x1 | 73.0% | 82.5% | 90.0% |
| bayes · adaptive x2 | 91.0% | 98.0% | 99.5% |
| bayes · full | 95.5% | 99.0% | 99.5% |

- Adaptive questioning asked 27.5 yes/no items per patient over 2 rounds
- `initial` = only the first complaint; `full` = every symptom the patient has (upper bound)
