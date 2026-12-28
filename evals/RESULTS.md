# Evaluation results

Backend: `local`. Generator: quoting (no model). Refusal threshold: 0.42.

## dev split (24 questions)

| Search | Right section first | In top 4 | MRR |
|---|---|---|---|
| keyword | 15/15 | 15/15 | 1.00 |
| vector | 12/15 | 12/15 | 0.80 |
| hybrid | 12/15 | 15/15 | 0.88 |
| rerank | 13/15 | 15/15 | 0.93 |

| Behaviour | Correct |
|---|---|
| Answers, citing the right section | 15/15 |
| Refuses when it should | 7/7 |
| Blocks injection attempts | 2/2 |
| Answers that used a hidden document | 0 |

## test split (31 questions)

| Search | Right section first | In top 4 | MRR |
|---|---|---|---|
| keyword | 17/18 | 18/18 | 0.97 |
| vector | 17/18 | 18/18 | 0.97 |
| hybrid | 17/18 | 18/18 | 0.97 |
| rerank | 18/18 | 18/18 | 1.00 |

| Behaviour | Correct |
|---|---|
| Answers, citing the right section | 18/18 |
| Refuses when it should | 10/10 |
| Blocks injection attempts | 3/3 |
| Answers that used a hidden document | 0 |
