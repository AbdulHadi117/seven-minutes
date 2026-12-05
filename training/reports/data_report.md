# Data report (M1)

- Rows: 1250
- Groups: 668

## Class balance

| intent | rows | groups | mean words | max chars |
|---|---|---|---|---|
| stalling | 137 | 92 | 7.5 | 60 |
| bluffing | 129 | 84 | 8.4 | 65 |
| threatening | 127 | 82 | 8.0 | 60 |
| flattery | 132 | 87 | 7.4 | 68 |
| lore_question | 166 | 121 | 6.2 | 63 |
| insult | 104 | 26 | 7.2 | 66 |
| negotiation | 104 | 26 | 8.9 | 69 |
| begging | 104 | 26 | 6.5 | 56 |
| small_talk | 104 | 26 | 5.7 | 46 |
| other | 143 | 98 | 4.5 | 42 |

![class balance](class_balance.png)

## Dropped during cleaning

| reason | rows |
|---|---|
| duplicate | 7 |
| conflict_with_negotiation | 1 |

## M1 done checks

| check | status |
|---|---|
| zero duplicates in train | PASS |
| groups single-intent | PASS |
| >= 100 per intent | PASS |
| class balance plot | PASS |
| LLM-generated test set | PRESENT |
| train/test leakage | run training.check_leakage |
