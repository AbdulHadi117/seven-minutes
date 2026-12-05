# Intent evaluation (M3a)

- Test set: LLM_test.csv, 1363 rows (LLM-generated, not human-typed; never used for tuning)
- Best ML model (grouped CV): lr, param 10.0, threshold 0.0

## Baseline ladder (test set)

| rung | macro-F1 | accuracy |
|---|---|---|
| majority | 0.0179 | 0.0983 |
| keyword_rules | 0.5182 | 0.4828 |
| nb_ml_only | 0.8402 | 0.8481 |
| lr_ml_only | 0.8422 | 0.8496 |
| svm_ml_only | 0.8396 | 0.8474 |
| lr_overrides | 0.8422 | 0.8496 |
| lr_hybrid_full | 0.8422 | 0.8496 |

## Per-class, final hybrid (test set)

| intent | precision | recall | F1 | support |
|---|---|---|---|---|
| stalling | 0.907 | 0.971 | 0.938 | 140 |
| bluffing | 0.868 | 0.880 | 0.874 | 142 |
| threatening | 0.878 | 0.963 | 0.919 | 135 |
| flattery | 0.811 | 0.943 | 0.872 | 141 |
| lore_question | 0.806 | 0.933 | 0.865 | 134 |
| insult | 0.806 | 0.800 | 0.803 | 140 |
| negotiation | 0.934 | 0.901 | 0.917 | 141 |
| begging | 0.926 | 0.926 | 0.926 | 135 |
| small_talk | 0.892 | 0.607 | 0.722 | 122 |
| other | 0.651 | 0.534 | 0.587 | 133 |

## Per-class, grouped CV on train (hybrid, out-of-fold)

| intent | precision | recall | F1 | support |
|---|---|---|---|---|
| stalling | 0.843 | 0.825 | 0.834 | 137 |
| bluffing | 0.755 | 0.837 | 0.794 | 129 |
| threatening | 0.824 | 0.921 | 0.870 | 127 |
| flattery | 0.660 | 0.735 | 0.695 | 132 |
| lore_question | 0.784 | 0.940 | 0.855 | 166 |
| insult | 0.608 | 0.462 | 0.525 | 104 |
| negotiation | 0.768 | 0.702 | 0.734 | 104 |
| begging | 0.880 | 0.913 | 0.896 | 104 |
| small_talk | 0.832 | 0.760 | 0.794 | 104 |
| other | 0.740 | 0.548 | 0.630 | 135 |

## Grouped CV macro-F1 (train)

| rung | params | cv macro-F1 |
|---|---|---|
| majority | lore_question | 0.0236 |
| keyword_rules |  | 0.4887 |
| nb | 0.1 | 0.7291 |
| nb | 0.3 | 0.6964 |
| nb | 0.5 | 0.6799 |
| nb | 1.0 | 0.6391 |
| lr | 1.0 | 0.7419 |
| lr | 3.0 | 0.7517 |
| lr | 10.0 | 0.7589 |
| lr | 30.0 | 0.7588 |
| svm | 0.1 | 0.7286 |
| svm | 0.3 | 0.7395 |
| svm | 1.0 | 0.7425 |
| svm | 3.0 | 0.7483 |

## Prediction sources (test, final hybrid)

| source | rows |
|---|---|
| model | 1352 |
| override:what_will_it_take | 8 |
| override:negated_praise_just | 3 |

## Latency (preprocess + predict, per message)

- p50 3.3 ms, p95 6.4 ms, max 18.3 ms

## Done-check status

| check | status |
|---|---|
| macro-F1 >= 0.8 | PASS (0.8422) |
| p95 latency < 100 ms | PASS |
| per-class F1, grouped split | PASS |
| confusion matrices | PASS |
| best model saved | PASS |
| sentiment metrics | PENDING (3b) |
| entity metrics | PENDING (3c) |
