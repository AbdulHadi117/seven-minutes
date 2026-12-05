# Sentiment and emotion evaluation (M3b)

- Data: 1038 LLM-labelled rows from 3 writers (not human-typed)
- Protocol: nested leave-one-writer-out. Each row is predicted by a model that never saw its writer; hyperparameters are chosen inside the training writers only.
- Caveat: the 3b rule thresholds were tuned on the gemini writer, so the rule baseline is slightly optimistic on that fold.
- Scores below are the mean of per-writer macro-F1.

## Sentiment

| system | mean macro-F1 | accuracy (pooled) |
|---|---|---|
| majority | 0.1965 | 0.4258 |
| VADER only | 0.5552 | 0.5809 |
| VADER + lexicon rules (3b baseline) | 0.6488 | 0.6551 |
| learned, no intent features | 0.7437 | 0.7428 |
| learned + intent features (final) | 0.7651 | 0.7697 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| positive | 0.744 | 0.765 | 0.755 | 243 |
| neutral | 0.718 | 0.881 | 0.791 | 353 |
| negative | 0.851 | 0.683 | 0.758 | 442 |

## Emotion

| system | mean macro-F1 | accuracy (pooled) |
|---|---|---|
| majority | 0.0869 | 0.3536 |
| lexicon + phrases + sarcasm rules (3b baseline) | 0.4857 | 0.5539 |
| learned, no intent features | 0.6030 | 0.6378 |
| learned + intent features (final) | 0.6472 | 0.6705 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| anger | 0.667 | 0.531 | 0.591 | 177 |
| fear | 0.808 | 0.684 | 0.741 | 117 |
| joy | 0.600 | 0.690 | 0.642 | 100 |
| admiration | 0.688 | 0.693 | 0.691 | 137 |
| mockery | 0.514 | 0.393 | 0.445 | 140 |
| neutral | 0.692 | 0.826 | 0.753 | 367 |

## Final system by held-out writer

| writer | sentiment F1 | emotion F1 | rows |
|---|---|---|---|
| gemini | 0.8302 | 0.7947 | 199 |
| gpt | 0.8644 | 0.7122 | 460 |
| perplexity | 0.6006 | 0.4347 | 379 |

## Done-check status

| check | status |
|---|---|
| sentiment mean macro-F1 >= 0.75 | PASS (0.7651) |
| emotion mean macro-F1 >= 0.6 | PASS (0.6472) |
| confusion matrices | PASS |
| model saved | PASS |
