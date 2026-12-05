# Sentiment and emotion evaluation (M3b)

- Test split: 839 rows (writers other than gemini); dev split: 199 rows (gemini), used only for tuning
- Labels are LLM-generated, not human-typed

## Sentiment (test)

| system | macro-F1 | accuracy |
|---|---|---|
| majority | 0.2033 | 0.4386 |
| VADER only | 0.5569 | 0.5721 |
| VADER + emotion lexicon (final) | 0.6327 | 0.6389 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| positive | 0.604 | 0.720 | 0.657 | 193 |
| neutral | 0.558 | 0.914 | 0.693 | 278 |
| negative | 0.929 | 0.389 | 0.548 | 368 |

## Emotion (test)

| system | macro-F1 | accuracy |
|---|---|---|
| majority | 0.0861 | 0.3480 |
| lexicon + phrases + sarcasm (final) | 0.4524 | 0.5292 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| anger | 0.776 | 0.252 | 0.380 | 151 |
| fear | 0.862 | 0.266 | 0.407 | 94 |
| joy | 0.812 | 0.338 | 0.477 | 77 |
| admiration | 0.723 | 0.427 | 0.537 | 110 |
| mockery | 0.778 | 0.183 | 0.296 | 115 |
| neutral | 0.451 | 0.983 | 0.618 | 292 |

## Dev vs test (overfitting check)

| split | sentiment F1 | emotion F1 |
|---|---|---|
| dev | 0.7190 | 0.6185 |
| test | 0.6327 | 0.4524 |

## Done-check status

| check | status |
|---|---|
| sentiment macro-F1 >= 0.75 | FAIL (0.6327) |
| emotion macro-F1 >= 0.6 | FAIL (0.4524) |
| confusion matrices | PASS |
