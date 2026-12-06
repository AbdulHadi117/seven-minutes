# Entity evaluation (M3c)

- Labels: LLM-generated. Dev writer (gemini, 199 rows) used for alias/cue tuning; test = other writers (839 rows, 393 with no entity).
- Metrics are micro-averaged over (row, key) pairs.

## Systems

| system | dev F1 | test F1 | test precision | test recall | test exact-set acc | test FP rate (no-entity rows) |
|---|---|---|---|---|---|---|
| naive aliases (no cues, no fuzzy) | 0.8908 | 0.9437 | 0.9151 | 0.9742 | 0.9261 | 0.0636 |
| aliases + cues | 0.9309 | 0.9537 | 0.9392 | 0.9686 | 0.9404 | 0.0254 |
| aliases + cues + fuzzy (final) | 0.9309 | 0.9537 | 0.9392 | 0.9686 | 0.9404 | 0.0254 |

## Per key, final system (test)

| key | precision | recall | F1 | support | false positives |
|---|---|---|---|---|---|
| spencer | 0.900 | 1.000 | 0.947 | 18 | 2 |
| chris | 0.706 | 1.000 | 0.828 | 24 | 10 |
| jill | 1.000 | 1.000 | 1.000 | 19 | 0 |
| excella | 1.000 | 1.000 | 1.000 | 16 | 0 |
| uroboros | 1.000 | 0.963 | 0.981 | 27 | 0 |
| stars | 1.000 | 1.000 | 1.000 | 13 | 0 |
| umbrella | 0.742 | 0.958 | 0.836 | 24 | 8 |
| tricell | 1.000 | 1.000 | 1.000 | 18 | 0 |
| progenitor | 1.000 | 0.952 | 0.976 | 21 | 0 |
| raccoon | 1.000 | 1.000 | 1.000 | 20 | 0 |
| mansion | 0.909 | 1.000 | 0.952 | 20 | 2 |
| evolution | 0.950 | 1.000 | 0.974 | 19 | 1 |
| humanity | 1.000 | 0.700 | 0.824 | 30 | 0 |
| virus | 0.750 | 0.968 | 0.845 | 31 | 10 |
| launch | 0.960 | 0.960 | 0.960 | 25 | 1 |
| code | 1.000 | 1.000 | 1.000 | 20 | 0 |
| bsaa | 1.000 | 1.000 | 1.000 | 15 | 0 |
| ada | 1.000 | 1.000 | 1.000 | 17 | 0 |
| birkin | 1.000 | 1.000 | 1.000 | 15 | 0 |
| sheva | 1.000 | 1.000 | 1.000 | 15 | 0 |
| plagas | 1.000 | 1.000 | 1.000 | 14 | 0 |
| leon | 1.000 | 1.000 | 1.000 | 17 | 0 |
| claire | 1.000 | 1.000 | 1.000 | 18 | 0 |
| barry | 1.000 | 1.000 | 1.000 | 16 | 0 |
| nemesis | 1.000 | 1.000 | 1.000 | 15 | 0 |
| africa | 1.000 | 0.842 | 0.914 | 19 | 0 |
| alex_wesker | 1.000 | 1.000 | 1.000 | 17 | 0 |
| project_w | 1.000 | 1.000 | 1.000 | 19 | 0 |

## Final system by writer (test)

| writer | F1 | FP rate | rows |
|---|---|---|---|
| gpt | 0.9717 | 0.0136 | 460 |
| perplexity | 0.9390 | 0.0606 | 379 |

## Done-check status

| check | status |
|---|---|
| micro-F1 >= 0.85 | PASS (0.9537) |
| FP rate on no-entity rows <= 0.1 | PASS (0.0254) |
