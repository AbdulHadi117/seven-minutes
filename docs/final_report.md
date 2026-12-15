# Seven Minutes: Final Report

Single-player desktop game (pygame-ce, Python 3.14). The player is trapped with Albert Wesker for 7:00 and types free text. A classical-ML NLP pipeline reads each message and drives Wesker's Patience and Ego meters and his replies. Course project, solo, offline.

Every number below comes from a report file in `training/reports/` or from a command run locally. Where a number is missing, the text says so.

---

## 1. Problem and design

**Goal.** Interpret free-text player messages well enough to run a fair interrogation game, using classical ML only (no transformers, no web, no backend, no database).

**Pipeline.** `preprocess` (spaCy lemmas, negation tags, flags) → intent classifier (TF-IDF + logistic regression, keyword overrides, low-confidence fallback to `other`) → sentiment and emotion (learned layer over VADER and lexicon features) → entity extraction (28 keys, aliases, cues, fuzzy matching) → rule engine → reply bank.

**Intents (10):** stalling, bluffing, threatening, flattery, lore_question, insult, negotiation, begging, small_talk, other.

**Phases:** Toying 0:00-2:00, Irritated 2:00-5:00, Desperate 5:00-7:00.

**Endings (3):** `win_codes` (Wesker slips the launch codes), `lose_attack` (Patience reaches 0), `lose_timeout` (7:00 passes).

**Dialogue.** Wesker's lines are hand-written and original (no Capcom quotes): 8 variants per intent and phase (240 lines) plus tag, lore, gate, event, ending and fallback pools. Replies are retrieved, not generated. The NLP output and engine state select the pool. Only liked-lore replies echo the player's words, through an `{entity}` slot. No line repeats within a run until every candidate pool is exhausted.

---

## 2. Data

- Training set `data/clean/train.csv`: 1250 rows, 668 groups. Every intent has at least 104 rows.
- Test set `data/test/LLM_test.csv`: 1363 rows, LLM-generated, never used for tuning.
- Splits are grouped, so paraphrases of one seed sentence stay on one side.
- Cleaning dropped 7 duplicates and 1 label conflict (`data_report.md`).
- Four intents (insult, negotiation, begging, small_talk) have 104 rows from only 26 groups each, so they have lower diversity than the others.
- The train/test leakage check script exists (`training.check_leakage`). Its output is not included in the reports used for this document, so leakage results are **unverified here**.
- Sentiment and emotion data: 1038 LLM-labelled rows from 3 writers (gemini 199, gpt 460, perplexity 379).
- Entity data: gemini (199 rows) for alias and cue tuning; gpt and perplexity (839 rows, 393 with no entity) for testing.
- All labels in these sets are LLM-generated. None are human-labeled.

| intent | rows | groups |
|---|---|---|
| stalling | 137 | 92 |
| bluffing | 129 | 84 |
| threatening | 127 | 82 |
| flattery | 132 | 87 |
| lore_question | 166 | 121 |
| insult | 104 | 26 |
| negotiation | 104 | 26 |
| begging | 104 | 26 |
| small_talk | 104 | 26 |
| other | 143 | 98 |

---

## 3. Models and metrics

### 3.1 Intent (LLM test set, 1363 rows)

| rung | macro-F1 | accuracy |
|---|---|---|
| majority | 0.0179 | 0.0983 |
| keyword_rules | 0.5182 | 0.4828 |
| NB (ML only) | 0.8402 | 0.8481 |
| LR (ML only) | 0.8422 | 0.8496 |
| SVM (ML only) | 0.8396 | 0.8474 |
| LR + overrides | 0.8422 | 0.8496 |
| LR hybrid (final) | 0.8422 | 0.8496 |

- Final model: logistic regression, C = 10, grouped 5-fold CV macro-F1 0.7589.
- The overrides and the confidence fallback never changed an outcome on the test set (the only differences were 11 rows routed by two overrides, with identical scores). They are **unvalidated**.
- Per-class test F1 is highest for stalling (0.938), begging (0.926), threatening (0.919) and negotiation (0.917). It is lowest for `other` (0.587) and `small_talk` (0.722).
- Grouped-CV F1 is lowest for `insult` (0.525) and `other` (0.630).
- Latency: p50 3.0 ms, p95 3.5 ms, max 5.2 ms (preprocess + predict).

### 3.2 Sentiment and emotion (nested leave-one-writer-out, mean macro-F1)

| task | VADER/rules baseline | learned + intent features (final) | gate |
|---|---|---|---|
| sentiment | 0.6488 | 0.7651 | 0.75 |
| emotion | 0.4857 | 0.6472 | 0.60 |

- The gates (0.75 and 0.60) were set by the build assistant, not by the course plan.
- The perplexity-writer fold is weak (sentiment 0.6006, emotion 0.4347). Gemini and gpt folds score 0.71-0.86.
- Weakest emotion classes: mockery (F1 0.445) and anger (0.591).
- Sentiment and emotion were **not evaluated on human-typed data**.

### 3.3 Entities (28 keys, test, final system)

- Micro-F1 0.9537, precision 0.9392, recall 0.9686, false-positive rate on no-entity rows 0.0254.
- Naive alias matching scored 0.9437. Fuzzy matching changed nothing.
- Weakest keys: humanity (recall 0.700), chris (precision 0.706), umbrella (precision 0.742), virus (precision 0.750, 10 false positives).
- The score is optimistic: the labelling writers saw the alias list.
- On human-typed playtest messages (section 6): micro-F1 0.949, precision 1.000, recall 0.903, FP rate 0.000.

---

## 4. Engine design and anti-exploit

**Meters.** Patience (starts 100) and Ego (starts 35), clamped to 0-100. Patience drains over time per phase (0.10/0.20/0.30 per second). Ego decays at 0.03 per second. Each message applies per-intent deltas, then phase multipliers, entity effects, sentiment and emotion effects, and tag effects.

**Win gate.** All of the following must hold:
1. The message is intent `lore_question` and carries entity `launch` or `code`.
2. Ego was at least 80 before the message was applied.
3. An earlier lore question about an entity outside {launch, code} exists.

Demands for the codes (threatening, begging, negotiation) never win. Ego of 80 alone never wins.

**Anti-exploit rules.**
- Repeated flattery decays (factor 0.55 per prior flattery), and per-intent cooldowns cut gains (x0.3).
- Near-duplicate messages (Jaccard 0.8 over the last 10 turns) cost 5 Patience and give no Ego.
- Empty, gibberish and symbol-only input costs Patience only (8 and 6) and Wesker answers furiously.
- Sarcasm costs 4 Patience and gives no Ego.
- A code question that fails the gate costs 4 Patience.
- Events: 3 backup hints (naming an unseen Ego entity, never the win condition) and 4 Wesker interruptions at seeded random times.

---

## 5. Simulation results (`python -m engine.sim`)

| bot | win | attack | timeout |
|---|---|---|---|
| pure_stall | 0.0% | 100.0% | 0.0% |
| pure_flattery | 0.0% | 0.0% | 100.0% |
| flatter5_plus_launch | 0.0% | 100.0% | 0.0% |
| mixed_random | 0.0% | 100.0% | 0.0% |
| spam | 0.0% | 100.0% | 0.0% |
| strategist | 100.0% | 0.0% | 0.0% |

- Targets met: pure-stall wins < 10%, pure-flattery wins < 5%, and the 5-flattery + launch exploit does not win.
- The `strategist` bot is an **oracle**: it reads Ego directly and bypasses the NLP. Its 100% win rate shows that perfect play is easy, not that real players will win.
- Earlier runs recorded in the project notes: the strategist wins 96% at noise 0.4 and 57% at noise 0.6. These are from earlier runs, not from the output above.

**Tests.** `python -m pytest -q`: 180 passed, 2 warnings (VADER deprecation warnings from `codecs.open`).

---

## 6. Human playtest results

**Setup.** Classmates played on one machine over one session. Testers were asked for consent, were told not to type personal data, and were tagged `fan` (knows Resident Evil) or `new`. Logs are JSONL (one per session, no names or accounts).

### 6.1 Gameplay (`playtest_analysis.md`)

- 16 sessions logged, 13 completed, 3 abandoned or too short and excluded.
- **Cohorts: 12 `fan`, 1 `new`** (completed sessions). The sample says almost nothing about non-fans.
- Endings: win_codes 1 (8%), lose_attack 12 (92%), lose_timeout 0.
- **Win rate 7.7%** (95% Wilson interval 1%-33%, n = 13). This is below the 20%-50% tuning guide, but the interval is too wide to prove it. The guide is descriptive, not a pass/fail gate.
- Messages per game: median 18 (min 11, max 24). Game length: median 196 s of 420 s. Median end time: win 158 s, loss by attack 201 s.
- Peak Ego: median 46. One session reached Ego 80, and it ended in a win.
- Gate failures: 0 (gate_prior) and 0 (gate_ego).
- 257 messages. 28 (11%) were empty and triggered furious replies.
- Mean intent confidence 0.50, with 58% of messages below 0.5.
- Latency (this machine): NLP p50 18.0 ms, p95 26.0 ms, max 80.6 ms (target < 100 ms, pass). Reply p95 26.0 ms, max 80.9 ms (target < 1000 ms, pass).
- The manual UI checklist (55+ FPS, intro, options persistence, endings, missing-media and missing-model screens, resize) was run and passed, according to the project owner. FPS and startup time were not logged in a report file, so no numbers are given here.

### 6.2 Intent accuracy on human-typed messages (`playtest_report.md`)

- 216 messages (after excluding flagged, empty and duplicate messages), used for evaluation only, never for training or tuning.
- **Labels were assigned by the build assistant (an LLM), not by humans.** They are drafts. Many errors fall on rows flagged as ambiguous. The generated report header says "human-labeled", and that is incorrect.
- **Intent macro-F1 0.283, accuracy 0.426** (LLM test set: 0.842).
- Macro-F1 is unstable: stalling has 2 rows, bluffing 4, negotiation 4, small_talk 7, and begging none.

| intent | precision | recall | F1 | support |
|---|---|---|---|---|
| stalling | 0.000 | 0.000 | 0.000 | 2 |
| bluffing | 0.077 | 0.250 | 0.118 | 4 |
| threatening | 0.385 | 0.312 | 0.345 | 16 |
| flattery | 0.364 | 0.242 | 0.291 | 33 |
| lore_question | 0.868 | 0.596 | 0.707 | 99 |
| insult | 0.250 | 0.320 | 0.281 | 25 |
| negotiation | 0.250 | 0.500 | 0.333 | 4 |
| small_talk | 0.133 | 0.286 | 0.182 | 7 |
| other | 0.318 | 0.269 | 0.292 | 26 |

- Weighted F1 is 0.476. Micro F1 is 0.443.
- Top confusions (true → predicted): flattery → insult (11), lore_question → small_talk (9), lore_question → flattery (7), lore_question → insult (7), other → begging (7).
- The most confident errors include "spencer was selfish you arent" (flattery → insult, 0.92) and "humantiy will be dead?" (lore_question → threatening, 0.92). Confidence is not calibrated.
- Likely effect on play (**hypothesis, not verified**): lore questions read as insults cost about -8 Patience instead of -1, which would explain 12 of 13 losses by attack. Per-turn logs would be needed to confirm this.
- Sentiment and emotion were not labeled on this set.

---

## 7. NLP regression set (`regression_report.md`)

50 hand-written tricky sentences. The expected labels are **unreviewed drafts**, so no threshold was set.

| category | correct | total |
|---|---|---|
| negation | 5 | 10 |
| sarcasm | 6 | 8 |
| sarcasm_control | 2 | 2 |
| mixed | 5 | 6 |
| control | 11 | 13 |

- Overall intent: 29 / 39 scored sentences. 11 sentences are flag checks, not scored for intent.
- Negation tagging works: all 10 negation sentences carry `not_` tokens in the model input. An earlier "absent" result came from the report checking the wrong field and was fixed.
- Flag checks: all pass after the same fix.
- Real misses include "you are a pathetic coward" → other, "nice weather today huh" → other (0.82) and "I'm not begging, I'm offering a trade" → begging (0.80).
- One override fired (`what_do_you_want` → negotiation).

---

## 8. Limitations

- All model metrics except the playtest are on LLM-generated, LLM-labeled data. The LLM test score (0.842) does not predict real-input performance (0.283 on human-typed messages).
- The playtest labels are also LLM-assigned, with no second labeler or agreement score.
- The playtest set is small: 216 messages, 13 completed sessions, 12 of them `fan`, 1 `new`, on one machine. The win rate (7.7%) is statistically unproven.
- Entity scores are optimistic. Sentiment and emotion gates were set by the assistant, and the perplexity-writer fold is weak.
- The overrides and the confidence fallback never changed an outcome on the LLM test set, so they are unvalidated.
- `other` and `small_talk` are weak classes. `insult` is weak in grouped CV (0.525).
- The classical model cannot resolve negation and sarcasm. Praise is often read as insult.
- The win gate depends on the model labelling the code question as `lore_question` with a `launch` or `code` entity.
- The strategist bot is an oracle, so the simulations do not measure real win difficulty.
- The reply bank is retrieved, not generated. Replies react to intent, phase and tags, not to what the player said.
- No retraining, tuning or re-playtest was done after the first playtest. Everything in section 6 describes the shipped configuration.
- Pinned dependencies were tested only on Python 3.14.3.

---

## 9. Reproduction

From the repo root (Windows PowerShell; replace the activate line on macOS or Linux):

```
python setup.py
.venv\Scripts\Activate.ps1
python -m pytest -q
python -m engine.sim
python -m training.eval_regression
python main.py
python main.py --tag fan
python main.py --tag new
```

After playtests:

```
python -m training.analyze_playtest
python -m training.export_playtest
python -m training.eval_playtest
```

- `setup.py` creates `.venv`, installs `requirements.txt` and downloads `en_core_web_sm`. Python 3.14 is required.
- The commands that train the intent, sentiment and entity models are in `training/`: **- Training and evaluation commands, in the intended order (order inferred from the scripts, not re-run for this report):
```
python -m training.clean_data
python -m training.data_report
python -m training.build_test_set
python -m training.train
python -m training.evaluate
python -m training.check_leakage
python -m training.build_sentiment_set
python -m training.train_sentiment
python -m training.evaluate_sentiment
python -m training.evaluate_entities
```
- Media (`assets/media/`), raw playtest logs and the labeled playtest CSV are not committed.
- Seed: 42. Models are committed in `nlp/artifacts/`.
