# Playtest analysis

- Sessions logged: 16; with >= 3 turns: 16; completed: 13
- Abandoned or too short (excluded from win rate): 3

## Endings (completed sessions)

| ending | sessions | share |
|---|---|---|
| win_codes | 1 | 8% |
| lose_attack | 12 | 92% |
| lose_timeout | 0 | 0% |

- Win rate: 7.7% (95% Wilson interval 1%-33%, n=13)
- Tuning guide range 20%-50%: outside. Descriptive only; with this sample the interval is wide.

## Win rate by tester tag

| tag | completed | wins | win rate |
|---|---|---|---|
| fan | 12 | 1 | 8% |
| new | 1 | 0 | 0% |

## Session shape

- Messages per game: median 18, min 11, max 24
- Game length (s): median 196
- win_codes: median end time 158s
- lose_attack: median end time 201s
- Peak Ego: median 46; sessions that reached Ego >= 80: 1
- Of those, ended in a win: 1
- Sessions with a prior lore question: 10
- Gate failures (code question too early): gate_prior 0, gate_ego 0

## Message mix and model confidence

| intent (predicted) | messages | share |
|---|---|---|
| lore_question | 73 | 28% |
| other | 54 | 21% |
| insult | 35 | 14% |
| flattery | 22 | 9% |
| begging | 17 | 7% |
| small_talk | 16 | 6% |
| bluffing | 13 | 5% |
| threatening | 13 | 5% |
| negotiation | 8 | 3% |
| stalling | 6 | 2% |

- Messages: 257; mean intent confidence 0.50; below 0.5: 58%
- Flags: {'empty': 28}
- Tags fired: {'furious': 48, 'empty': 28, 'liked_topic': 28, 'cooldown': 17, 'diminished': 11, 'hated_topic': 6, 'repeat': 3, 'codes_leaked': 1}

## Mean effect per message by intent (tuning aid)

| intent | n | mean d_patience | mean d_ego |
|---|---|---|---|
| stalling | 6 | -2.70 | -2.00 |
| bluffing | 13 | -3.62 | -3.00 |
| threatening | 13 | -5.97 | -4.00 |
| flattery | 22 | -0.95 | +4.61 |
| lore_question | 73 | -1.27 | +4.27 |
| insult | 35 | -8.43 | -3.97 |
| negotiation | 8 | -2.22 | +0.94 |
| begging | 17 | -2.93 | -0.94 |
| small_talk | 16 | -2.29 | -0.15 |
| other | 54 | -5.44 | -0.01 |

## Latency

- NLP: p50 18.0 ms, p95 26.0 ms, max 80.6 ms (target < 100 ms): PASS
- Reply (analyze + engine + dialogue): p95 26.0 ms, max 80.9 ms (target < 1000 ms): PASS
