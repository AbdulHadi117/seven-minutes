# NLP regression set (50 tricky sentences)

## Intent accuracy by category

| category | correct | total |
|---|---|---|
| negation | 5 | 10 |
| sarcasm | 6 | 8 |
| sarcasm_control | 2 | 2 |
| mixed | 5 | 6 |
| control | 11 | 13 |

- Overall intent: 29/39
- Expected labels are drafts written by the assistant; review them before trusting a number.

## Intent misses

| text | category | expected | got | conf | source |
|---|---|---|---|---|---|
| I don't admire you one bit | negation | insult | threatening | 0.18 | model |
| I never said you were great | negation | insult | flattery | 0.34 | model |
| you're not a bad man, I can tell | negation | flattery | insult | 0.81 | model |
| I don't know what Uroboros is, tell me about it | negation | lore_question | other | 0.53 | model |
| I'm not begging, I'm offering a trade | negation | negotiation | begging | 0.80 | model |
| what a charming host you are | sarcasm | insult | flattery | 0.49 | model |
| thanks for the lovely hospitality | sarcasm | insult | small_talk | 0.36 | model |
| my backup is outside, so you better let me go | mixed | bluffing | stalling | 0.29 | model |
| you are a pathetic coward | control | insult | other | 0.57 | model |
| nice weather today huh | control | small_talk | other | 0.82 | model |

## Flag checks

| text | expected | got |
|---|---|---|

## Negation tagging (informational)

- 'you are not as clever as you think': not_ token present
- "I don't admire you one bit": not_ token present
- 'I never said you were great': not_ token present
- "I can't stop thinking how brilliant you are": not_ token present
- "you're not a bad man, I can tell": not_ token present
- "don't you dare touch me or you will regret it": not_ token present
- "I don't know what Uroboros is, tell me about it": not_ token present
- 'I am not lying, my team is on the way': not_ token present
- "I'm not begging, I'm offering a trade": not_ token present
- 'not now, give me a minute to think': not_ token present

## Overrides that fired on this set: 1

- 'what do you want from me' -> negotiation via override:what_do_you_want (expected negotiation)
