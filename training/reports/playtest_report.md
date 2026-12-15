# Playtest evaluation (human-typed, LLM-labeled)

- Messages labeled: 216 (not used for training or tuning of the models)
- Intent macro-F1: **0.283**  (plan target 0.80; LLM test set 0.842) -> below target
- Intent accuracy: 0.426
- Macro average is over the classes present in the labels. Reported, not a gate.

## Intent per class

```
               precision    recall  f1-score   support

     stalling      0.000     0.000     0.000         2
     bluffing      0.077     0.250     0.118         4
  threatening      0.385     0.312     0.345        16
     flattery      0.364     0.242     0.291        33
lore_question      0.868     0.596     0.707        99
       insult      0.250     0.320     0.281        25
  negotiation      0.250     0.500     0.333         4
   small_talk      0.133     0.286     0.182         7
        other      0.318     0.269     0.292        26

    micro avg      0.462     0.426     0.443       216
    macro avg      0.294     0.308     0.283       216
 weighted avg      0.559     0.426     0.476       216

```

## Most common confusions (true -> predicted)

| true | predicted | count |
|---|---|---|
| flattery | insult | 11 |
| lore_question | small_talk | 9 |
| lore_question | flattery | 7 |
| lore_question | insult | 7 |
| other | begging | 7 |
| lore_question | bluffing | 6 |
| insult | flattery | 5 |
| lore_question | other | 5 |
| lore_question | threatening | 5 |
| other | insult | 4 |

## Sentiment

- No labels provided.

## Emotion

- No labels provided.

## Entities (blank label = no entity)

- Micro precision 1.000, recall 0.903, F1 0.949 (true entity mentions: 145)
- False-positive rate on rows with no entity: 0.000

## Failure analysis: intent errors, most confident first (top 40)

| id | text | true | predicted | conf |
|---|---|---|---|---|
| 71 | spencer was selfish you arent | flattery | insult | 0.92 |
| 115 | humantiy will be dead? | lore_question | threatening | 0.92 |
| 200 | what are you ven doing | small_talk | lore_question | 0.90 |
| 10 | i know spencer | lore_question | bluffing | 0.84 |
| 11 | human race? arent you a human aswell? | lore_question | insult | 0.78 |
| 139 | urobors will kill many | lore_question | threatening | 0.76 |
| 164 | how do you know i am buying time | stalling | other | 0.75 |
| 43 | i am not begging you dog i want to be atleast useful | negotiation | begging | 0.70 |
| 77 | you like urboros | lore_question | small_talk | 0.70 |
| 213 | Did it begin with Alex or with you, Albert? | lore_question | small_talk | 0.69 |
| 32 | i am not delayin anything | other | begging | 0.69 |
| 214 | tell me about yourself wesker | small_talk | lore_question | 0.65 |
| 193 | no shit, mr egomaniac | insult | other | 0.65 |
| 51 | you are too precious | flattery | insult | 0.65 |
| 6 | you beated chris | lore_question | insult | 0.64 |
| 96 | i have better reputaiton | insult | bluffing | 0.62 |
| 97 | it will kill almost everyone | lore_question | threatening | 0.60 |
| 58 | what do you like about humanity | lore_question | small_talk | 0.60 |
| 74 | as if i would do anything | other | negotiation | 0.59 |
| 35 | you look powerful | flattery | insult | 0.57 |
| 119 | hey wesker what do you know about urobors | lore_question | small_talk | 0.56 |
| 159 | oh please, i know your tricks | other | begging | 0.55 |
| 30 | you scared of chris? | lore_question | insult | 0.55 |
| 83 | you are a puppet for umbrella | insult | flattery | 0.55 |
| 184 | is evolution necessary | lore_question | flattery | 0.55 |
| 20 | you consider yourself? a god? | lore_question | insult | 0.54 |
| 26 | will people finally acheive imortality | lore_question | threatening | 0.54 |
| 33 | tell me about it | other | lore_question | 0.54 |
| 199 | i love how powerful you are | flattery | insult | 0.53 |
| 149 | umbrella pawn | insult | lore_question | 0.53 |
| 111 | i like the idea about your urobors | flattery | other | 0.51 |
| 41 | small talk? u just a spencer puppet | insult | stalling | 0.50 |
| 157 | i mean i am chris son? | bluffing | begging | 0.49 |
| 55 | I would offer you nothing | other | negotiation | 0.49 |
| 72 | i wonder whats your weak spot | threatening | other | 0.47 |
| 59 | yeah i know about spencer | lore_question | bluffing | 0.47 |
| 8 | speak now | other | bluffing | 0.46 |
| 100 | wait did you killed spencer? | lore_question | small_talk | 0.46 |
| 19 | I want you to know we are coming for you | threatening | negotiation | 0.46 |
| 161 | spencer was proud of you | flattery | insult | 0.45 |
