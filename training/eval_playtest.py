"""Score the NLP pipeline on the human-typed, LLM-labeled playtest set (never used for training).
Reported with a failure analysis, not a pass/fail gate. Run: python -m training.eval_playtest"""
from collections import Counter

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from config import settings as cfg

LLM_TEST_MACRO_F1 = 0.842


def load_labeled(path=cfg.PLAYTEST_LABELED_FILE):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in ("intent", "sentiment", "emotion", "entities"):
        df[c] = df[c].str.strip().str.lower()
    df = df[df["intent"] != ""].copy()
    bad = []
    for i, r in df.iterrows():
        if r["intent"] not in cfg.INTENTS:
            bad.append((r["id"], "intent", r["intent"]))
        if r["sentiment"] and r["sentiment"] not in cfg.SENTIMENT_LABELS:
            bad.append((r["id"], "sentiment", r["sentiment"]))
        if r["emotion"] and r["emotion"] not in cfg.EMOTION_LABELS:
            bad.append((r["id"], "emotion", r["emotion"]))
        for e in filter(None, (x.strip() for x in r["entities"].split(";"))):
            if e not in cfg.ENTITY_KEYS:
                bad.append((r["id"], "entity", e))
    if bad:
        raise ValueError("invalid labels (id, column, value): " + str(bad[:20]))
    return df.reset_index(drop=True)


def evaluate(df, analyze):
    rows = []
    for _, r in df.iterrows():
        a = analyze(r["text"])
        rows.append({"id": r["id"], "text": r["text"], "t_int": r["intent"], "p_int": a.intent.intent,
                     "conf": a.intent.confidence, "t_sen": r["sentiment"], "p_sen": a.sentiment.sentiment,
                     "t_emo": r["emotion"], "p_emo": a.sentiment.emotion,
                     "t_ent": {e.strip() for e in r["entities"].split(";") if e.strip()},
                     "p_ent": set(a.entities.keys)})
    return pd.DataFrame(rows)


def _entity_metrics(res):
    tp = sum(len(t & p) for t, p in zip(res.t_ent, res.p_ent))
    fp = sum(len(p - t) for t, p in zip(res.t_ent, res.p_ent))
    fn = sum(len(t - p) for t, p in zip(res.t_ent, res.p_ent))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    empty = [p for t, p in zip(res.t_ent, res.p_ent) if not t]
    return prec, rec, f1, (sum(bool(p) for p in empty) / len(empty) if empty else float("nan")), tp + fn


def render(res):
    labels = [i for i in cfg.INTENTS if i in set(res.t_int)]
    f1 = f1_score(res.t_int, res.p_int, labels=labels, average="macro", zero_division=0)
    L = ["# Playtest evaluation (human-typed, LLM-labeled)", "",
         f"- Messages labeled: {len(res)} (not used for training or tuning of the models)",
         f"- Intent macro-F1: **{f1:.3f}**  (plan target 0.80; LLM test set {LLM_TEST_MACRO_F1}) -> "
         + ("at or above target" if f1 >= cfg.TARGET_MACRO_F1 else "below target"),
         f"- Intent accuracy: {(res.t_int == res.p_int).mean():.3f}",
         "- Macro average is over the classes present in the labels. Reported, not a gate.", "",
         "## Intent per class", "", "```",
         classification_report(res.t_int, res.p_int, labels=labels, zero_division=0, digits=3), "```", ""]
    pairs = Counter((t, p) for t, p in zip(res.t_int, res.p_int) if t != p)
    L += ["## Most common confusions (true -> predicted)", "", "| true | predicted | count |", "|---|---|---|"]
    L += [f"| {t} | {p} | {c} |" for (t, p), c in pairs.most_common(10)]
    for name, tc, pc, labs in (("Sentiment", "t_sen", "p_sen", cfg.SENTIMENT_LABELS),
                               ("Emotion", "t_emo", "p_emo", cfg.EMOTION_LABELS)):
        sub = res[res[tc] != ""]
        L += ["", f"## {name}", ""]
        if len(sub):
            L.append(f"- Labeled rows: {len(sub)}; macro-F1 "
                     f"{f1_score(sub[tc], sub[pc], labels=[x for x in labs if x in set(sub[tc])], average='macro', zero_division=0):.3f}; "
                     f"accuracy {(sub[tc] == sub[pc]).mean():.3f}")
        else:
            L.append("- No labels provided.")
    p, r, e, fpr, sup = _entity_metrics(res)
    L += ["", "## Entities (blank label = no entity)", "",
          f"- Micro precision {p:.3f}, recall {r:.3f}, F1 {e:.3f} (true entity mentions: {sup})",
          f"- False-positive rate on rows with no entity: {fpr:.3f}", "",
          f"## Failure analysis: intent errors, most confident first (top {cfg.PLAYTEST_TOP_FAILURES})", "",
          "| id | text | true | predicted | conf |", "|---|---|---|---|---|"]
    err = res[res.t_int != res.p_int].sort_values("conf", ascending=False).head(cfg.PLAYTEST_TOP_FAILURES)
    L += [f"| {r.id} | {r.text.replace('|', '/')} | {r.t_int} | {r.p_int} | {r.conf:.2f} |" for r in err.itertuples()]
    return "\n".join(L) + "\n"


def main():
    from nlp.pipeline import NlpPipeline
    pipe = NlpPipeline()
    pipe.warmup()
    res = evaluate(load_labeled(), pipe.analyze)
    text = render(res)
    cfg.PLAYTEST_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg.PLAYTEST_REPORT_FILE.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {cfg.PLAYTEST_REPORT_FILE}")


if __name__ == "__main__":
    main()