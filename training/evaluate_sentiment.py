"""Evaluate sentiment and emotion (M3b).

Needs: python -m training.train_sentiment (writes the leave-one-writer-out predictions).
--errors     list mistakes of the final system on the dev writer's rows
--agreement  print how often different LLM writers labelled the same text the same way
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import settings as cfg
from nlp.preprocess import preprocess
from nlp.sentiment import analyze_sentiment
from training.build_test_set import _load
from training.clean_data import dedupe_key, normalise
from training.data_report import _table

_vader = SentimentIntensityAnalyzer()


def f1m(y, p, labels):
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def per_class(y, p, labels):
    pr, rc, f, s = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    return [(l, f"{a:.3f}", f"{b:.3f}", f"{c:.3f}", int(d)) for l, a, b, c, d in zip(labels, pr, rc, f, s)]


def plot_cm(y, p, labels, title, path):
    cm = confusion_matrix(y, p, labels=labels)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, ax=ax, cbar_kws={"label": "row share"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mean_by_writer(df, col, truth, labels):
    return float(np.mean([f1m(g[truth], g[col], labels) for _, g in df.groupby("writer")]))


def agreement():
    seen = {}
    for writer, name in cfg.SENT_RAW_FILES.items():
        path = cfg.RAW_DIR / name
        if not path.exists():
            continue
        for r in _load(path).itertuples(index=False):
            s = {"pos": "positive", "neg": "negative", "neu": "neutral"}.get(r.sentiment.strip().lower(), r.sentiment.strip().lower())
            seen.setdefault(dedupe_key(normalise(r.text)), {}).setdefault(writer, (s, r.emotion.strip().lower()))
    shared = {k: v for k, v in seen.items() if len(v) >= 2}
    print(f"unique texts across writers: {len(seen)}; labelled by 2+ writers: {len(shared)}")
    if not shared:
        return
    ps = pe = n = 0
    for v in shared.values():
        items = list(v.values())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                n += 1
                ps += items[i][0] == items[j][0]
                pe += items[i][1] == items[j][1]
    print(f"writer-pair agreement on shared texts: sentiment {ps / n:.3f}, emotion {pe / n:.3f} ({n} pairs)")


def main():
    if "--agreement" in sys.argv:
        agreement()
        return
    if not cfg.SENT_CV_PRED_FILE.exists():
        sys.exit(f"Missing {cfg.SENT_CV_PRED_FILE}; run python -m training.train_sentiment first.")
    df = pd.read_csv(cfg.SENT_CV_PRED_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if "--errors" in sys.argv:
        d = df[df["writer"] == cfg.SENT_DEV_WRITER]
        for r in d.itertuples(index=False):
            if r.pred_sent_int != r.sentiment or r.pred_emo_int != r.emotion:
                print(f"{r.text!r}\n    true {r.sentiment}/{r.emotion}  pred {r.pred_sent_int}/{r.pred_emo_int}")
        return

    pres = [preprocess(t) for t in df["text"]]
    rules = [analyze_sentiment(p) for p in pres]
    df["rule_sent"] = [r.sentiment for r in rules]
    df["rule_emo"] = [r.emotion for r in rules]
    df["vader_sent"] = ["neutral" if (p.is_empty or p.is_symbol_only) else
                        ("positive" if (c := _vader.polarity_scores(p.raw[:cfg.MAX_INPUT_CHARS])["compound"]) >= cfg.VADER_POS
                         else "negative" if c <= cfg.VADER_NEG else "neutral") for p in pres]
    maj_s, maj_e = df["sentiment"].value_counts().idxmax(), df["emotion"].value_counts().idxmax()
    df["maj_sent"], df["maj_emo"] = maj_s, maj_e

    sent_sys = [("majority", "maj_sent"), ("VADER only", "vader_sent"), ("VADER + lexicon rules (3b baseline)", "rule_sent"),
                ("learned, no intent features", "pred_sent_noi"), ("learned + intent features (final)", "pred_sent_int")]
    emo_sys = [("majority", "maj_emo"), ("lexicon + phrases + sarcasm rules (3b baseline)", "rule_emo"),
               ("learned, no intent features", "pred_emo_noi"), ("learned + intent features (final)", "pred_emo_int")]
    s_rows = [(n, f"{mean_by_writer(df, c, 'sentiment', cfg.SENTIMENT_LABELS):.4f}",
               f"{accuracy_score(df['sentiment'], df[c]):.4f}") for n, c in sent_sys]
    e_rows = [(n, f"{mean_by_writer(df, c, 'emotion', cfg.EMOTION_LABELS):.4f}",
               f"{accuracy_score(df['emotion'], df[c]):.4f}") for n, c in emo_sys]
    fs = mean_by_writer(df, "pred_sent_int", "sentiment", cfg.SENTIMENT_LABELS)
    fe = mean_by_writer(df, "pred_emo_int", "emotion", cfg.EMOTION_LABELS)
    by_writer = [(w, f"{f1m(g['sentiment'], g['pred_sent_int'], cfg.SENTIMENT_LABELS):.4f}",
                  f"{f1m(g['emotion'], g['pred_emo_int'], cfg.EMOTION_LABELS):.4f}", len(g))
                 for w, g in df.groupby("writer")]

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_cm(df["sentiment"], df["pred_sent_int"], cfg.SENTIMENT_LABELS, "Sentiment (leave-one-writer-out)", cfg.SENT_CONFUSION_FILE)
    plot_cm(df["emotion"], df["pred_emo_int"], cfg.EMOTION_LABELS, "Emotion (leave-one-writer-out)", cfg.EMOTION_CONFUSION_FILE)

    s_ok, e_ok = fs >= cfg.SENTIMENT_TARGET_F1, fe >= cfg.EMOTION_TARGET_F1
    lines = ["# Sentiment and emotion evaluation (M3b)", "",
             f"- Data: {len(df)} LLM-labelled rows from {df['writer'].nunique()} writers (not human-typed)",
             "- Protocol: nested leave-one-writer-out. Each row is predicted by a model that never saw its writer; hyperparameters are chosen inside the training writers only.",
             f"- Caveat: the 3b rule thresholds were tuned on the {cfg.SENT_DEV_WRITER} writer, so the rule baseline is slightly optimistic on that fold.",
             "- Scores below are the mean of per-writer macro-F1.", "",
             "## Sentiment", "", _table(["system", "mean macro-F1", "accuracy (pooled)"], s_rows), "",
             _table(["class", "precision", "recall", "F1", "support"], per_class(df["sentiment"], df["pred_sent_int"], cfg.SENTIMENT_LABELS)), "",
             "## Emotion", "", _table(["system", "mean macro-F1", "accuracy (pooled)"], e_rows), "",
             _table(["class", "precision", "recall", "F1", "support"], per_class(df["emotion"], df["pred_emo_int"], cfg.EMOTION_LABELS)), "",
             "## Final system by held-out writer", "", _table(["writer", "sentiment F1", "emotion F1", "rows"], by_writer), "",
             "## Done-check status", "",
             _table(["check", "status"], [
                 (f"sentiment mean macro-F1 >= {cfg.SENTIMENT_TARGET_F1}", f"{'PASS' if s_ok else 'FAIL'} ({fs:.4f})"),
                 (f"emotion mean macro-F1 >= {cfg.EMOTION_TARGET_F1}", f"{'PASS' if e_ok else 'FAIL'} ({fe:.4f})"),
                 ("confusion matrices", "PASS"), ("model saved", "PASS" if cfg.SENT_MODEL_FILE.exists() else "MISSING")]), ""]
    cfg.SENT_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print("sentiment:", " | ".join(f"{n.split(' (')[0]} {m}" for n, m, _ in s_rows))
    print("emotion:  ", " | ".join(f"{n.split(' (')[0]} {m}" for n, m, _ in e_rows))
    print(f"{'PASS' if s_ok else 'FAIL'} sentiment gate {cfg.SENTIMENT_TARGET_F1} ({fs:.4f}); "
          f"{'PASS' if e_ok else 'FAIL'} emotion gate {cfg.EMOTION_TARGET_F1} ({fe:.4f})")
    print(f"Wrote {cfg.SENT_REPORT_FILE}")


if __name__ == "__main__":
    main()