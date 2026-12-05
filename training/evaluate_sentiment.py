"""Evaluate sentiment and emotion on the LLM-labelled splits (M3b).

--tune    grid-search the three thresholds on the dev split only
--errors  list dev-split mistakes, to guide lexicon edits without touching the test split
"""
import itertools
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


def vader_only(raw, pos, neg):
    c = _vader.polarity_scores(raw[:cfg.MAX_INPUT_CHARS])["compound"]
    return "positive" if c >= pos else "negative" if c <= neg else "neutral"


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return df, [preprocess(t) for t in df["text"]]


def score(df, pres, **kw):
    res = [analyze_sentiment(p, **kw) for p in pres]
    return ([r.sentiment for r in res], [r.emotion for r in res],
            f1m(df["sentiment"], [r.sentiment for r in res], cfg.SENTIMENT_LABELS),
            f1m(df["emotion"], [r.emotion for r in res], cfg.EMOTION_LABELS))


def tune(df, pres):
    rows = []
    for pos, neg, ms in itertools.product([0.05, 0.1, 0.15, 0.25, 0.35, 0.5],
                                          [-0.05, -0.1, -0.15, -0.25, -0.35, -0.5], [0.5, 1.0]):
        _, _, fs, fe = score(df, pres, pos=pos, neg=neg, min_score=ms)
        rows.append((pos, neg, ms, fs, fe, (fs + fe) / 2))
    rows.sort(key=lambda r: -r[5])
    print("top dev settings (pos, neg, min_score, sentiment F1, emotion F1, mean):")
    for r in rows[:5]:
        print("  " + ", ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r))
    b = rows[0]
    print(f"\nTo apply, set in config/settings.py: VADER_POS = {b[0]}, VADER_NEG = {b[1]}, EMOTION_MIN_SCORE = {b[2]}")


def main():
    for f in (cfg.SENT_DEV_FILE, cfg.SENT_TEST_FILE):
        if not f.exists():
            sys.exit(f"Missing {f}; run python -m training.build_sentiment_set first.")
    dev, dev_pres = load(cfg.SENT_DEV_FILE)
    if "--tune" in sys.argv:
        tune(dev, dev_pres)
        return
    if "--errors" in sys.argv:
        for p, row in zip(dev_pres, dev.itertuples(index=False)):
            r = analyze_sentiment(p)
            if r.sentiment != row.sentiment or r.emotion != row.emotion:
                print(f"{row.text!r}\n    true {row.sentiment}/{row.emotion}  pred {r.sentiment}/{r.emotion}  c={r.compound}")
        return
    test, pres = load(cfg.SENT_TEST_FILE)
    ps, pe, fs, fe = score(test, pres)
    _, _, dfs, dfe = score(dev, dev_pres)
    vo = [vader_only(p.raw, cfg.VADER_POS, cfg.VADER_NEG) if not (p.is_empty or p.is_symbol_only) else "neutral"
          for p in pres]
    ys, ye = test["sentiment"].tolist(), test["emotion"].tolist()
    maj_s, maj_e = pd.Series(ys).value_counts().idxmax(), pd.Series(ye).value_counts().idxmax()

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_cm(ys, ps, cfg.SENTIMENT_LABELS, "Sentiment (test split)", cfg.SENT_CONFUSION_FILE)
    plot_cm(ye, pe, cfg.EMOTION_LABELS, "Emotion (test split)", cfg.EMOTION_CONFUSION_FILE)

    s_ok, e_ok = fs >= cfg.SENTIMENT_TARGET_F1, fe >= cfg.EMOTION_TARGET_F1
    lines = ["# Sentiment and emotion evaluation (M3b)", "",
             f"- Test split: {len(test)} rows (writers other than {cfg.SENT_DEV_WRITER}); dev split: {len(dev)} rows ({cfg.SENT_DEV_WRITER}), used only for tuning",
             "- Labels are LLM-generated, not human-typed", "",
             "## Sentiment (test)", "",
             _table(["system", "macro-F1", "accuracy"], [
                 ("majority", f"{f1m(ys, [maj_s] * len(ys), cfg.SENTIMENT_LABELS):.4f}", f"{accuracy_score(ys, [maj_s] * len(ys)):.4f}"),
                 ("VADER only", f"{f1m(ys, vo, cfg.SENTIMENT_LABELS):.4f}", f"{accuracy_score(ys, vo):.4f}"),
                 ("VADER + emotion lexicon (final)", f"{fs:.4f}", f"{accuracy_score(ys, ps):.4f}")]), "",
             _table(["class", "precision", "recall", "F1", "support"], per_class(ys, ps, cfg.SENTIMENT_LABELS)), "",
             "## Emotion (test)", "",
             _table(["system", "macro-F1", "accuracy"], [
                 ("majority", f"{f1m(ye, [maj_e] * len(ye), cfg.EMOTION_LABELS):.4f}", f"{accuracy_score(ye, [maj_e] * len(ye)):.4f}"),
                 ("lexicon + phrases + sarcasm (final)", f"{fe:.4f}", f"{accuracy_score(ye, pe):.4f}")]), "",
             _table(["class", "precision", "recall", "F1", "support"], per_class(ye, pe, cfg.EMOTION_LABELS)), "",
             f"## Dev vs test (overfitting check)", "",
             _table(["split", "sentiment F1", "emotion F1"], [("dev", f"{dfs:.4f}", f"{dfe:.4f}"), ("test", f"{fs:.4f}", f"{fe:.4f}")]), "",
             "## Done-check status", "",
             _table(["check", "status"], [
                 (f"sentiment macro-F1 >= {cfg.SENTIMENT_TARGET_F1}", f"{'PASS' if s_ok else 'FAIL'} ({fs:.4f})"),
                 (f"emotion macro-F1 >= {cfg.EMOTION_TARGET_F1}", f"{'PASS' if e_ok else 'FAIL'} ({fe:.4f})"),
                 ("confusion matrices", "PASS")]), ""]
    cfg.SENT_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"sentiment: VADER-only F1 {f1m(ys, vo, cfg.SENTIMENT_LABELS):.4f} -> final {fs:.4f} (dev {dfs:.4f})")
    print(f"emotion:   final F1 {fe:.4f} (dev {dfe:.4f})")
    print(f"{'PASS' if s_ok else 'FAIL'} sentiment gate {cfg.SENTIMENT_TARGET_F1}; {'PASS' if e_ok else 'FAIL'} emotion gate {cfg.EMOTION_TARGET_F1}")
    print(f"Wrote {cfg.SENT_REPORT_FILE}")


if __name__ == "__main__":
    main()