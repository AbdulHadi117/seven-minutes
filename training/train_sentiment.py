"""Train the learned sentiment/emotion layer with nested leave-one-writer-out CV (M3b-2).

Outer fold: hold out one writer. Inner: pick (C, dense weight) by leave-one-writer-out over the
remaining writers. Ablation: with and without the intent-probability features.
"""
import itertools
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score

from config import settings as cfg
from nlp.models import IntentClassifier
from nlp.preprocess import preprocess
from nlp.sentiment_model import INTENT_COLS, feature_row, make_model

GRID = list(itertools.product(cfg.SENT_C_GRID, cfg.SENT_DENSE_WEIGHT_GRID))


def load_all():
    parts = []
    for f in (cfg.SENT_DEV_FILE, cfg.SENT_TEST_FILE):
        if not f.exists():
            sys.exit(f"Missing {f}; run python -m training.build_sentiment_set first.")
        parts.append(pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False))
    df = pd.concat(parts, ignore_index=True)
    if df["writer"].nunique() < cfg.SENT_MIN_WRITERS:
        sys.exit(f"Need at least {cfg.SENT_MIN_WRITERS} writers, found {df['writer'].nunique()}.")
    return df


def build_features(df):
    clf = IntentClassifier()
    rows = []
    for t in df["text"]:
        pre = preprocess(t)
        rows.append(feature_row(pre, clf.intent_proba(pre))[0])
    return pd.DataFrame(rows)


def f1m(y, p, labels):
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def pick_params(X, y, writers, labels):
    best, best_score = None, -1.0
    for C, w in GRID:
        scores = []
        for v in np.unique(writers):
            tr, te = writers != v, writers == v
            m = make_model(C, w).fit(X[tr], y[tr])
            scores.append(f1m(y[te], m.predict(X[te]), labels))
        s = float(np.mean(scores))
        if s > best_score:
            best, best_score = (C, w), s
    return best


def lowo(X, y, writers, labels):
    preds = np.empty(len(y), dtype=object)
    chosen = {}
    for w in np.unique(writers):
        tr, te = writers != w, writers == w
        params = pick_params(X[tr], y[tr], writers[tr], labels)
        chosen[w] = params
        preds[te] = make_model(*params).fit(X[tr], y[tr]).predict(X[te])
    return preds, chosen


def main():
    df = load_all()
    writers = df["writer"].to_numpy()
    X = build_features(df)
    X_noi = X.copy()
    X_noi[INTENT_COLS] = 0.0
    ys, ye = df["sentiment"].to_numpy(), df["emotion"].to_numpy()
    print(f"rows={len(df)}, writers={sorted(set(writers))}")

    out = df[["text", "writer", "sentiment", "emotion"]].copy()
    for tag, Xv in (("noi", X_noi), ("int", X)):
        for target, y, labels in (("sent", ys, cfg.SENTIMENT_LABELS), ("emo", ye, cfg.EMOTION_LABELS)):
            preds, chosen = lowo(Xv, y, writers, labels)
            out[f"pred_{target}_{tag}"] = preds
            scores = [f1m(y[writers == w], preds[writers == w], labels) for w in np.unique(writers)]
            print(f"{target} {tag}: mean macro-F1 {np.mean(scores):.4f}  per writer "
                  + ", ".join(f"{w}={s:.3f}" for w, s in zip(np.unique(writers), scores))
                  + f"  chosen={chosen}")

    final = {}
    for target, y, labels in (("sentiment", ys, cfg.SENTIMENT_LABELS), ("emotion", ye, cfg.EMOTION_LABELS)):
        params = pick_params(X, y, writers, labels)
        final[target] = make_model(*params).fit(X, y)
        final[f"{target}_params"] = params
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.SENT_CV_PRED_FILE, index=False, encoding="utf-8")
    final.update({"uses_intent": True, "sklearn_version": sklearn.__version__, "seed": cfg.SEED,
                  "writers": sorted(set(writers))})
    joblib.dump(final, cfg.SENT_MODEL_FILE)
    print(f"saved {cfg.SENT_MODEL_FILE} and {cfg.SENT_CV_PRED_FILE}")


if __name__ == "__main__":
    main()