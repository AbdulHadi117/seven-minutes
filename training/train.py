"""Train the intent models with grouped CV, tune the fallback threshold, save the best (M3a)."""
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from config import settings as cfg
from nlp.models import keyword_intent, make_pipeline, override_intent
from nlp.preprocess import preprocess

GRIDS = {"nb": cfg.NB_ALPHAS, "lr": cfg.LR_CS, "svm": cfg.SVM_CS}


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, labels=cfg.INTENTS, average="macro", zero_division=0))


def load_train():
    if not cfg.TRAIN_FILE.exists():
        sys.exit(f"Missing {cfg.TRAIN_FILE}; run training.clean_data first.")
    df = pd.read_csv(cfg.TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    pres = [preprocess(t) for t in df["text"]]
    keep = [i for i, p in enumerate(pres) if p.model_text]
    skipped = len(df) - len(keep)
    raw = [pres[i].raw for i in keep]
    X = [pres[i].model_text for i in keep]
    y = df["intent"].to_numpy()[keep]
    groups = df["group"].to_numpy()[keep]
    return raw, X, y, groups, skipped


def hybrid_oof(proba, classes, raw, threshold):
    pred = classes[proba.argmax(axis=1)].astype(object)
    pred[proba.max(axis=1) < threshold] = cfg.FALLBACK_INTENT
    for i, r in enumerate(raw):
        hit = override_intent(r)
        if hit:
            pred[i] = hit[1]
    return pred


def main():
    raw, X, y, groups, skipped = load_train()
    classes = np.array(sorted(set(y)))
    if list(classes) != sorted(cfg.INTENTS):
        sys.exit(f"Training data classes {list(classes)} != expected {sorted(cfg.INTENTS)}")
    print(f"train rows used={len(X)} (skipped {skipped} with no word features), groups={len(set(groups))}")

    cv = StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.SEED)
    splits = list(cv.split(X, y, groups))

    rows, best = [], {}
    majority = pd.Series(y).value_counts().idxmax()
    rows.append({"rung": "majority", "params": majority, "cv_macro_f1": macro_f1(y, [majority] * len(y))})
    rows.append({"rung": "keyword_rules", "params": "", "cv_macro_f1": macro_f1(y, [keyword_intent(r) for r in raw])})

    for kind, grid in GRIDS.items():
        for param in grid:
            pipe = make_pipeline(kind, param)
            oof = cross_val_predict(pipe, X, y, groups=groups, cv=splits, method="predict_proba")
            score = macro_f1(y, classes[oof.argmax(axis=1)])
            rows.append({"rung": kind, "params": param, "cv_macro_f1": score})
            if kind not in best or score > best[kind]["score"]:
                best[kind] = {"param": param, "score": score, "oof": oof}
            print(f"  {kind} {param}: cv macro-F1 {score:.4f}")

    final_kind = max(best, key=lambda k: best[k]["score"])
    b = best[final_kind]
    print(f"best ML model: {final_kind} param={b['param']} cv macro-F1={b['score']:.4f}")

    thr_scores = {t: macro_f1(y, hybrid_oof(b["oof"], classes, raw, t)) for t in cfg.THRESHOLD_GRID}
    threshold = max(sorted(thr_scores), key=lambda t: thr_scores[t])
    print("threshold sweep (hybrid OOF macro-F1): " + ", ".join(f"{t}:{s:.4f}" for t, s in thr_scores.items()))
    print(f"chosen threshold={threshold}")

    hyb = hybrid_oof(b["oof"], classes, raw, threshold)
    p, r, f, s = precision_recall_fscore_support(y, hyb, labels=cfg.INTENTS, zero_division=0)

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.CV_RESULTS_FILE, index=False)
    pd.DataFrame({"intent": cfg.INTENTS, "precision": p, "recall": r, "f1": f, "support": s}
                 ).to_csv(cfg.CV_PER_CLASS_FILE, index=False)

    candidates = {k: make_pipeline(k, best[k]["param"]).fit(X, y) for k in GRIDS}
    joblib.dump({
        "model": candidates[final_kind], "model_name": final_kind, "param": b["param"],
        "threshold": threshold, "classes": list(classes), "candidates": candidates,
        "candidate_params": {k: best[k]["param"] for k in GRIDS},
        "cv_macro_f1_ml": b["score"], "cv_macro_f1_hybrid": thr_scores[threshold],
        "sklearn_version": sklearn.__version__, "seed": cfg.SEED,
    }, cfg.INTENT_MODEL_FILE)
    print(f"saved {cfg.INTENT_MODEL_FILE}")
    print(f"hybrid CV macro-F1 (grouped, threshold {threshold}): {thr_scores[threshold]:.4f}")


if __name__ == "__main__":
    main()