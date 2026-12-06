"""Evaluate the intent ladder on the LLM-generated test set (M3a)."""
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from config import settings as cfg
from nlp.models import IntentClassifier, keyword_intent
from nlp.preprocess import preprocess
from training.data_report import _table


def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=cfg.INTENTS, average="macro", zero_division=0))


def per_class(y, pred):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=cfg.INTENTS, zero_division=0)
    return pd.DataFrame({"intent": cfg.INTENTS, "precision": p, "recall": r, "f1": f, "support": s})


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=cfg.INTENTS)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", vmin=0, vmax=1,
                xticklabels=cfg.INTENTS, yticklabels=cfg.INTENTS, ax=ax, cbar_kws={"label": "row share"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    for f in (cfg.INTENT_MODEL_FILE, cfg.LLM_TEST_FILE, cfg.TRAIN_FILE):
        if not f.exists():
            sys.exit(f"Missing {f}")
    bundle = joblib.load(cfg.INTENT_MODEL_FILE)
    train = pd.read_csv(cfg.TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    test = pd.read_csv(cfg.LLM_TEST_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    y = test["intent"].tolist()
    pres = [preprocess(t) for t in test["text"]]

    preds = {}
    majority = train["intent"].value_counts().idxmax()
    preds["majority"] = [majority] * len(y)
    preds["keyword_rules"] = [cfg.FALLBACK_INTENT if (p.is_empty or p.is_symbol_only) else keyword_intent(p.raw)
                              for p in pres]
    for kind, model in bundle["candidates"].items():
        clf = IntentClassifier(bundle={"model": model}, use_overrides=False, use_fallback=False)
        preds[f"{kind}_ml_only"] = [clf.predict(p).intent for p in pres]
    best = bundle["model_name"]
    preds[f"{best}_overrides"] = [
        IntentClassifier(bundle={"model": bundle["model"]}, use_fallback=False).predict(p).intent for p in pres]
    hybrid = IntentClassifier(bundle=bundle)
    results = [hybrid.predict(p) for p in pres]
    preds[f"{best}_hybrid_full"] = [r.intent for r in results]

    lat = []
    for t in test["text"]:
        t0 = time.perf_counter()
        hybrid.predict_text(t)
        lat.append((time.perf_counter() - t0) * 1000)
    p50, p95, pmax = np.percentile(lat, 50), np.percentile(lat, 95), max(lat)

    ladder = [(name, macro_f1(y, p), accuracy_score(y, p)) for name, p in preds.items()]
    final_name = f"{best}_hybrid_full"
    final_pred = preds[final_name]
    pc = per_class(y, final_pred)
    final_f1 = macro_f1(y, final_pred)
    sources = pd.Series([r.source.split(":")[0] if r.source.startswith("flag") else r.source for r in results]
                        ).value_counts()

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(y, preds[f"{best}_ml_only"], f"{best} ML only (LLM test set)", cfg.CONFUSION_ML_FILE)
    plot_confusion(y, final_pred, f"{final_name} (LLM test set)", cfg.CONFUSION_HYBRID_FILE)

    lines = ["# Intent evaluation (M3a)", "",
             f"- Test set: {cfg.LLM_TEST_FILE.name}, {len(y)} rows (LLM-generated, not human-typed; never used for tuning)",
             f"- Best ML model (grouped CV): {best}, param {bundle['param']}, threshold {bundle['threshold']}", "",
             "## Baseline ladder (test set)", "",
             _table(["rung", "macro-F1", "accuracy"], [(n, f"{f:.4f}", f"{a:.4f}") for n, f, a in ladder]), "",
             "## Per-class, final hybrid (test set)", "",
             _table(["intent", "precision", "recall", "F1", "support"],
                    [(r.intent, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", int(r.support))
                     for r in pc.itertuples()]), ""]
    if cfg.CV_PER_CLASS_FILE.exists():
        cv = pd.read_csv(cfg.CV_PER_CLASS_FILE)
        lines += ["## Per-class, grouped CV on train (hybrid, out-of-fold)", "",
                  _table(["intent", "precision", "recall", "F1", "support"],
                         [(r.intent, f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", int(r.support))
                          for r in cv.itertuples()]), ""]
    if cfg.CV_RESULTS_FILE.exists():
        cvr = pd.read_csv(cfg.CV_RESULTS_FILE)
        lines += ["## Grouped CV macro-F1 (train)", "",
                  _table(["rung", "params", "cv macro-F1"],
                         [(r.rung, r.params if pd.notna(r.params) else "", f"{r.cv_macro_f1:.4f}")
                          for r in cvr.itertuples()]), ""]
    lines += ["## Prediction sources (test, final hybrid)", "",
              _table(["source", "rows"], list(sources.items())), "",
              f"## Latency (preprocess + predict, per message)", "",
              f"- p50 {p50:.1f} ms, p95 {p95:.1f} ms, max {pmax:.1f} ms", "",
              "## Done-check status", "",
              _table(["check", "status"], [
                  (f"macro-F1 >= {cfg.TARGET_MACRO_F1}", f"{'PASS' if final_f1 >= cfg.TARGET_MACRO_F1 else 'FAIL'} ({final_f1:.4f})"),
                  (f"p95 latency < {cfg.MAX_INFERENCE_MS} ms", "PASS" if p95 < cfg.MAX_INFERENCE_MS else f"FAIL ({p95:.1f})"),
                  ("per-class F1, grouped split", "PASS" if cfg.CV_PER_CLASS_FILE.exists() else "MISSING"),
                  ("confusion matrices", "PASS"), ("best model saved", "PASS"),
                  ("sentiment metrics", "PENDING (3b)"), ("entity metrics", "PENDING (3c)")]), ""]
    cfg.INTENT_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    for n, f, a in ladder:
        print(f"{n:28s} macro-F1 {f:.4f}  acc {a:.4f}")
    print(pc[["intent", "f1", "support"]].to_string(index=False))
    print(f"latency p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    print(f"{'PASS' if final_f1 >= cfg.TARGET_MACRO_F1 else 'FAIL'}: final macro-F1 {final_f1:.4f} (target {cfg.TARGET_MACRO_F1})")
    print(f"Wrote {cfg.INTENT_REPORT_FILE}")


if __name__ == "__main__":
    main()