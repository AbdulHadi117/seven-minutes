"""Evaluate the entity matcher on the LLM-labelled splits (M3c).

Dev writer rows are for tuning aliases/cues only; the other writers are the test split.
--errors   list dev-split mistakes (text, gold, predicted)
"""
import sys

import pandas as pd

from config import settings as cfg
from nlp.entities import EntityMatcher, naive_table
from nlp.entity_aliases import ALIASES
from training.data_report import _table


def load():
    parts = []
    for f in (cfg.SENT_DEV_FILE, cfg.SENT_TEST_FILE):
        if not f.exists():
            sys.exit(f"Missing {f}; run python -m training.build_sentiment_set first.")
        parts.append(pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False))
    df = pd.concat(parts, ignore_index=True)
    df["gold"] = df["entities"].map(lambda s: frozenset(x for x in s.split(";") if x))
    return df


def predict(matcher, texts):
    return [frozenset(matcher.extract(t).keys) for t in texts]


def metrics(gold, pred):
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    fp = sum(len(p - g) for g, p in zip(gold, pred))
    fn = sum(len(g - p) for g, p in zip(gold, pred))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    exact = sum(g == p for g, p in zip(gold, pred)) / max(len(gold), 1)
    empty = [(g, p) for g, p in zip(gold, pred) if not g]
    fp_rate = sum(bool(p) for _, p in empty) / len(empty) if empty else 0.0
    return {"precision": pr, "recall": rc, "f1": f1, "exact": exact, "fp_rate": fp_rate,
            "n": len(gold), "n_empty": len(empty)}


def per_key(gold, pred):
    rows = []
    for k in cfg.ENTITY_KEYS:
        tp = sum(k in g and k in p for g, p in zip(gold, pred))
        fp = sum(k not in g and k in p for g, p in zip(gold, pred))
        fn = sum(k in g and k not in p for g, p in zip(gold, pred))
        sup = tp + fn
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / sup if sup else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows.append((k, f"{pr:.3f}", f"{rc:.3f}", f"{f1:.3f}", sup, fp))
    return rows


def main():
    df = load()
    final, no_fuzzy, naive = EntityMatcher(), EntityMatcher(fuzzy=False), EntityMatcher(naive_table(ALIASES), fuzzy=False)
    dev = df[df["writer"] == cfg.SENT_DEV_WRITER]
    test = df[df["writer"] != cfg.SENT_DEV_WRITER]
    if "--errors" in sys.argv:
        for t, g, p in zip(dev["text"], dev["gold"], predict(final, dev["text"])):
            if g != p:
                print(f"{t!r}\n    gold {sorted(g)}  pred {sorted(p)}")
        return

    systems = [("naive aliases (no cues, no fuzzy)", naive), ("aliases + cues", no_fuzzy), ("aliases + cues + fuzzy (final)", final)]
    cache = {n: (predict(m, dev["text"]), predict(m, test["text"])) for n, m in systems}
    rows = []
    for n, _ in systems:
        d, t = metrics(list(dev["gold"]), cache[n][0]), metrics(list(test["gold"]), cache[n][1])
        rows.append((n, f"{d['f1']:.4f}", f"{t['f1']:.4f}", f"{t['precision']:.4f}", f"{t['recall']:.4f}",
                     f"{t['exact']:.4f}", f"{t['fp_rate']:.4f}"))
    fin_pred = cache[systems[-1][0]][1]
    fin = metrics(list(test["gold"]), fin_pred)
    by_writer = []
    for w, g in test.groupby("writer"):
        m = metrics(list(g["gold"]), predict(final, g["text"]))
        by_writer.append((w, f"{m['f1']:.4f}", f"{m['fp_rate']:.4f}", m["n"]))

    f_ok, fp_ok = fin["f1"] >= cfg.ENTITY_TARGET_F1, fin["fp_rate"] <= cfg.ENTITY_MAX_FP_RATE
    lines = ["# Entity evaluation (M3c)", "",
             f"- Labels: LLM-generated. Dev writer ({cfg.SENT_DEV_WRITER}, {len(dev)} rows) used for alias/cue tuning; test = other writers ({len(test)} rows, {fin['n_empty']} with no entity).",
             "- Metrics are micro-averaged over (row, key) pairs.", "",
             "## Systems", "",
             _table(["system", "dev F1", "test F1", "test precision", "test recall", "test exact-set acc", "test FP rate (no-entity rows)"], rows), "",
             "## Per key, final system (test)", "",
             _table(["key", "precision", "recall", "F1", "support", "false positives"], per_key(list(test["gold"]), fin_pred)), "",
             "## Final system by writer (test)", "", _table(["writer", "F1", "FP rate", "rows"], by_writer), "",
             "## Done-check status", "",
             _table(["check", "status"], [
                 (f"micro-F1 >= {cfg.ENTITY_TARGET_F1}", f"{'PASS' if f_ok else 'FAIL'} ({fin['f1']:.4f})"),
                 (f"FP rate on no-entity rows <= {cfg.ENTITY_MAX_FP_RATE}", f"{'PASS' if fp_ok else 'FAIL'} ({fin['fp_rate']:.4f})")]), ""]
    cfg.ENTITY_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        print(f"{r[0]:36s} dev F1 {r[1]} | test F1 {r[2]} P {r[3]} R {r[4]} exact {r[5]} FP-rate {r[6]}")
    print(f"{'PASS' if f_ok else 'FAIL'} F1 gate {cfg.ENTITY_TARGET_F1} ({fin['f1']:.4f}); "
          f"{'PASS' if fp_ok else 'FAIL'} FP-rate gate {cfg.ENTITY_MAX_FP_RATE} ({fin['fp_rate']:.4f})")
    print(f"Wrote {cfg.ENTITY_REPORT_FILE}")


if __name__ == "__main__":
    main()