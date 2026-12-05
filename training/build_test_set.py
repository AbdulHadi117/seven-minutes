"""Merge LLM-generated test CSVs into data/test/LLM_test.csv (no train overlap)."""
import io
import sys

import pandas as pd

from config import settings as cfg
from training.check_leakage import _jaccard, _tokens
from training.clean_data import dedupe_key, normalise


def _load(path):
    raw = path.read_text(encoding="utf-8-sig")
    raw = "\n".join(l for l in raw.splitlines() if not l.strip().startswith("```"))
    return pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False,
                       on_bad_lines="skip")


def main():
    if not cfg.TRAIN_FILE.exists():
        sys.exit(f"Missing {cfg.TRAIN_FILE}; run training.clean_data first.")
    train = pd.read_csv(cfg.TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    train_keys = set(train["text"].map(dedupe_key))
    train_tokens = [_tokens(t) for t in train["text"]]

    seen, kept, dropped = set(), [], {}
    for writer, name in cfg.TEST_RAW_FILES.items():
        path = cfg.RAW_DIR / name
        if not path.exists():
            print(f"Missing {path}, skipped.")
            continue
        df = _load(path)
        if not {"text", "intent"} <= set(df.columns):
            sys.exit(f"{name}: need columns text,intent; found {list(df.columns)}")
        for r in df.itertuples(index=False):
            t, label = normalise(r.text), r.intent.strip().lower()
            reason = None
            if not t:
                reason = "empty"
            elif label not in cfg.INTENTS:
                reason = "bad_intent"
            elif len(t) > cfg.MAX_INPUT_CHARS:
                reason = "too_long"
            else:
                k = dedupe_key(t)
                if k in seen:
                    reason = "duplicate_in_test"
                elif k in train_keys:
                    reason = "exact_in_train"
                else:
                    tt = _tokens(t)
                    if any(_jaccard(tt, s) >= cfg.NEAR_DUP_JACCARD for s in train_tokens):
                        reason = "near_in_train"
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            seen.add(k)
            kept.append((t, label, writer))

    if not kept:
        sys.exit("No rows kept.")
    out = pd.DataFrame(kept, columns=["text", "intent", "writer"])
    cfg.TEST_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg.LLM_TEST_FILE, index=False, encoding="utf-8")
    print(out["intent"].value_counts().reindex(cfg.INTENTS, fill_value=0).to_string())
    print(out["writer"].value_counts().to_string())
    print(f"kept={len(out)} dropped={dropped}")


if __name__ == "__main__":
    main()