"""Merge LLM-labelled sentiment/emotion/entity CSVs into a dev split and a test split (M3b)."""
import sys

import pandas as pd

from config import settings as cfg
from training.build_test_set import _load
from training.clean_data import dedupe_key, normalise

_SENT_ALIASES = {"pos": "positive", "neg": "negative", "neu": "neutral"}


def _entities(cell):
    parts = [p.strip().lower().replace(" ", "_") for p in str(cell).replace(",", ";").split(";")]
    return [p for p in parts if p and p not in ("none", "null", "nan", "-")]


def main():
    seen, kept, dropped = set(), [], {}
    for writer, name in cfg.SENT_RAW_FILES.items():
        path = cfg.RAW_DIR / name
        if not path.exists():
            print(f"Missing {path}, skipped.")
            continue
        df = _load(path)
        need = {"text", "sentiment", "emotion", "entities"}
        if not need <= set(df.columns):
            sys.exit(f"{name}: need columns {sorted(need)}; found {list(df.columns)}")
        for r in df.itertuples(index=False):
            t = normalise(r.text)
            sent = r.sentiment.strip().lower()
            sent = _SENT_ALIASES.get(sent, sent)
            emo = r.emotion.strip().lower()
            ents = _entities(r.entities)
            reason = None
            if not t:
                reason = "empty"
            elif len(t) > cfg.MAX_INPUT_CHARS:
                reason = "too_long"
            elif sent not in cfg.SENTIMENT_LABELS:
                reason = "bad_sentiment"
            elif emo not in cfg.EMOTION_LABELS:
                reason = "bad_emotion"
            elif any(e not in cfg.ENTITY_KEYS for e in ents):
                reason = "unknown_entity"
            elif dedupe_key(t) in seen:
                reason = "duplicate"
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            seen.add(dedupe_key(t))
            kept.append((t, sent, emo, ";".join(sorted(set(ents))), writer))
    if not kept:
        sys.exit("No rows kept.")
    out = pd.DataFrame(kept, columns=["text", "sentiment", "emotion", "entities", "writer"])
    dev = out[out["writer"] == cfg.SENT_DEV_WRITER]
    test = out[out["writer"] != cfg.SENT_DEV_WRITER]
    if dev.empty or test.empty:
        sys.exit(f"Need rows from dev writer {cfg.SENT_DEV_WRITER!r} and at least one other writer.")
    cfg.TEST_DIR.mkdir(parents=True, exist_ok=True)
    dev.to_csv(cfg.SENT_DEV_FILE, index=False, encoding="utf-8")
    test.to_csv(cfg.SENT_TEST_FILE, index=False, encoding="utf-8")
    for name, d in (("dev", dev), ("test", test)):
        print(f"{name}: {len(d)} rows")
        print("  sentiment: " + ", ".join(f"{k}={v}" for k, v in d["sentiment"].value_counts().items()))
        print("  emotion:   " + ", ".join(f"{k}={v}" for k, v in d["emotion"].value_counts().items()))
        print(f"  rows with entities: {(d['entities'] != '').sum()}")
    print(f"dropped={dropped}")


if __name__ == "__main__":
    main()