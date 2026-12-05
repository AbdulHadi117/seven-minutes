"""Checks train.csv for duplicates, mixed-intent groups and train/test leakage."""
import sys

import pandas as pd

from config import settings as cfg
from training.clean_data import dedupe_key


def _tokens(text):
    return set(dedupe_key(text).split())


def _jaccard(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def main():
    if not cfg.TRAIN_FILE.exists():
        sys.exit(f"Missing {cfg.TRAIN_FILE}; run training.clean_data first.")
    train = pd.read_csv(cfg.TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    problems = []

    keys = train["text"].map(dedupe_key)
    dups = train[keys.duplicated(keep=False)]
    if len(dups):
        problems.append(f"{len(dups)} duplicate rows in train")

    bad = train[~train["intent"].isin(cfg.INTENTS)]
    if len(bad):
        problems.append(f"{len(bad)} rows with invalid intent in train")

    mixed = train.groupby("group")["intent"].nunique()
    mixed = mixed[mixed > 1]
    if len(mixed):
        problems.append(f"{len(mixed)} groups span more than one intent: {list(mixed.index)[:5]}")

    if not cfg.LLM_TEST_FILE.exists():
        print(f"{cfg.LLM_TEST_FILE} not found: train/test leakage check SKIPPED (not passed).")
    else:
        test = pd.read_csv(cfg.LLM_TEST_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        train_keys = set(keys)
        exact = test[test["text"].map(dedupe_key).isin(train_keys)]
        if len(exact):
            problems.append(f"{len(exact)} test rows exactly match train")
        train_tokens = [_tokens(t) for t in train["text"]]
        near = 0
        for t in test["text"]:
            tt = _tokens(t)
            if any(_jaccard(tt, s) >= cfg.NEAR_DUP_JACCARD for s in train_tokens):
                near += 1
        if near:
            problems.append(f"{near} test rows are near-duplicates of train (Jaccard >= {cfg.NEAR_DUP_JACCARD})")

    if problems:
        print("FAIL:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("PASS (checks that ran)")


if __name__ == "__main__":
    main()