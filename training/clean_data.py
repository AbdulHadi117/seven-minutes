"""Merge new batches + old seed data into data/clean/train.csv."""
import re
import sys
import unicodedata

import pandas as pd

from config import settings as cfg

_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
})


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).translate(_QUOTES)
    return re.sub(r"\s+", " ", t).strip()


def dedupe_key(text: str) -> str:
    t = normalise(text).lower()
    key = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t)).strip()
    return key or t  # symbol-only rows keep their own identity


def _read(path, required):
    if not path.exists():
        sys.exit(f"Missing file: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"{path.name}: missing columns {missing}; found {list(df.columns)}")
    return df


def collect_new():
    rows = []
    for name in cfg.NEW_BATCH_FILES:
        df = _read(cfg.RAW_DIR / name, ["text", "intent", "group"])
        rows += [(r.text, r.intent, r.group, name) for r in df.itertuples(index=False)]
    return rows


def collect_old():
    mapped, other = [], []
    for name, prefix in ((cfg.OLD_INTENTS_FILE, "old"), (cfg.OLD_EVAL_FILE, "eval")):
        df = _read(cfg.RAW_DIR / name, ["text", "intent"])
        for i, r in enumerate(df.itertuples(index=False), 1):
            gid = f"{prefix}_{i:04d}"  # one group per old row
            if r.intent == cfg.OLD_REVIEW_LABEL:
                other.append((r.text, "", gid, name))
            elif r.intent in cfg.OLD_LABEL_MAP:
                mapped.append((r.text, cfg.OLD_LABEL_MAP[r.intent], gid, name))
            else:
                sys.exit(f"{name}: unknown old label {r.intent!r}")
    return mapped, other


def handle_review(candidates, seen_keys):
    path = cfg.RAW_DIR / cfg.OLD_REVIEW_FILE
    cols = ["text", "source", "group", "intent"]
    if not path.exists():
        out, seen = [], set(seen_keys)
        for text, _, gid, src in candidates:
            k = dedupe_key(text)
            if k in seen:
                continue
            seen.add(k)
            out.append({"text": normalise(text), "source": src, "group": gid, "intent": ""})
        pd.DataFrame(out, columns=cols).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"Created {path} with {len(out)} rows. Fill 'intent', then rerun.")
        return []
    df = _read(path, cols)
    rows, pending = [], 0
    for r in df.itertuples(index=False):
        label = r.intent.strip()
        if not label:
            pending += 1
            continue
        if label not in cfg.INTENTS:
            sys.exit(f"{path.name}: invalid intent {label!r} for text {r.text!r}")
        rows.append((r.text, label, r.group, r.source))
    if pending:
        print(f"{pending} review rows have no intent and were skipped.")
    return rows


def merge(rows):
    kept, dropped, first = [], [], {}
    for text, intent, group, src in rows:
        t = normalise(text)
        if intent not in cfg.INTENTS:
            sys.exit(f"Invalid intent {intent!r} for text {text!r} ({src})")
        if not t:
            dropped.append((text, intent, group, src, "empty"))
            continue
        if len(t) > cfg.MAX_INPUT_CHARS:
            dropped.append((t, intent, group, src, "too_long"))
            continue
        k = dedupe_key(t)
        if k in first:
            reason = "duplicate" if first[k] == intent else f"conflict_with_{first[k]}"
            dropped.append((t, intent, group, src, reason))
            continue
        first[k] = intent
        kept.append((t, intent, group))
    return kept, dropped


def main():
    new = collect_new()
    mapped, other = collect_old()
    seen = {dedupe_key(r[0]) for r in new + mapped}
    reviewed = handle_review(other, seen)

    kept, dropped = merge(new + mapped + reviewed)  # new batches win on duplicates

    cfg.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(kept, columns=["text", "intent", "group"]).to_csv(
        cfg.TRAIN_FILE, index=False, encoding="utf-8")
    pd.DataFrame(dropped, columns=["text", "intent", "group", "source", "reason"]).to_csv(
        cfg.DROPPED_FILE, index=False, encoding="utf-8")

    counts = pd.Series([r[1] for r in kept]).value_counts().reindex(cfg.INTENTS, fill_value=0)
    print(counts.to_string())
    print(f"kept={len(kept)} dropped={len(dropped)}")
    short = counts[counts < cfg.MIN_PER_INTENT]
    if len(short):
        print(f"BELOW {cfg.MIN_PER_INTENT}: " + ", ".join(f"{k}={v}" for k, v in short.items()))


if __name__ == "__main__":
    main()