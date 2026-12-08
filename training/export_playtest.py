"""Turn playtest logs into an unlabeled CSV for human labeling.
Predictions are deliberately NOT included, so labels are not anchored on the model.
Run: python -m training.export_playtest"""
import csv
import random

from config import settings as cfg
from training.playtest_io import load_sessions


def build_rows(sessions):
    seen, rows = set(), []
    for s in sessions:
        for t in s["turns"]:
            d = t.get("debug", {})
            text = (d.get("text") or "").strip()
            flags = d.get("flags", {})
            if not text or flags.get("gibberish") or flags.get("symbol_only") or flags.get("empty"):
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"text": text, "session": s["id"]})
    random.Random(cfg.SEED).shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = i
    return rows


def main():
    rows = build_rows(load_sessions())
    cfg.PLAYTEST_UNLABELED_FILE.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text", "session", "intent", "sentiment", "emotion", "entities"]
    with open(cfg.PLAYTEST_UNLABELED_FILE, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "intent": "", "sentiment": "", "emotion": "", "entities": ""})
    print(f"wrote {len(rows)} unique messages to {cfg.PLAYTEST_UNLABELED_FILE}")


if __name__ == "__main__":
    main()