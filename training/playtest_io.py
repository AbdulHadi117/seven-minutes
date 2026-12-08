"""Shared loader for playtest logs."""
import json
from pathlib import Path

from config import settings as cfg


def load_sessions(log_dir=cfg.LOG_DIR):
    sessions = {}
    for p in sorted(Path(log_dir).glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            sid = rec.get("session")
            if not sid:
                continue
            s = sessions.setdefault(sid, {"id": sid, "tag": "", "seed": None, "turns": [], "end": None})
            kind = rec.get("type")
            if kind == "start":
                s["tag"], s["seed"] = rec.get("tag", ""), rec.get("seed")
            elif kind == "turn":
                s["turns"].append(rec)
            elif kind == "end":
                s["end"] = rec
    out = []
    for s in sessions.values():
        if not s["turns"]:
            continue
        s["turns"].sort(key=lambda r: r.get("turn", 0))
        s["ending"] = (s["end"] or {}).get("ending") or "abandoned"
        out.append(s)
    return out