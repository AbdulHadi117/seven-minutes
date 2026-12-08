"""Anonymised per-turn playtest log (FR13). One JSONL file per game session. Never raises into the game."""
import json
import time
import uuid

from config import settings as cfg


class PlayLogger:
    def __init__(self, tag="", directory=cfg.LOG_DIR, enabled=True):
        self.tag = tag
        self.dir = directory
        self.enabled = enabled
        self.session = None
        self.path = None

    def new_session(self, seed):
        if self.session is not None:
            self.end({"ending": "abandoned"})
        self.session = uuid.uuid4().hex[:8]          # random id, not linked to a person or machine
        self.path = self.dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{self.session}.jsonl"
        self._write({"type": "start", "seed": seed, "tag": self.tag, "log_version": cfg.LOG_VERSION})

    def turn(self, record):
        self._write({"type": "turn", **record})

    def end(self, summary):
        if self.session is None:
            return
        self._write({"type": "end", **summary})
        self.session = None

    def _write(self, rec):
        if not (self.enabled and self.session):
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"session": self.session, **rec}, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass