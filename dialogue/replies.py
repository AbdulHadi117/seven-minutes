"""Templated reply bank. No line is reused within a run until every candidate pool is exhausted."""
import json
import random
from dataclasses import dataclass

from config import settings as cfg


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str   # reply | furious | gate | tag | lore | ending | event | opening


class ReplyBank:
    def __init__(self, seed=cfg.SEED, path=cfg.DIALOGUE_FILE):
        with open(path, encoding="utf-8") as f:
            self.data = json.load(f)
        self.reset(seed)

    def reset(self, seed=None):
        self.rng = random.Random(cfg.SEED if seed is None else seed)
        self.used: set[str] = set()
        self.last_used: dict[str, int] = {}
        self.reuse_count = 0
        self._n = 0

    # ---- helpers ----
    def _pool(self, path: str) -> list[str]:
        node = self.data
        for part in path.split("."):
            node = node[part]
        return node

    def _name(self, key: str) -> str:
        return self.data["entity_names"].get(key, key.replace("_", " ").title())

    def _mark(self, line):
        self.used.add(line)
        self._n += 1
        self.last_used[line] = self._n

    @staticmethod
    def _fmt(line, fmt):
        out = line.format(**fmt) if fmt else line
        return out[0].upper() + out[1:]

    def _choose(self, candidates):
        """candidates: list of (pool_path, kind, fmt). First pool with an unused line wins."""
        for path, kind, fmt in candidates:
            fresh = [l for l in self._pool(path) if l not in self.used]
            if fresh:
                line = self.rng.choice(fresh)
                self._mark(line)
                return Reply(self._fmt(line, fmt), kind)
        # everything used: least recently used line across all candidates
        pairs = [(l, kind, fmt) for path, kind, fmt in candidates for l in self._pool(path)]
        oldest = min(self.last_used.get(l, 0) for l, _, _ in pairs)
        line, kind, fmt = self.rng.choice([p for p in pairs if self.last_used.get(p[0], 0) == oldest])
        self.reuse_count += 1
        self._mark(line)
        return Reply(self._fmt(line, fmt), kind)

    # ---- public API ----
    def opening_line(self) -> Reply:
        return self._choose([("opening", "opening", None)])

    def ending_line(self, ending: str) -> Reply:
        return self._choose([(f"ending.{ending}", "ending", None)])

    def event_line(self, event) -> Reply:
        if event.kind == "backup_hint":
            if event.topic:
                return self._choose([("hint", "event", {"topic": self._name(event.topic)}),
                                     ("hint_none", "event", None)])
            return self._choose([("hint_none", "event", None)])
        return self._choose([("interrupt", "event", None)])

    def reply(self, analysis, step, engine=None) -> Reply:
        if step.ending:
            return self.ending_line(step.ending)
        tags, intent, phase = set(step.tags), step.intent, step.phase
        keys = list(analysis.entities.keys)
        cands = []
        if "empty" in tags:
            cands.append(("furious.empty", "furious", None))
        elif "gibberish" in tags:
            cands.append(("furious.gibberish", "furious", None))
        else:
            gate = "gate_prior" if "gate_prior" in tags else "gate_ego" if "gate_ego" in tags else None
            if gate:
                cands.append((f"gate.{gate}", "gate", None))
            if "repeat" in tags:
                cands.append(("tags.repeat", "tag", None))
            if "sarcasm" in tags:
                cands.append(("tags.sarcasm", "tag", None))
            if intent == "lore_question" and not gate:
                hated = next((k for k in keys if k in cfg.HATED_ENTITIES), None)
                liked = next((k for k in keys if k in cfg.EGO_ENTITIES), None)
                if "hated_topic" in tags and hated:
                    cands.append(("lore_hated", "lore", {"entity": self._name(hated)}))
                if liked:
                    cands.append(("lore_liked", "lore", {"entity": self._name(liked)}))
            if "diminished" in tags:
                cands.append(("tags.diminished", "tag", None))
            if "cooldown" in tags:
                cands.append(("tags.cooldown", "tag", None))
            cands.append((f"intent.{intent}.{phase}", "reply", None))
            for other, _s, _e in cfg.PHASES:
                if other != phase:
                    cands.append((f"intent.{intent}.{other}", "reply", None))
            cands.append(("fallback", "reply", None))
        r = self._choose(cands)
        return Reply(r.text, "furious") if "furious" in tags else r