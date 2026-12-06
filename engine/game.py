"""Game state machine. Injected clock: the UI calls tick(dt) each frame, sims call it with simulated seconds."""
import random
from dataclasses import dataclass

from config import settings as cfg
from engine.rules import Turn, is_flagged, score_turn, tokens_of


@dataclass(frozen=True)
class Event:
    kind: str            # "backup_hint" | "wesker_interrupt"
    t: float
    topic: str | None = None


@dataclass(frozen=True)
class StepResult:
    d_patience: float
    d_ego: float
    patience: float
    ego: float
    phase: str
    intent: str
    tags: tuple
    ending: str | None

    @property
    def furious(self) -> bool:
        return "furious" in self.tags


def _clamp(x):
    return max(cfg.METER_MIN, min(cfg.METER_MAX, x))


class Engine:
    def __init__(self, seed=cfg.SEED):
        self.reset(seed)

    def reset(self, seed=None):
        self.rng = random.Random(cfg.SEED if seed is None else seed)
        self.t = 0.0
        self.patience = cfg.START_PATIENCE
        self.ego = cfg.START_EGO
        self.history: list[Turn] = []
        self.seen_entities: set[str] = set()
        self.prior_lore = False
        self.ending: str | None = None
        self.events_fired: list[Event] = []
        self.pending = self._schedule()

    @property
    def phase(self) -> str:
        for name, s, e in cfg.PHASES:
            if s <= self.t < e:
                return name
        return cfg.PHASES[-1][0]

    @property
    def remaining(self) -> float:
        return max(0.0, cfg.GAME_SECONDS - self.t)

    # ---- events (hidden scheduler, random times) ----
    def _schedule(self):
        kinds = ["backup_hint"] * cfg.EVENT_HINT_COUNT + ["wesker_interrupt"] * cfg.EVENT_INTERRUPT_COUNT
        self.rng.shuffle(kinds)
        lo, hi = cfg.EVENT_MIN_TIME, cfg.GAME_SECONDS - cfg.EVENT_MIN_TIME
        times = []
        for _ in range(len(kinds)):
            for _try in range(50):
                c = self.rng.uniform(lo, hi)
                if all(abs(c - x) >= cfg.EVENT_MIN_GAP for x in times):
                    break
            times.append(c)
        return sorted(zip(times, kinds))

    def _fire(self, t, kind):
        topic = None
        if kind == "backup_hint":
            options = sorted(cfg.EGO_ENTITIES - self.seen_entities)
            topic = self.rng.choice(options) if options else None
        else:
            self.patience = _clamp(self.patience - cfg.INTERRUPT_PATIENCE)
        ev = Event(kind, t, topic)
        self.events_fired.append(ev)
        return ev

    # ---- time ----
    def tick(self, dt: float) -> list[Event]:
        out = []
        while dt > 1e-9 and self.ending is None:
            end = next((e for _, s, e in cfg.PHASES if s <= self.t < e), cfg.GAME_SECONDS)
            step = min(dt, end - self.t, cfg.GAME_SECONDS - self.t)
            self.patience = _clamp(self.patience - cfg.PATIENCE_DRAIN_PER_SEC[self.phase] * step)
            self.ego = _clamp(self.ego - cfg.EGO_DECAY_PER_SEC * step)
            self.t += step
            dt -= step
            while self.pending and self.pending[0][0] <= self.t:
                t, kind = self.pending.pop(0)
                out.append(self._fire(t, kind))
            self._check_end()
        return out

    def _check_end(self):
        if self.ending:
            return
        if self.patience <= cfg.METER_MIN:
            self.ending = cfg.ENDING_ATTACK
        elif self.t >= cfg.GAME_SECONDS:
            self.ending = cfg.ENDING_TIMEOUT

    # ---- player message ----
    def submit(self, a) -> StepResult:
        if self.ending:
            raise RuntimeError("game already ended")
        phase = self.phase
        flagged = is_flagged(a.pre)
        intent = a.intent.intent
        ents = frozenset(a.entities.keys)
        gate_q = (not flagged) and intent == "lore_question" and bool(ents & cfg.GATE_ENTITIES)

        if gate_q and self.ego >= cfg.EGO_WIN and self.prior_lore:
            self.ending = cfg.ENDING_WIN
            return StepResult(0.0, 0.0, self.patience, self.ego, phase, intent, ("codes_leaked",), self.ending)

        dp, de, tags = score_turn(a, phase, self.t, self.history, self.seen_entities)
        if gate_q:
            dp -= cfg.GATE_FAIL_PATIENCE
            tags.append("gate_ego" if self.ego < cfg.EGO_WIN else "gate_prior")
            if "furious" not in tags and dp <= -cfg.FURIOUS_PATIENCE_DROP:
                tags.append("furious")

        self.patience = _clamp(self.patience + dp)
        self.ego = _clamp(self.ego + de)
        if not flagged:
            self.history.append(Turn(self.t, intent, ents, tokens_of(a.pre)))
            self.seen_entities |= ents
            if intent == "lore_question" and (ents - cfg.GATE_ENTITIES):
                self.prior_lore = True
        self._check_end()
        return StepResult(dp, de, self.patience, self.ego, phase, intent, tuple(tags), self.ending)