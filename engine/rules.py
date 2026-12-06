"""Rule table: one analysed message -> (patience delta, ego delta, tags). Pure function."""
from dataclasses import dataclass

from config import settings as cfg


@dataclass(frozen=True)
class Turn:
    t: float
    intent: str
    entities: frozenset
    tokens: frozenset


def tokens_of(pre) -> frozenset:
    toks = getattr(pre, "tokens", None) or str(getattr(pre, "clean", "")).split()
    return frozenset(toks)


def is_flagged(pre) -> bool:
    return bool(pre.is_empty or pre.is_gibberish or pre.is_symbol_only)


def is_repeat(tokens, history) -> bool:
    if not tokens:
        return False
    for old in history[-cfg.REPEAT_WINDOW:]:
        if old.tokens and len(tokens & old.tokens) / len(tokens | old.tokens) >= cfg.REPEAT_JACCARD:
            return True
    return False


def score_turn(a, phase, now, history, seen_entities):
    pre = a.pre
    if pre.is_empty:
        return -cfg.EMPTY_PATIENCE_PENALTY, 0.0, ["empty", "furious"]
    if pre.is_gibberish or pre.is_symbol_only:
        return -cfg.GIBBERISH_PATIENCE_PENALTY, 0.0, ["gibberish", "furious"]

    intent = a.intent.intent
    sent = a.sentiment
    ents = set(a.entities.keys)
    new = [e for e in sorted(ents) if e not in seen_entities]
    tags = []
    dp, de = cfg.INTENT_DELTAS[intent]
    dp, de = float(dp), float(de)

    if intent == "lore_question":
        liked = [e for e in new if e in cfg.EGO_ENTITIES][:cfg.ENTITY_EGO_MAX]
        if liked:
            de += cfg.ENTITY_EGO_BONUS * len(liked)
            tags.append("liked_topic")
    if any(e in cfg.HATED_ENTITIES for e in new):
        dp -= cfg.ENTITY_HATE_PATIENCE
        tags.append("hated_topic")

    dp += cfg.SENTIMENT_PATIENCE.get(sent.sentiment, 0.0)
    edp, ede = cfg.EMOTION_DELTAS.get(sent.emotion, (0, 0))
    dp += edp
    de += ede

    if sent.sarcasm:
        de = min(de, 0.0)
        dp -= cfg.SARCASM_PATIENCE
        tags.append("sarcasm")

    if is_repeat(tokens_of(pre), history):
        de = min(de, 0.0)
        dp -= cfg.REPEAT_PENALTY
        tags.append("repeat")

    if de > 0:
        de *= cfg.PHASE_EGO_MULT[phase]
        if intent == "flattery":
            n = sum(1 for h in history if h.intent == "flattery")
            if n:
                de *= cfg.FLATTERY_DECAY ** n
                tags.append("diminished")
        cd = cfg.INTENT_COOLDOWN_SECONDS.get(intent)
        if cd:
            last = next((h.t for h in reversed(history) if h.intent == intent), None)
            if last is not None and now - last < cd:
                de *= cfg.COOLDOWN_GAIN_MULT
                tags.append("cooldown")
    if dp < 0:
        dp *= cfg.PHASE_PATIENCE_MULT[phase]
    if dp <= -cfg.FURIOUS_PATIENCE_DROP:
        tags.append("furious")
    return dp, de, tags