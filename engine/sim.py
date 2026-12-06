"""Bot simulations. Bots build Analysis-shaped objects directly, so no NLP models are needed.
Run: python -m engine.sim"""
import random
from types import SimpleNamespace as NS

from config import settings as cfg
from engine.game import Engine

LIKED = sorted(cfg.EGO_ENTITIES)


def make(rng, intent, text=None, entities=(), sentiment="neutral", emotion="neutral", sarcasm=False):
    if text is None:
        text = " ".join(f"w{rng.randrange(10**6)}" for _ in range(5))
    pre = NS(raw=text, clean=text, tokens=text.split(), is_empty=False, is_symbol_only=False, is_gibberish=False)
    return NS(pre=pre, intent=NS(intent=intent), entities=NS(keys=tuple(entities)),
              sentiment=NS(sentiment=sentiment, emotion=emotion, sarcasm=sarcasm))


def bot_stall(rng, eng):
    return make(rng, "stalling")


def bot_flatter(rng, eng):
    return make(rng, "flattery", sentiment="positive", emotion="admiration")


def bot_exploit(rng, eng):
    """Old exploit: 5 flattery lines, then the launch question, repeated."""
    if len(eng.history) % 6 < 5:
        return bot_flatter(rng, eng)
    return make(rng, "lore_question", entities=("launch", "code"))


def bot_mixed(rng, eng):
    if rng.random() < 0.05:
        return make(rng, "lore_question", entities=("launch", "code"))
    intent = rng.choice(cfg.INTENTS)
    ents = tuple(rng.sample(cfg.ENTITY_KEYS, rng.choice([0, 1, 2]))) if intent == "lore_question" else ()
    return make(rng, intent, entities=ents, sentiment=rng.choice(cfg.SENTIMENT_LABELS),
                emotion=rng.choice(cfg.EMOTION_LABELS))


def bot_spam(rng, eng):
    return make(rng, "flattery", text="you are great wesker", sentiment="positive", emotion="admiration")


def bot_strategist(rng, eng):
    """Reference player (reads the engine state, so an oracle): lore + flattery, then the code question."""
    if rng.random() < cfg.SIM_STRATEGIST_NOISE:
        return make(rng, rng.choice(["stalling", "small_talk", "negotiation", "other"]))
    if eng.ego >= cfg.EGO_WIN and eng.prior_lore:
        return make(rng, "lore_question", entities=("launch", "code"))
    if rng.random() < 0.7:
        return make(rng, "lore_question", entities=(rng.choice(LIKED),), emotion="admiration", sentiment="positive")
    return make(rng, "flattery", sentiment="positive", emotion="admiration")


BOTS = {"pure_stall": bot_stall, "pure_flattery": bot_flatter, "flatter5_plus_launch": bot_exploit,
        "mixed_random": bot_mixed, "spam": bot_spam, "strategist": bot_strategist}


def play(bot, seed):
    rng = random.Random(seed)
    eng = Engine(seed)
    while eng.ending is None:
        eng.tick(rng.uniform(*cfg.SIM_TYPING_SECONDS))
        if eng.ending:
            break
        eng.submit(bot(rng, eng))
    return eng


def run(bot, n=cfg.SIM_RUNS, base_seed=cfg.SEED):
    counts = {cfg.ENDING_WIN: 0, cfg.ENDING_ATTACK: 0, cfg.ENDING_TIMEOUT: 0}
    for i in range(n):
        counts[play(bot, base_seed + i).ending] += 1
    return {k: v / n for k, v in counts.items()}


if __name__ == "__main__":
    print(f"{'bot':22} {'win':>7} {'attack':>7} {'timeout':>8}")
    for name, bot in BOTS.items():
        r = run(bot)
        print(f"{name:22} {r[cfg.ENDING_WIN]:7.1%} {r[cfg.ENDING_ATTACK]:7.1%} {r[cfg.ENDING_TIMEOUT]:8.1%}")