import random
from types import SimpleNamespace as NS

import pytest

from config import settings as cfg
from engine.game import Engine
from engine.sim import BOTS, make, play, run


def msg(intent, ents=(), **kw):
    return make(random.Random(), intent, entities=ents, **kw)


def flagged(kind):
    pre = NS(raw="", clean="", tokens=[], is_empty=kind == "empty", is_symbol_only=False, is_gibberish=kind == "gibberish")
    return NS(pre=pre, intent=NS(intent="other"), entities=NS(keys=()),
              sentiment=NS(sentiment="neutral", emotion="neutral", sarcasm=False))


def ready(ego=90.0, prior=True):
    e = Engine(1)
    e.pending = []
    e.ego = ego
    e.prior_lore = prior
    return e


# ---- ending conditions / win gate ----
def test_win_needs_ego_prior_and_lore_launch_question():
    e = ready()
    assert e.submit(msg("lore_question", ("launch", "code"))).ending == cfg.ENDING_WIN


@pytest.mark.parametrize("ego,prior,intent", [
    (90, False, "lore_question"),   # no prior lore question
    (60, True, "lore_question"),    # ego too low
    (90, True, "negotiation"),      # a demand for the codes is not a lore question
    (90, True, "threatening"),
    (90, True, "begging"),
])
def test_win_gate_blocks(ego, prior, intent):
    e = ready(ego, prior)
    r = e.submit(msg(intent, ("launch", "code")))
    assert r.ending is None and e.ending is None


def test_gate_fail_costs_patience():
    e = ready(90, False)
    r = e.submit(msg("lore_question", ("launch", "code")))
    assert "gate_prior" in r.tags and r.d_patience < 0


def test_launch_question_is_not_its_own_prior_lore():
    e = ready(90, False)
    e.submit(msg("lore_question", ("launch", "code")))
    assert e.prior_lore is False


def test_ego_alone_never_wins():
    e = ready(100, False)
    e.tick(300)
    assert e.ending != cfg.ENDING_WIN


def test_patience_zero_attacks_and_timeout_loses():
    e = Engine(1)
    e.pending = []
    e.patience = 0.5
    e.tick(10)
    assert e.ending == cfg.ENDING_ATTACK
    e = Engine(1)
    e.pending = []
    e.patience = 100
    e.tick(cfg.GAME_SECONDS + 5)
    assert e.ending == cfg.ENDING_TIMEOUT and e.t == cfg.GAME_SECONDS


def test_submit_after_end_raises():
    e = Engine(1)
    e.ending = cfg.ENDING_TIMEOUT
    with pytest.raises(RuntimeError):
        e.submit(msg("stalling"))


# ---- phases / drain ----
def test_phase_boundaries():
    e = Engine(1)
    e.pending = []
    assert e.phase == "toying"
    e.tick(120); assert e.phase == "irritated"
    e.tick(180); assert e.phase == "desperate"


def test_drain_across_boundary():
    e = Engine(1)
    e.pending = []
    e.tick(130)
    want = 100 - 120 * cfg.PATIENCE_DRAIN_PER_SEC["toying"] - 10 * cfg.PATIENCE_DRAIN_PER_SEC["irritated"]
    assert e.patience == pytest.approx(want)


# ---- penalties / anti-exploit ----
@pytest.mark.parametrize("kind", ["empty", "gibberish"])
def test_flagged_input_penalises_patience_only_and_is_furious(kind):
    e = Engine(1); e.pending = []
    r = e.submit(flagged(kind))
    assert r.d_patience < 0 and r.d_ego == 0 and r.furious
    assert e.history == []


def test_repeat_penalty():
    e = Engine(1); e.pending = []
    a = make(random.Random(0), "flattery", text="you are great wesker", sentiment="positive")
    e.submit(a)
    r = e.submit(a)
    assert "repeat" in r.tags and r.d_ego <= 0


def test_flattery_diminishing_returns():
    e = Engine(1); e.pending = []
    gains = []
    for i in range(4):
        e.t += 100  # avoid cooldown
        gains.append(e.submit(msg("flattery", sentiment="positive", text=f"praise number {i} xx{i}yy")).d_ego)
    assert gains[0] > gains[1] > gains[2] > gains[3] > 0


def test_cooldown_reduces_gain():
    e = Engine(1); e.pending = []
    r1 = e.submit(make(random.Random(1), "lore_question", entities=("spencer",)))
    r2 = e.submit(make(random.Random(2), "lore_question", entities=("uroboros",)))
    assert "cooldown" not in r1.tags and "cooldown" in r2.tags


def test_sarcasm_gives_no_ego():
    e = Engine(1); e.pending = []
    r = e.submit(make(random.Random(3), "flattery", sentiment="positive", sarcasm=True))
    assert r.d_ego <= 0 and r.d_patience < 0


def test_meters_stay_in_range():
    for name, bot in BOTS.items():
        for s in range(30):
            rng = random.Random(s); e = Engine(s)
            while e.ending is None:
                e.tick(rng.uniform(*cfg.SIM_TYPING_SECONDS))
                if e.ending:
                    break
                e.submit(bot(rng, e))
                assert 0 <= e.patience <= 100 and 0 <= e.ego <= 100


# ---- events ----
def test_events_counts_and_determinism():
    a, b = Engine(7), Engine(7)
    assert a.pending == b.pending
    a.tick(cfg.GAME_SECONDS)
    kinds = [x.kind for x in a.events_fired]
    assert kinds.count("backup_hint") == cfg.EVENT_HINT_COUNT
    assert kinds.count("wesker_interrupt") == cfg.EVENT_INTERRUPT_COUNT
    assert all(cfg.EVENT_MIN_TIME <= x.t <= cfg.GAME_SECONDS - cfg.EVENT_MIN_TIME for x in a.events_fired)


def test_hint_topic_is_never_a_gate_entity():
    for s in range(20):
        e = Engine(s); e.tick(cfg.GAME_SECONDS)
        assert all(x.topic not in cfg.GATE_ENTITIES for x in e.events_fired)


# ---- bot simulations (M4 done-check) ----
def test_pure_stall_bot_rarely_wins():
    assert run(BOTS["pure_stall"], 300)[cfg.ENDING_WIN] < cfg.STALL_WIN_MAX


def test_pure_flattery_bot_rarely_wins():
    assert run(BOTS["pure_flattery"], 300)[cfg.ENDING_WIN] < cfg.FLATTERY_WIN_MAX


def test_five_flattery_plus_launch_exploit_never_wins():
    assert run(BOTS["flatter5_plus_launch"], 300)[cfg.ENDING_WIN] == 0


def test_spam_and_mixed_bots_do_not_win():
    assert run(BOTS["spam"], 300)[cfg.ENDING_WIN] == 0
    assert run(BOTS["mixed_random"], 300)[cfg.ENDING_WIN] < cfg.FLATTERY_WIN_MAX


def test_every_ending_is_reachable():
    ends = {play(BOTS[b], s).ending for b in ("pure_stall", "pure_flattery", "strategist") for s in range(20)}
    assert ends == {cfg.ENDING_WIN, cfg.ENDING_ATTACK, cfg.ENDING_TIMEOUT}