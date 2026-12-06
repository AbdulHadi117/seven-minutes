import json
import random
import re

import pytest

from config import settings as cfg
from dialogue.replies import ReplyBank
from engine.game import Engine
from engine.sim import BOTS, make


def all_lines(node, path=""):
    if isinstance(node, list):
        for l in node:
            yield path, l
    elif isinstance(node, dict):
        for k, v in node.items():
            if k != "entity_names":
                yield from all_lines(v, f"{path}.{k}" if path else k)


@pytest.fixture(scope="module")
def data():
    with open(cfg.DIALOGUE_FILE, encoding="utf-8") as f:
        return json.load(f)


def test_every_intent_phase_has_enough_variants(data):
    for intent in cfg.INTENTS:
        for phase, _, _ in cfg.PHASES:
            assert len(data["intent"][intent][phase]) >= cfg.MIN_VARIANTS, (intent, phase)


def test_lines_fit_and_are_clean(data):
    for path, l in all_lines(data):
        assert l.strip() and len(l) <= cfg.MAX_LINE_CHARS, (path, l)
        assert not set(re.findall(r"\{(\w+)\}", l)) - {"entity", "topic"}, (path, l)


def test_no_duplicate_lines_anywhere(data):
    lines = [l for _, l in all_lines(data)]
    assert len(lines) == len(set(lines))


def test_entity_names_cover_templated_entities(data):
    for k in cfg.EGO_ENTITIES | cfg.HATED_ENTITIES:
        assert k in data["entity_names"]


def _an(intent="stalling", ents=(), **flags):
    a = make(random.Random(0), intent, entities=ents)
    for k, v in flags.items():
        setattr(a.pre, k, v)
    return a


def test_furious_replies_for_empty_and_gibberish():
    e = Engine(1); e.pending = []; b = ReplyBank(1)
    for flag in ("is_empty", "is_gibberish"):
        a = _an(**{flag: True})
        r = b.reply(a, e.submit(a), e)
        assert r.kind == "furious"


def test_gate_and_ending_and_entity_replies():
    b = ReplyBank(1)
    e = Engine(1); e.pending = []
    a = make(random.Random(1), "lore_question", entities=("launch", "code"))
    assert b.reply(a, e.submit(a), e).kind == "gate"
    a = make(random.Random(2), "lore_question", entities=("spencer",))
    r = b.reply(a, e.submit(a), e)
    assert r.kind == "lore" and "Spencer" in r.text
    e.ego, e.prior_lore = 90, True
    a = make(random.Random(3), "lore_question", entities=("launch", "code"))
    s = e.submit(a)
    assert s.ending == cfg.ENDING_WIN and b.reply(a, s, e).kind == "ending"


def test_event_lines():
    from engine.game import Event
    b = ReplyBank(1)
    assert "Project W" in b.event_line(Event("backup_hint", 10, "project_w")).text
    assert b.event_line(Event("backup_hint", 10, None)).kind == "event"
    assert b.event_line(Event("wesker_interrupt", 10)).kind == "event"


def _run(bot, seed, bank):
    rng = random.Random(seed)
    eng = Engine(seed); bank.reset(seed)
    texts = [bank.opening_line().text]
    while eng.ending is None:
        for ev in eng.tick(rng.uniform(*cfg.SIM_TYPING_SECONDS)):
            texts.append(bank.event_line(ev).text)
        if eng.ending:
            break
        a = bot(rng, eng)
        texts.append(bank.reply(a, eng.submit(a), eng).text)
    if eng.ending:
        texts.append(bank.ending_line(eng.ending).text)
    return texts


@pytest.mark.parametrize("name", ["mixed_random", "strategist", "pure_stall"])
def test_no_line_reused_in_50_runs(name):
    bank = ReplyBank(1)
    for s in range(cfg.DIALOGUE_SIM_RUNS):
        texts = _run(BOTS[name], s, bank)
        assert len(texts) == len(set(texts)), (name, s)
        assert bank.reuse_count == 0, (name, s)