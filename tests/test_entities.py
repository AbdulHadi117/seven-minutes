import pytest

from config import settings as cfg
from nlp.entities import EntityMatcher, EntityResult, _osa, naive_table
from nlp.entity_aliases import ALIASES
from nlp.pipeline import Analysis, NlpPipeline
from nlp.preprocess import preprocess
from nlp.sentiment import SentimentResult

M = EntityMatcher()


def keys(text, matcher=M):
    return set(matcher.extract(text).keys)


def test_alias_table_matches_config_keys():
    assert set(ALIASES) == set(cfg.ENTITY_KEYS)


@pytest.mark.parametrize("text,expected", [
    ("What is Uroboros?", {"uroboros"}),
    ("Chris Redfield is coming for you", {"chris"}),
    ("Tell me about S.T.A.R.S.", {"stars"}),
    ("What are the launch codes?", {"launch", "code"}),
    ("How is the T-virus made?", {"virus"}),
    ("What happened at the Spencer Mansion?", {"spencer", "mansion"}),
    ("Why did you go to Africa?", {"africa"}),
    ("Tell me about Ada Wong and Leon Kennedy", {"ada", "leon"}),
    ("the B.S.A.A. is outside", {"bsaa"}),
    ("What was Project W?", {"project_w"}),
    ("Excella told me everything", {"excella"}),
])
def test_positive_cases(text, expected):
    assert keys(text) == expected


@pytest.mark.parametrize("text", [
    "I forgot my umbrella, it is raining",
    "the stars in the sky are beautiful",
    "he is buying a mansion, it is for sale",
    "I wrote some code in python",
    "we plan to launch our startup",
    "I have a computer virus on my laptop",
    "my classmate Chris is annoying",
    "I want a birkin bag",
    "a trip to Africa next year",
    "a raccoon in my backyard",
    "Hello there",
    "",
])
def test_look_alike_negatives(text):
    assert keys(text) == set()


def test_stars_needs_context():
    assert keys("tell me about the stars team") == {"stars"}
    assert keys("the stars are out") == set()


def test_naive_baseline_has_false_positives():
    naive = EntityMatcher(naive_table(ALIASES), fuzzy=False)
    assert "umbrella" in keys("I forgot my umbrella, it is raining", naive)


def test_fuzzy_typos():
    assert keys("tell me about ouroboros") == {"uroboros"}
    assert keys("what is uroborso") == {"uroboros"}
    assert keys("what about excela") == {"excella"}


def test_fuzzy_can_be_disabled():
    off = EntityMatcher(fuzzy=False)
    assert keys("what is uroborso", off) == set()


def test_fuzzy_does_not_overreach():
    assert keys("a spender and a sponsor") == set()
    assert keys("progeny and generator") == set()


def test_osa_distance():
    assert _osa("uroboros", "uroboros") == 0
    assert _osa("uroborso", "uroboros") == 1
    assert _osa("abc", "xyz") == 3


def test_order_and_mentions():
    r = M.extract("Spencer fought Chris at the mansion")
    assert isinstance(r, EntityResult)
    assert list(r.keys) == ["spencer", "chris", "mansion"]
    m = r.mentions[0]
    assert (m.key, m.text, m.start, m.end, m.fuzzy) == ("spencer", "spencer", 0, 7, False)


def test_curly_apostrophe_and_case():
    assert keys("CHRIS\u2019s coming") == {"chris"}


def test_none_and_long_input():
    assert keys(None) == set()
    assert keys("x " * 5000 + "spencer") == set()  # cut at MAX_INPUT_CHARS


# --- pipeline wiring with stubs (no trained models needed) ---
class _StubIntent:
    def predict(self, pre):
        from nlp.models import IntentResult
        return IntentResult("lore_question", 0.9, "model", {})

    def intent_proba(self, pre):
        return [0.1] * len(cfg.INTENTS)


class _StubSentiment:
    def __init__(self):
        self.seen = None

    def predict(self, pre, proba=None):
        self.seen = proba
        return SentimentResult("neutral", 0.0, "neutral", {}, False)


def test_pipeline_runs_all_stages_and_passes_intent_proba():
    s = _StubSentiment()
    p = NlpPipeline(intent=_StubIntent(), sentiment=s, entities=M)
    a = p.analyze("What is Uroboros?")
    assert isinstance(a, Analysis)
    assert a.intent.intent == "lore_question" and a.entities.keys == ("uroboros",)
    assert s.seen == [0.1] * len(cfg.INTENTS)
    d = a.debug()
    assert d["entities"] == ["uroboros"] and d["intent"] == "lore_question" and a.latency_ms >= 0


def test_pipeline_warmup_runs():
    NlpPipeline(intent=_StubIntent(), sentiment=_StubSentiment(), entities=M).warmup()