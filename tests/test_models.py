import pytest

from config import settings as cfg
from nlp.models import (IntentClassifier, IntentResult, keyword_intent,
                        make_pipeline, override_intent)
from nlp.preprocess import preprocess

_TRAIN = [
    ("give me a moment to think", "stalling"), ("wait a second please hold on", "stalling"),
    ("let me catch my breath", "stalling"), ("hold on i need a minute", "stalling"),
    ("you are brilliant wesker", "flattery"), ("your plan is genius", "flattery"),
    ("i admire your mind", "flattery"), ("what a remarkable plan", "flattery"),
    ("i will kill you", "threatening"), ("you will pay for this", "threatening"),
    ("i will destroy you", "threatening"), ("i will hunt you down", "threatening"),
]


@pytest.fixture(scope="module")
def clf():
    X = [preprocess(t).model_text for t, _ in _TRAIN]
    y = [i for _, i in _TRAIN]
    model = make_pipeline("lr", 10.0).fit(X, y)
    return IntentClassifier(bundle={"model": model, "threshold": 0.0})


def test_keyword_rules_and_default():
    assert keyword_intent("Please, have mercy") == "begging"
    assert keyword_intent("asdf qwer") == cfg.FALLBACK_INTENT
    assert keyword_intent(None) == cfg.FALLBACK_INTENT


@pytest.mark.parametrize("text", [
    "Genius plan, said no one ever.", "Wow, you're so smart, said no one.",
    "You're not smart, just lucky.", "You\u2019re not a genius, just a lucky man.",
])
def test_override_insult(text):
    hit = override_intent(text)
    assert hit and hit[1] == "insult"


@pytest.mark.parametrize("text", ["What do you want from me?", "What do you want?", "what will it take?",
                                  "What's your price?", "Name your terms."])
def test_override_negotiation(text):
    hit = override_intent(text)
    assert hit and hit[1] == "negotiation"


@pytest.mark.parametrize("text", ["Your plan is brilliant.", "What do you want to eat?",
                                  "What is Uroboros?", "I am not afraid of you", ""])
def test_override_does_not_fire(text):
    assert override_intent(text) is None


def test_empty_and_symbol_flags(clf):
    r = clf.predict_text("")
    assert (r.intent, r.source) == (cfg.FALLBACK_INTENT, "flag:empty")
    r = clf.predict_text("???")
    assert (r.intent, r.source) == (cfg.FALLBACK_INTENT, "flag:symbol")


def test_override_beats_model(clf):
    r = clf.predict_text("Genius plan, said no one ever.")
    assert r.intent == "insult" and r.source.startswith("override:")


def test_overrides_can_be_disabled(clf):
    off = IntentClassifier(bundle={"model": clf.model, "threshold": 0.0}, use_overrides=False)
    assert not off.predict_text("Genius plan, said no one ever.").source.startswith("override")


def test_model_prediction_and_probs(clf):
    r = clf.predict_text("i will kill you")
    assert isinstance(r, IntentResult)
    assert r.intent == "threatening" and r.source == "model"
    assert abs(sum(r.probs.values()) - 1.0) < 1e-6
    assert 0.0 <= r.confidence <= 1.0


def test_low_confidence_fallback(clf):
    strict = IntentClassifier(bundle={"model": clf.model, "threshold": 1.01})
    r = strict.predict_text("i will kill you")
    assert r.intent == cfg.FALLBACK_INTENT and r.source == "fallback:low_conf"
    loose = IntentClassifier(bundle={"model": clf.model, "threshold": 1.01}, use_fallback=False)
    assert loose.predict_text("i will kill you").source == "model"


def test_no_vocab_fallback(clf):
    r = clf.predict_text("zzzzqqq xxyyzz")
    assert r.source == "fallback:no_vocab" and r.intent == cfg.FALLBACK_INTENT


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        IntentClassifier(path=tmp_path / "nope.joblib")


def test_all_model_kinds_fit_and_predict():
    X = [preprocess(t).model_text for t, _ in _TRAIN]
    y = [i for _, i in _TRAIN]
    for kind, param in (("nb", 0.5), ("lr", 10.0), ("svm", 1.0)):
        m = make_pipeline(kind, param).fit(X, y)
        assert m.predict(["i will kill you"])[0] == "threatening"


def test_saved_model_loads_if_present():
    if not cfg.INTENT_MODEL_FILE.exists():
        pytest.skip("intent model not trained yet")
    r = IntentClassifier().predict_text("What is Uroboros?")
    assert r.intent in cfg.INTENTS