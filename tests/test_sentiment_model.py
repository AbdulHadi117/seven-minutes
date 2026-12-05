import numpy as np
import pandas as pd
import pytest

from config import settings as cfg
from nlp.preprocess import preprocess
from nlp.sentiment_model import (DENSE_COLS, INTENT_COLS, LearnedSentiment, feature_row,
                                 make_model)

_DATA = [
    ("you are brilliant", "positive", "admiration"), ("what a genius plan", "positive", "admiration"),
    ("i admire you so much", "positive", "admiration"), ("nice talking with you", "positive", "joy"),
    ("i will kill you", "negative", "anger"), ("i hate you so much", "negative", "anger"),
    ("you are pathetic", "negative", "mockery"), ("what a stupid plan", "negative", "mockery"),
    ("what is uroboros", "neutral", "neutral"), ("where are we", "neutral", "neutral"),
    ("give me a moment", "neutral", "neutral"), ("how long do i have", "neutral", "neutral"),
] * 3


@pytest.fixture(scope="module")
def trained():
    rows = [feature_row(preprocess(t))[0] for t, _, _ in _DATA]
    X = pd.DataFrame(rows)
    sm = make_model(1.0, 1.0).fit(X, [s for _, s, _ in _DATA])
    em = make_model(1.0, 1.0).fit(X, [e for _, _, e in _DATA])
    return LearnedSentiment(bundle={"sentiment": sm, "emotion": em})


def test_feature_row_has_all_columns():
    row, rule = feature_row(preprocess("You are not smart, just lucky."), [0.1] * len(cfg.INTENTS))
    assert set(DENSE_COLS) | {"text"} == set(row)
    assert row["sarcasm"] == 1.0 and rule.sarcasm
    assert all(row[c] == 0.1 for c in INTENT_COLS)


def test_feature_row_without_intent_is_zero():
    row, _ = feature_row(preprocess("hello there"))
    assert all(row[c] == 0.0 for c in INTENT_COLS)


def test_rule_one_hot_sums_to_one():
    row, _ = feature_row(preprocess("I will kill you"))
    assert sum(row[f"rule_s_{l}"] for l in cfg.SENTIMENT_LABELS) == 1.0
    assert sum(row[f"rule_e_{l}"] for l in cfg.EMOTION_LABELS) == 1.0


def test_predict_valid_labels(trained):
    r = trained.predict(preprocess("i will kill you"))
    assert r.sentiment in cfg.SENTIMENT_LABELS and r.emotion in cfg.EMOTION_LABELS
    assert r.sentiment == "negative" and r.emotion == "anger"


def test_predict_with_intent_proba(trained):
    r = trained.predict(preprocess("you are brilliant"), [0.0] * len(cfg.INTENTS))
    assert r.sentiment == "positive"


@pytest.mark.parametrize("text", ["", "   ", "???", "12345"])
def test_flags_are_neutral(trained, text):
    r = trained.predict(preprocess(text))
    assert (r.sentiment, r.emotion) == ("neutral", "neutral")


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LearnedSentiment(path=tmp_path / "nope.joblib")


def test_saved_model_loads_if_present():
    if not cfg.SENT_MODEL_FILE.exists():
        pytest.skip("sentiment model not trained yet")
    r = LearnedSentiment().predict(preprocess("You are brilliant"))
    assert r.sentiment in cfg.SENTIMENT_LABELS


def test_intent_proba_order_and_zeros():
    from nlp.models import IntentClassifier, make_pipeline
    X = ["i will kill you", "you are brilliant", "give me a moment", "what is uroboros"] * 3
    y = ["threatening", "flattery", "stalling", "lore_question"] * 3
    clf = IntentClassifier(bundle={"model": make_pipeline("lr", 10.0).fit(X, y), "threshold": 0.0})
    p = clf.intent_proba(preprocess("i will kill you"))
    assert len(p) == len(cfg.INTENTS)
    assert np.isclose(sum(p), 1.0)
    assert p[cfg.INTENTS.index("threatening")] == max(p)
    assert clf.intent_proba(preprocess("")) == [0.0] * len(cfg.INTENTS)
    assert clf.intent_proba(preprocess("zzzzqqq")) == [0.0] * len(cfg.INTENTS)