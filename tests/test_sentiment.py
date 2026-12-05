import pytest

from config import settings as cfg
from nlp.preprocess import preprocess
from nlp.sentiment import SentimentResult, analyze_sentiment, analyze_text


@pytest.mark.parametrize("text,sent,emo", [
    ("You're not smart, just lucky.", "negative", "mockery"),
    ("Genius plan, said no one ever.", "negative", "mockery"),
    ("You are a brilliant man, Wesker.", "positive", "admiration"),
    ("I will kill you.", "negative", "anger"),
    ("Please, I'm so scared.", "negative", "fear"),
    ("You're a pathetic coward.", "negative", "mockery"),
])
def test_expected_labels(text, sent, emo):
    r = analyze_text(text)
    assert (r.sentiment, r.emotion) == (sent, emo)


@pytest.mark.parametrize("text", ["What is Uroboros?", "Give me a moment to think.", "Hello there."])
def test_neutral_text(text):
    r = analyze_text(text)
    assert r.emotion == "neutral"


def test_negated_fear_is_not_fear():
    assert analyze_text("I am not afraid of you").emotion != "fear"


def test_negated_praise_is_not_admiration():
    assert analyze_text("You are not brilliant").emotion != "admiration"


def test_sarcasm_flag():
    assert analyze_text("Genius plan, said no one ever.").sarcasm
    assert not analyze_text("Your plan is genius.").sarcasm


@pytest.mark.parametrize("text", ["", "   ", "???", None])
def test_empty_and_symbols_are_neutral(text):
    r = analyze_text(text)
    assert (r.sentiment, r.emotion, r.compound) == ("neutral", "neutral", 0.0)


def test_output_contract():
    r = analyze_text("I hate you")
    assert isinstance(r, SentimentResult)
    assert r.sentiment in cfg.SENTIMENT_LABELS and r.emotion in cfg.EMOTION_LABELS
    assert -1.0 <= r.compound <= 1.0
    assert all(0.0 <= v <= 1.0 for v in r.emotion_scores.values())


def test_min_score_override_forces_neutral():
    assert analyze_sentiment(preprocess("I will kill you"), min_score=5.0).emotion == "neutral"


def test_thresholds_change_neutral_band():
    p = preprocess("Hello there my friend")
    wide = analyze_sentiment(p, pos=0.9, neg=-0.9)
    assert wide.sentiment == "neutral"


def test_lexicon_labels_valid():
    from nlp.lexicons import LEXICON, PHRASES
    assert set(LEXICON) == set(PHRASES) == {"anger", "fear", "joy", "admiration", "mockery"}