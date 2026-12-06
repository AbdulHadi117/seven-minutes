"""Sentiment (pos/neu/neg) and emotion tag per message (M3b).

Sentiment = tone of the message, independent of intent and of what helps the player.
VADER gives polarity on the raw text; lexicons, phrase rules and sarcasm patterns
decide the emotion tag and correct VADER where surface words mislead.
"""
from dataclasses import dataclass

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import settings as cfg
from nlp.lexicons import LEXICON, PHRASES, SARCASM
from nlp.preprocess import Preprocessed, preprocess

_vader = SentimentIntensityAnalyzer()
_PRIORITY = ["anger", "mockery", "fear", "admiration", "joy"]


@dataclass(frozen=True)
class SentimentResult:
    sentiment: str
    compound: float
    emotion: str
    emotion_scores: dict
    sarcasm: bool


def _norm(raw) -> str:
    return (raw or "")[:cfg.MAX_INPUT_CHARS].lower().replace("\u2019", "'")


def _emotion_scores(pre: Preprocessed):
    counts = {e: 0 for e in LEXICON}
    parts = pre.model_text.split()
    for i, tok in enumerate(parts):
        if tok.startswith("not_"):
            continue
        negated = i + 1 < len(parts) and parts[i + 1] == "not_" + tok
        for emo, words in LEXICON.items():
            if tok in words:
                if not negated:
                    counts[emo] += 1
                elif emo == "admiration":
                    counts["mockery"] += 1      # "not smart" is mockery, not praise
                break
    low = _norm(pre.raw)
    for emo, pats in PHRASES.items():
        counts[emo] += sum(1 for p in pats if p.search(low))
    sarcasm = any(p.search(low) for p in SARCASM)
    if sarcasm:
        counts["mockery"] += 2
        counts["admiration"] = 0
        counts["joy"] = 0
    scores = {e: min(1.0, c * cfg.EMOTION_COUNT_WEIGHT) for e, c in counts.items()}
    return scores, sarcasm


def analyze_sentiment(pre: Preprocessed, *, pos=None, neg=None, min_score=None) -> SentimentResult:
    pos = cfg.VADER_POS if pos is None else pos
    neg = cfg.VADER_NEG if neg is None else neg
    min_score = cfg.EMOTION_MIN_SCORE if min_score is None else min_score
    zero = {e: 0.0 for e in LEXICON}
    if pre.is_empty or pre.is_symbol_only:
        return SentimentResult("neutral", 0.0, "neutral", zero, False)

    c = float(_vader.polarity_scores(pre.raw[:cfg.MAX_INPUT_CHARS])["compound"])
    scores, sarcasm = _emotion_scores(pre)
    top = max(_PRIORITY, key=lambda e: (scores[e], -_PRIORITY.index(e)))
    emotion = top if scores[top] >= min_score else "neutral"

    if sarcasm or emotion in ("anger", "mockery", "fear"):
        sentiment = "negative"
    elif emotion in ("joy", "admiration"):
        sentiment = "negative" if c <= cfg.VADER_CONFLICT_NEG else "positive"
    else:
        sentiment = "positive" if c >= pos else "negative" if c <= neg else "neutral"
    return SentimentResult(sentiment, round(c, 4), emotion, scores, sarcasm)


def analyze_text(text, **kw) -> SentimentResult:
    return analyze_sentiment(preprocess(text), **kw)