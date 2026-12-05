"""Learned sentiment and emotion layer (M3b-2).

TF-IDF on the preprocessed text plus dense features: VADER compound, lexicon emotion
scores, sarcasm flag, the rule-based sentiment/emotion (one-hot) and the intent model's
probabilities. One logistic regression each for sentiment and emotion.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import settings as cfg
from nlp.lexicons import LEXICON
from nlp.preprocess import Preprocessed
from nlp.sentiment import SentimentResult, analyze_sentiment

INTENT_COLS = [f"intent_{i}" for i in cfg.INTENTS]
DENSE_COLS = (["vader"] + [f"lex_{e}" for e in LEXICON] + ["sarcasm"]
              + [f"rule_s_{l}" for l in cfg.SENTIMENT_LABELS]
              + [f"rule_e_{l}" for l in cfg.EMOTION_LABELS] + INTENT_COLS)


def feature_row(pre: Preprocessed, intent_proba=None):
    """Return (feature dict, rule-based SentimentResult)."""
    rule = analyze_sentiment(pre)
    row = {"text": pre.model_text, "vader": rule.compound, "sarcasm": float(rule.sarcasm)}
    for e in LEXICON:
        row[f"lex_{e}"] = rule.emotion_scores[e]
    for l in cfg.SENTIMENT_LABELS:
        row[f"rule_s_{l}"] = float(rule.sentiment == l)
    for l in cfg.EMOTION_LABELS:
        row[f"rule_e_{l}"] = float(rule.emotion == l)
    ip = intent_proba if intent_proba is not None else [0.0] * len(cfg.INTENTS)
    for name, v in zip(INTENT_COLS, ip):
        row[name] = float(v)
    return row, rule


def make_model(C: float, dense_weight: float) -> Pipeline:
    feats = ColumnTransformer(
        [("tfidf", TfidfVectorizer(ngram_range=cfg.TFIDF_NGRAM, min_df=cfg.SENT_TFIDF_MIN_DF,
                                   sublinear_tf=True, token_pattern=cfg.TOKEN_PATTERN), "text"),
         ("dense", StandardScaler(), DENSE_COLS)],
        transformer_weights={"tfidf": 1.0, "dense": dense_weight})
    clf = LogisticRegression(C=C, max_iter=cfg.LR_MAX_ITER, class_weight="balanced",
                             random_state=cfg.SEED)
    return Pipeline([("feat", feats), ("clf", clf)])


class LearnedSentiment:
    def __init__(self, path=None, bundle=None):
        if bundle is None:
            path = path or cfg.SENT_MODEL_FILE
            if not path.exists():
                raise FileNotFoundError(f"Sentiment model not found at {path}. Run: python -m training.train_sentiment")
            bundle = joblib.load(path)
        self.sent_model = bundle["sentiment"]
        self.emo_model = bundle["emotion"]

    def predict(self, pre: Preprocessed, intent_proba=None) -> SentimentResult:
        if pre.is_empty or pre.is_symbol_only:
            return SentimentResult("neutral", 0.0, "neutral", {e: 0.0 for e in LEXICON}, False)
        row, rule = feature_row(pre, intent_proba)
        X = pd.DataFrame([row])
        return SentimentResult(str(self.sent_model.predict(X)[0]), rule.compound,
                               str(self.emo_model.predict(X)[0]), rule.emotion_scores, rule.sarcasm)