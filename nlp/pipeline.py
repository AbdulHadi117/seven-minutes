"""One-call NLP pipeline: preprocess -> intent -> sentiment/emotion -> entities."""
import time
from dataclasses import dataclass

from nlp.entities import EntityMatcher, EntityResult
from nlp.models import IntentClassifier, IntentResult
from nlp.preprocess import Preprocessed, preprocess
from nlp.sentiment import SentimentResult
from nlp.sentiment_model import LearnedSentiment


@dataclass(frozen=True)
class Analysis:
    pre: Preprocessed
    intent: IntentResult
    sentiment: SentimentResult
    entities: EntityResult
    latency_ms: float

    def debug(self) -> dict:
        """Flat dict for the debug panel."""
        return {
            "text": self.pre.raw, "clean": self.pre.clean,
            "flags": {"empty": self.pre.is_empty, "symbol_only": self.pre.is_symbol_only,
                      "gibberish": self.pre.is_gibberish, "truncated": self.pre.truncated},
            "intent": self.intent.intent, "intent_conf": round(self.intent.confidence, 3),
            "intent_source": self.intent.source,
            "sentiment": self.sentiment.sentiment, "emotion": self.sentiment.emotion,
            "compound": self.sentiment.compound, "sarcasm": self.sentiment.sarcasm,
            "entities": list(self.entities.keys), "latency_ms": round(self.latency_ms, 1),
        }


class NlpPipeline:
    def __init__(self, intent=None, sentiment=None, entities=None):
        self.intent = intent or IntentClassifier()
        self.sentiment = sentiment or LearnedSentiment()
        self.entities = entities or EntityMatcher()

    def warmup(self) -> None:
        """Load spaCy and touch every model once so the first player message is not slow."""
        self.analyze("warm up")

    def analyze(self, text) -> Analysis:
        t0 = time.perf_counter()
        pre = preprocess(text)
        intent = self.intent.predict(pre)
        proba = self.intent.intent_proba(pre)
        sentiment = self.sentiment.predict(pre, proba)
        entities = self.entities.extract(pre.raw)
        return Analysis(pre, intent, sentiment, entities, (time.perf_counter() - t0) * 1000)