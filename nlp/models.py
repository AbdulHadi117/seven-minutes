"""Intent models and the hybrid classifier (M3a).

Hybrid = flag handling -> keyword overrides -> ML model -> low-confidence fallback.
"""
import re
from dataclasses import dataclass

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import settings as cfg
from nlp.preprocess import Preprocessed, preprocess


def make_pipeline(kind: str, param: float) -> Pipeline:
    vec = TfidfVectorizer(ngram_range=cfg.TFIDF_NGRAM, min_df=cfg.TFIDF_MIN_DF,
                          sublinear_tf=True, token_pattern=cfg.TOKEN_PATTERN)
    if kind == "nb":
        clf = MultinomialNB(alpha=param)
    elif kind == "lr":
        clf = LogisticRegression(C=param, max_iter=cfg.LR_MAX_ITER,
                                 class_weight="balanced", random_state=cfg.SEED)
    elif kind == "svm":
        clf = CalibratedClassifierCV(
            LinearSVC(C=param, class_weight="balanced", random_state=cfg.SEED),
            cv=cfg.SVM_CALIBRATION_CV, method="sigmoid")
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    return Pipeline([("tfidf", vec), ("clf", clf)])


def _norm(raw) -> str:
    return (raw or "")[:cfg.MAX_INPUT_CHARS].lower().replace("\u2019", "'")


# Rung 2 of the ladder: broad keyword rules, first match wins, default "other".
KEYWORD_RULES = [
    ("lore_question", r"^(what|who|why|how|where|when|which|tell me|explain)\b.*\b(uroboros|virus|spencer|chris|umbrella|jill|excella|plan|plagas|progenitor|mansion|raccoon|tricell|codes?|launch|bsaa|ada|birkin|stars|africa)\b"),
    ("insult", r"\b(pathetic|coward|idiot|stupid|worthless|moron|clown|disgrace|loser|scum|monster|freak|garbage|lunatic|failure)\b|\bsaid no one\b|\bshut up\b|\bgo to hell\b"),
    ("threatening", r"\b(i will|i'll|i'm going to|i am going to|gonna)\b.*\b(kill|destroy|hunt|end|hurt|break|burn|crush|find you|bullet)\b|\byou('re| are) (a )?dead\b|\bwill pay\b"),
    ("begging", r"\b(please|mercy|beg|begging|pleading|spare me|let me live)\b|\bdon't kill me\b"),
    ("negotiation", r"\b(deal|terms|your price|what do you want|what will it take|what would it take|trade|exchange|offer|in return|proposal|bargain)\b"),
    ("flattery", r"\b(brilliant|genius|admire|impressive|impressed|remarkable|flawless|masterful|extraordinary|incredible|amazing|superior|in awe|visionary)\b"),
    ("bluffing", r"\b(bsaa|reinforcements|backup|outside|surrounding|recording|broadcast|snipers?|on his way|on their way)\b|\bchris is\b"),
    ("stalling", r"\b(moment|second|minute|hold on|wait|pause|slow down|rest|let me think|give me time|catch my breath|hang on)\b"),
    ("small_talk", r"\b(how are you|nice to meet|nice talking|favou?rite|do you like|do you have any|good (morning|evening)|hello|hey)\b|^hi\b"),
]
_KEYWORD_COMPILED = [(i, re.compile(p)) for i, p in KEYWORD_RULES]


def keyword_intent(raw) -> str:
    t = _norm(raw)
    for intent, pat in _KEYWORD_COMPILED:
        if pat.search(t):
            return intent
    return cfg.FALLBACK_INTENT


# Narrow, high-precision overrides for the failures listed in the hand-off
# (sarcasm, negated praise, "what do you want" read as lore).
OVERRIDE_RULES = [
    ("sarcasm_said_no_one", "insult",
     r"\b(said|says) no ?(one|body)( ever)?\b"),
    ("negated_praise_just", "insult",
     r"\bnot (that |very |so |really )?(smart|clever|intelligent|brilliant|a genius|a god|powerful|special|great|superior)\b[^.?!;]*?,?\s*\b(just|only|merely)\b"),
    ("what_do_you_want", "negotiation",
     r"^\s*(so,? )?what do you want( from me)?\s*[?.!]*\s*$"),
    ("what_will_it_take", "negotiation",
     r"\bwhat (will|would|does|do) it take\b|\bwhat('s| is) your (price|ask|offer)\b|\bname your (price|terms)\b"),
]
_OVERRIDE_COMPILED = [(n, i, re.compile(p)) for n, i, p in OVERRIDE_RULES]


def override_intent(raw):
    """Return (rule_name, intent) for the first matching override, else None."""
    t = _norm(raw)
    for name, intent, pat in _OVERRIDE_COMPILED:
        if pat.search(t):
            return name, intent
    return None


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float
    source: str      # model | override:<rule> | fallback:low_conf | fallback:no_vocab | flag:empty | flag:symbol
    probs: dict


class IntentClassifier:
    def __init__(self, path=None, use_overrides=True, use_fallback=True, bundle=None):
        if bundle is None:
            path = path or cfg.INTENT_MODEL_FILE
            if not path.exists():
                raise FileNotFoundError(f"Intent model not found at {path}. Run: python -m training.train")
            bundle = joblib.load(path)
        self.model = bundle["model"]
        self.threshold = float(bundle.get("threshold", 0.0))
        self.use_overrides = use_overrides
        self.use_fallback = use_fallback
        self._vec = self.model.named_steps["tfidf"]

    def predict(self, pre: Preprocessed) -> IntentResult:
        if pre.is_empty:
            return IntentResult(cfg.FALLBACK_INTENT, 1.0, "flag:empty", {})
        if pre.is_symbol_only:
            return IntentResult(cfg.FALLBACK_INTENT, 1.0, "flag:symbol", {})
        if self.use_overrides:
            hit = override_intent(pre.raw)
            if hit:
                return IntentResult(hit[1], 1.0, f"override:{hit[0]}", {})
        if self._vec.transform([pre.model_text]).nnz == 0:
            return IntentResult(cfg.FALLBACK_INTENT, 0.0, "fallback:no_vocab", {})
        p = self.model.predict_proba([pre.model_text])[0]
        probs = {str(c): float(v) for c, v in zip(self.model.classes_, p)}
        intent = max(probs, key=probs.get)
        conf = probs[intent]
        if self.use_fallback and conf < self.threshold:
            return IntentResult(cfg.FALLBACK_INTENT, conf, "fallback:low_conf", probs)
        return IntentResult(intent, conf, "model", probs)

    def predict_text(self, text) -> IntentResult:
        return self.predict(preprocess(text))

    def intent_proba(self, pre: Preprocessed) -> list:
        """Model probabilities in cfg.INTENTS order; zeros when there is nothing to score."""
        zero = [0.0] * len(cfg.INTENTS)
        if pre.is_empty or pre.is_symbol_only:
            return zero
        if self._vec.transform([pre.model_text]).nnz == 0:
            return zero
        p = self.model.predict_proba([pre.model_text])[0]
        d = dict(zip(self.model.classes_, p))
        return [float(d.get(i, 0.0)) for i in cfg.INTENTS]