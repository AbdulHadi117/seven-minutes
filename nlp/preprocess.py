"""Preprocessing for Seven Minutes (M2).

Flow: normalise -> truncate -> flags -> spaCy lemmas -> negation tagging.
No stop-word removal. Negation: after a negator, the next NEGATION_WINDOW words
(up to a clause break) also get a "not_<lemma>" token, kept alongside the lemma.
"""
import logging
import re
import unicodedata
from dataclasses import dataclass

from config import settings as cfg

log = logging.getLogger(__name__)

_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-",
})
_URL = re.compile(r"https?://\S+|www\.\S+")
_STARS = re.compile(r"\bs\.t\.a\.r\.s\.?")
_REPEAT = re.compile(r"([a-z])\1{%d,}" % cfg.MAX_REPEAT_CHARS)
_CONSONANT_RUN = re.compile(r"[^aeiouy]{%d,}" % cfg.GIBBERISH_CONSONANT_RUN)
_CONSONANT_REPEAT = re.compile(r"([b-df-hj-np-tv-xz])\1{%d,}" % (cfg.GIBBERISH_REPEAT_RUN - 1))
_WORDS = re.compile(r"[a-z]+")
_CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bshan't\b", "shall not"),
    (r"n't\b", " not"), (r"'re\b", " are"), (r"'ll\b", " will"), (r"'ve\b", " have"),
    (r"'m\b", " am"), (r"'d\b", " would"), (r"'s\b", ""),
]
_nlp = None
_fallback = False


@dataclass(frozen=True)
class Preprocessed:
    raw: str
    clean: str                 # lemmas joined by spaces
    tokens: tuple              # lemmas, no negation tags
    model_text: str            # lemmas plus not_ tags, fed to the vectoriser
    is_empty: bool
    is_symbol_only: bool       # no letters at all (punctuation, digits)
    is_gibberish: bool         # symbol_only or keyboard-mash heuristic
    truncated: bool


def _normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    return re.sub(r"\s+", " ", t).strip()


def _load():
    global _nlp, _fallback
    if _nlp is not None or _fallback:
        return
    try:
        import spacy
        _nlp = spacy.load(cfg.SPACY_MODEL, disable=["parser", "ner"])
    except Exception as exc:  # model or package missing
        log.warning("spaCy model unavailable (%s); using regex fallback, no lemmatisation.", exc)
        _fallback = True


def _items(text: str):
    """Yield ('w', lemma) for words and ('b', None) for clause-break punctuation."""
    _load()
    if _fallback:
        for pat, rep in _CONTRACTIONS:
            text = re.sub(pat, rep, text)
        for m in re.finditer(r"[a-z]+|[,.;:!?]", text):
            s = m.group()
            yield ("w", s) if s.isalpha() else ("b", None)
        return
    for tok in _nlp(text):
        lem = tok.lemma_.lower()
        if lem.isalpha():
            yield "w", lem
        elif tok.text in cfg.CLAUSE_BREAKS:
            yield "b", None


def _tag_negation(items):
    words, out, remaining = [], [], 0
    for kind, val in items:
        if kind == "b":
            remaining = 0
            continue
        words.append(val)
        out.append(val)
        if val in cfg.NEGATORS:
            remaining = cfg.NEGATION_WINDOW
        elif val in cfg.CLAUSE_BREAKS:
            remaining = 0
        elif remaining > 0:
            out.append(f"not_{val}")
            remaining -= 1
    return words, out


def _looks_gibberish(low: str) -> bool:
    words = _WORDS.findall(low)
    if not words:
        return False

    def bad(w):
        return ((len(w) >= cfg.GIBBERISH_MIN_LEN and not set(w) & set("aeiouy"))
                or bool(_CONSONANT_RUN.search(w))
                or bool(_CONSONANT_REPEAT.search(w)))

    return sum(bad(w) for w in words) / len(words) >= cfg.GIBBERISH_WORD_RATIO


def preprocess(text) -> Preprocessed:
    raw = "" if text is None else str(text)
    norm = _normalise(raw)
    if not norm:
        return Preprocessed(raw, "", (), "", True, False, False, False)
    truncated = len(norm) > cfg.MAX_INPUT_CHARS
    low = norm[:cfg.MAX_INPUT_CHARS].rstrip().lower()
    low = _STARS.sub(" stars ", _URL.sub(" ", low))

    symbol_only = not any(c.isalpha() for c in low)
    gibberish = symbol_only or _looks_gibberish(low)
    if symbol_only:
        return Preprocessed(raw, "", (), "", False, True, True, truncated)

    words, tagged = _tag_negation(_items(_REPEAT.sub(lambda m: m.group(1) * cfg.MAX_REPEAT_CHARS, low)))
    return Preprocessed(raw, " ".join(words), tuple(words), " ".join(tagged),
                        False, False, gibberish, truncated)


if __name__ == "__main__":
    for s in ["You're NOT smart, Wesker!!!", "I won't tell S.T.A.R.S. anything.", "   ", "!!!???", "asdfghjkl"]:
        print(repr(s), "->", preprocess(s))