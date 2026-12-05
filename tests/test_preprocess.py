import time

import pytest

from config import settings as cfg
from nlp.preprocess import Preprocessed, preprocess


@pytest.mark.parametrize("text", ["", "   ", "\n\t", None])
def test_empty_input(text):
    p = preprocess(text)
    assert isinstance(p, Preprocessed)
    assert p.is_empty and not p.is_gibberish
    assert p.clean == "" and p.tokens == () and p.model_text == ""


@pytest.mark.parametrize("text", ["???", "...", "!!!???", "42", "3.14159", "--- ###", "$%^&*"])
def test_symbol_and_number_only(text):
    p = preprocess(text)
    assert not p.is_empty
    assert p.is_symbol_only and p.is_gibberish
    assert p.tokens == ()


@pytest.mark.parametrize("text", ["asdfghjkl", "jjjjjjjj kkkkkkk", "bnmvcxzlkj"])
def test_keyboard_mash_is_gibberish(text):
    p = preprocess(text)
    assert p.is_gibberish and not p.is_symbol_only


@pytest.mark.parametrize("text", ["hmm", "lol", "Please.", "pleaseeee", "What is Uroboros?", "Whatever."])
def test_real_input_not_gibberish(text):
    assert not preprocess(text).is_gibberish


def test_negation_scope_stops_at_clause_break():
    p = preprocess("You're not smart, just lucky.")
    assert "not_smart" in p.model_text.split()
    assert "not_lucky" not in p.model_text.split()


def test_negation_tags_after_negator():
    assert "not_help" in preprocess("I will not help you").model_text.split()
    assert "not_do" in preprocess("I can't do this").model_text.split()


def test_negation_window_limit():
    toks = preprocess("not one two three four five").model_text.split()
    tagged = [t for t in toks if t.startswith("not_")]
    assert len(tagged) == cfg.NEGATION_WINDOW


def test_no_negation_no_tags():
    assert "not_" not in preprocess("Your plan is brilliant.").model_text


def test_negator_kept_and_lemma_kept():
    p = preprocess("You are not smart")
    assert "not" in p.tokens and "smart" in p.tokens
    assert "not" in p.model_text.split() and "smart" in p.model_text.split()


def test_contractions_expand():
    assert preprocess("I won't talk").tokens[:3] == ("i", "will", "not")
    assert "not" in preprocess("You don't scare me").tokens


def test_curly_apostrophe_matches_straight():
    assert preprocess("You\u2019re not smart").model_text == preprocess("You're not smart").model_text


def test_case_insensitive():
    assert preprocess("NOT SMART").model_text == preprocess("not smart").model_text


def test_stopwords_kept():
    p = preprocess("What do you want from me?")
    for w in ("what", "do", "you", "from"):
        assert w in p.tokens
    assert "i" in p.tokens or "me" in p.tokens  # spaCy lemmatises "me" -> "i"; fallback keeps "me"


def test_long_input_truncated():
    p = preprocess("word " * 100)
    assert p.truncated
    assert len(p.raw) == 500
    assert len(p.tokens) <= cfg.MAX_INPUT_CHARS // 2


def test_exactly_max_not_truncated():
    assert not preprocess("a" * cfg.MAX_INPUT_CHARS).truncated


def test_huge_input_does_not_crash():
    p = preprocess("x y z " * 20000)
    assert p.truncated and not p.is_empty


def test_repeated_letters_collapse():
    assert preprocess("sooooo").tokens == ("soo",)


def test_url_removed():
    assert "http" not in preprocess("see https://evil.example/x now").model_text


def test_stars_abbreviation():
    assert any(t.startswith("star") for t in preprocess("S.T.A.R.S. is gone").tokens)


def test_non_string_input():
    assert preprocess(12345).is_symbol_only


def test_within_latency_budget():
    text = "I will tell the BSAA everything you said, you are not as clever as you think " * 3
    preprocess(text)  # warm-up (loads spaCy)
    t0 = time.perf_counter()
    for _ in range(20):
        preprocess(text[:cfg.MAX_INPUT_CHARS])
    per_call_ms = (time.perf_counter() - t0) / 20 * 1000
    assert per_call_ms < cfg.PREPROCESS_BUDGET_MS