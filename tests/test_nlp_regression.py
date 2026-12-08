"""Structure checks always run. Hard flag checks need the models, so they skip when artifacts are missing."""
import pytest

from config import settings as cfg
from tests.regression_set import REGRESSION


def test_set_has_50_valid_rows():
    assert len(REGRESSION) == 50
    for text, intent, cat, flag in REGRESSION:
        assert intent is None or intent in cfg.INTENTS
        assert flag in (None, "empty", "gibberish", "symbol_only", "none")
        assert (intent is None) == (flag is not None)


@pytest.fixture(scope="module")
def pipe():
    try:
        from nlp.pipeline import NlpPipeline
        p = NlpPipeline()
        p.warmup()
        return p
    except FileNotFoundError:
        pytest.skip("model artifacts not found")


@pytest.mark.parametrize("text,intent,cat,flag", [r for r in REGRESSION if r[2] == "flags"])
def test_required_flags_fire(pipe, text, intent, cat, flag):
    pre = pipe.analyze(text).pre
    assert {"empty": pre.is_empty, "gibberish": pre.is_gibberish, "symbol_only": pre.is_symbol_only}[flag]