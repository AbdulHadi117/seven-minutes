import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from ui.options import Options
from ui.widgets import TextInput, Typewriter, fmt_time, wrap_text


@pytest.fixture(scope="module")
def font():
    pygame.font.init()
    return pygame.font.Font(None, 24)


def test_fmt_time():
    assert fmt_time(420) == "7:00"
    assert fmt_time(59.2) == "1:00"
    assert fmt_time(0) == "0:00" and fmt_time(-3) == "0:00"


def test_wrap_respects_width_and_breaks_long_words(font):
    for l in wrap_text("word " * 40, font, 200):
        assert font.size(l)[0] <= 200
    parts = wrap_text("x" * 200, font, 100)
    assert all(font.size(p)[0] <= 100 for p in parts) and "".join(parts) == "x" * 200


def test_typewriter():
    t = Typewriter("abcdefghij", 10.0)
    t.update(0.5)
    assert t.visible == "abcde" and not t.done
    t.finish()
    assert t.done
    assert Typewriter("abc", 0.0).done


def _key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def test_text_input_limit_edit_submit():
    ti = TextInput(5)
    ti.handle(pygame.event.Event(pygame.TEXTINPUT, text="abcdefgh"))
    assert ti.text == "abcde"
    ti.handle(_key(pygame.K_BACKSPACE))
    assert ti.text == "abcd"
    assert ti.handle(_key(pygame.K_RETURN)) == "abcd" and ti.text == ""
    assert ti.handle(_key(pygame.K_RETURN)) == ""   # empty Enter is still a submission


def test_options_roundtrip_and_validation(tmp_path):
    p = tmp_path / "o.json"
    Options(0.3, "fast", False).save(p)
    o = Options.load(p)
    assert (o.volume, o.text_speed, o.debug_panel) == (0.3, "fast", False)
    p.write_text('{"volume": 5, "text_speed": "warp", "debug_panel": "yes"}', encoding="utf-8")
    o = Options.load(p)
    assert o.volume == 1.0 and o.text_speed == Options().text_speed and o.debug_panel == Options().debug_panel
    p.write_text("not json", encoding="utf-8")
    assert Options.load(p) == Options()