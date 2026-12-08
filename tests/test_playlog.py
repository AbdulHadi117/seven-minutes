import json

from engine.playlog import PlayLogger
from training.analyze_playtest import analyze, wilson
from training.export_playtest import build_rows
from training.playtest_io import load_sessions


def _turn(text, n, ending=None, flags=None):
    return {"turn": n, "t": n * 10.0, "phase": "toying", "d_patience": -1.0, "d_ego": 1.0, "patience": 90.0,
            "ego": 40.0, "tags": [], "reply": "r", "reply_kind": "reply", "reply_ms": 5.0, "ending": ending,
            "debug": {"text": text, "flags": flags or {}, "intent": "other", "intent_conf": 0.6,
                      "entities": [], "latency_ms": 4.0}}


def test_logger_writes_start_turns_end_and_anonymous(tmp_path):
    lg = PlayLogger("new", tmp_path)
    lg.new_session(7)
    for i in range(3):
        lg.turn(_turn(f"hello {i}", i + 1))
    lg.end({"ending": "lose_timeout", "time": 420, "turns": 3})
    lg.turn(_turn("after end", 4))          # ignored: no active session
    files = list(tmp_path.glob("*.jsonl"))
    assert len(files) == 1
    lines = [json.loads(l) for l in files[0].read_text(encoding="utf-8").splitlines()]
    assert [l["type"] for l in lines] == ["start", "turn", "turn", "turn", "end"]
    assert lines[0]["tag"] == "new" and len(lines[0]["session"]) == 8
    s = load_sessions(tmp_path)
    assert len(s) == 1 and s[0]["ending"] == "lose_timeout" and len(s[0]["turns"]) == 3


def test_new_session_closes_previous_as_abandoned(tmp_path):
    lg = PlayLogger("", tmp_path)
    lg.new_session(1); lg.turn(_turn("a b c", 1))
    lg.new_session(2); lg.turn(_turn("d e f", 1)); lg.end({"ending": "win_codes"})
    ends = sorted(s["ending"] for s in load_sessions(tmp_path))
    assert ends == ["abandoned", "win_codes"]


def test_unwritable_dir_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    lg = PlayLogger("", blocker / "sub")
    lg.new_session(1); lg.turn(_turn("x", 1)); lg.end({"ending": "win_codes"})


def test_export_skips_flagged_empty_and_duplicates(tmp_path):
    lg = PlayLogger("", tmp_path)
    lg.new_session(1)
    lg.turn(_turn("Who is Spencer", 1)); lg.turn(_turn("who is spencer", 2))
    lg.turn(_turn("asdfgh", 3, flags={"gibberish": True})); lg.turn(_turn("", 4, flags={"empty": True}))
    lg.end({"ending": "win_codes"})
    rows = build_rows(load_sessions(tmp_path))
    assert [r["text"] for r in rows] == ["Who is Spencer"]


def test_wilson_and_analysis_runs(tmp_path):
    lo, hi = wilson(3, 8)
    assert 0.13 < lo < 0.15 and 0.62 < hi < 0.70
    lg = PlayLogger("", tmp_path)
    lg.new_session(1)
    for i in range(3):
        lg.turn(_turn(f"m{i}", i + 1))
    lg.end({"ending": "win_codes", "time": 100})
    text = analyze(load_sessions(tmp_path))
    assert "Win rate: 100.0%" in text and "Latency" in text