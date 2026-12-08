"""Playtest log analysis. Run: python -m training.analyze_playtest"""
import math
import statistics as st
from collections import Counter, defaultdict

from config import settings as cfg
from training.playtest_io import load_sessions

REAL_ENDINGS = (cfg.ENDING_WIN, cfg.ENDING_ATTACK, cfg.ENDING_TIMEOUT)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(q * len(xs))) - 1)]


def had_prior_lore(turns):
    return any(t["debug"]["intent"] == "lore_question" and set(t["debug"]["entities"]) - cfg.GATE_ENTITIES
               and not t["debug"]["flags"].get("gibberish") for t in turns)


def analyze(sessions):
    used = [s for s in sessions if len(s["turns"]) >= cfg.PLAYTEST_MIN_TURNS]
    done = [s for s in used if s["ending"] in REAL_ENDINGS]
    L = ["# Playtest analysis", ""]
    L += [f"- Sessions logged: {len(sessions)}; with >= {cfg.PLAYTEST_MIN_TURNS} turns: {len(used)}; completed: {len(done)}",
          f"- Abandoned or too short (excluded from win rate): {len(sessions) - len(done)}", ""]

    ends = Counter(s["ending"] for s in done)
    wins = ends[cfg.ENDING_WIN]
    lo, hi = wilson(wins, len(done))
    wr = wins / len(done) if done else float("nan")
    rlo, rhi = cfg.PLAYTEST_WIN_RANGE
    L += ["## Endings (completed sessions)", "", "| ending | sessions | share |", "|---|---|---|"]
    for e in REAL_ENDINGS:
        L.append(f"| {e} | {ends[e]} | {ends[e] / len(done):.0%} |" if done else f"| {e} | 0 | - |")
    L += ["", f"- Win rate: {wr:.1%} (95% Wilson interval {lo:.0%}-{hi:.0%}, n={len(done)})",
          f"- Tuning guide range {rlo:.0%}-{rhi:.0%}: " + ("inside" if rlo <= wr <= rhi else "outside") +
          ". Descriptive only; with this sample the interval is wide.", ""]

    tags = sorted({s["tag"] for s in done})
    if len(tags) > 1:
        L += ["## Win rate by tester tag", "", "| tag | completed | wins | win rate |", "|---|---|---|---|"]
        for tg in tags:
            g = [s for s in done if s["tag"] == tg]
            w = sum(s["ending"] == cfg.ENDING_WIN for s in g)
            L.append(f"| {tg or '(none)'} | {len(g)} | {w} | {w / len(g):.0%} |")
        L.append("")

    if done:
        turns = [len(s["turns"]) for s in done]
        dur = [(s["end"] or {}).get("time", s["turns"][-1]["t"]) for s in done]
        L += ["## Session shape", "",
              f"- Messages per game: median {st.median(turns):.0f}, min {min(turns)}, max {max(turns)}",
              f"- Game length (s): median {st.median(dur):.0f}"]
        for e in REAL_ENDINGS:
            t = [(x["end"] or {}).get("time", x["turns"][-1]["t"]) for x in done if x["ending"] == e]
            if t:
                L.append(f"- {e}: median end time {st.median(t):.0f}s")
        peaks = [max(t["ego"] for t in s["turns"]) for s in done]
        reached = [s for s in done if max(t["ego"] for t in s["turns"]) >= cfg.EGO_WIN]
        L += [f"- Peak Ego: median {st.median(peaks):.0f}; sessions that reached Ego >= {cfg.EGO_WIN:.0f}: {len(reached)}",
              f"- Of those, ended in a win: {sum(s['ending'] == cfg.ENDING_WIN for s in reached)}",
              f"- Sessions with a prior lore question: {sum(had_prior_lore(s['turns']) for s in done)}"]
        gate = Counter()
        for s in done:
            for t in s["turns"]:
                for g in ("gate_prior", "gate_ego"):
                    if g in t["tags"]:
                        gate[g] += 1
        L += [f"- Gate failures (code question too early): gate_prior {gate['gate_prior']}, gate_ego {gate['gate_ego']}", ""]

    turns_all = [t for s in used for t in s["turns"]]
    if turns_all:
        intents = Counter(t["debug"]["intent"] for t in turns_all)
        conf = [t["debug"]["intent_conf"] for t in turns_all]
        L += ["## Message mix and model confidence", "", "| intent (predicted) | messages | share |", "|---|---|---|"]
        for k, v in intents.most_common():
            L.append(f"| {k} | {v} | {v / len(turns_all):.0%} |")
        fl = Counter(k for t in turns_all for k, v in t["debug"]["flags"].items() if v)
        L += ["", f"- Messages: {len(turns_all)}; mean intent confidence {st.mean(conf):.2f}; below 0.5: "
              f"{sum(c < 0.5 for c in conf) / len(conf):.0%}",
              f"- Flags: {dict(fl) or 'none'}",
              f"- Tags fired: {dict(Counter(g for t in turns_all for g in t['tags']).most_common())}", ""]
        pl, eg, n = defaultdict(float), defaultdict(float), Counter()
        for t in turns_all:
            i = t["debug"]["intent"]
            pl[i] += t["d_patience"]
            eg[i] += t["d_ego"]
            n[i] += 1
        L += ["## Mean effect per message by intent (tuning aid)", "",
              "| intent | n | mean d_patience | mean d_ego |", "|---|---|---|---|"]
        for i in cfg.INTENTS:
            if n[i]:
                L.append(f"| {i} | {n[i]} | {pl[i] / n[i]:+.2f} | {eg[i] / n[i]:+.2f} |")
        nlp = [t["debug"]["latency_ms"] for t in turns_all]
        rep = [t["reply_ms"] for t in turns_all]
        L += ["", "## Latency", "",
              f"- NLP: p50 {pct(nlp, .5):.1f} ms, p95 {pct(nlp, .95):.1f} ms, max {max(nlp):.1f} ms (target < {cfg.MAX_INFERENCE_MS} ms): "
              + ("PASS" if pct(nlp, .95) < cfg.MAX_INFERENCE_MS else "FAIL"),
              f"- Reply (analyze + engine + dialogue): p95 {pct(rep, .95):.1f} ms, max {max(rep):.1f} ms (target < 1000 ms): "
              + ("PASS" if max(rep) < 1000 else "FAIL")]
    return "\n".join(L) + "\n"


def main():
    text = analyze(load_sessions())
    cfg.PLAYTEST_ANALYSIS_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg.PLAYTEST_ANALYSIS_FILE.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {cfg.PLAYTEST_ANALYSIS_FILE}")


if __name__ == "__main__":
    main()