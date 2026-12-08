"""Report on the 50-sentence NLP regression set (intent per category, flags). Not a gate.
Run: python -m training.eval_regression"""
from collections import defaultdict

from config import settings as cfg
from tests.regression_set import REGRESSION


def run(analyze):
    rows = []
    for text, intent, cat, flag in REGRESSION:
        a = analyze(text)
        pre = a.pre
        got = ("empty" if pre.is_empty else "symbol_only" if pre.is_symbol_only
            else "gibberish" if pre.is_gibberish else "none")
        has_neg = any(t.startswith("not_") for t in pre.model_text.split())
        rows.append({"text": text, "cat": cat, "exp": intent, "got": a.intent.intent, "conf": a.intent.confidence,
                     "src": a.intent.source, "exp_flag": flag, "got_flag": got, "neg_tag": has_neg})
    return rows


def render(rows):
    L = ["# NLP regression set (50 tricky sentences)", "", "## Intent accuracy by category", "",
         "| category | correct | total |", "|---|---|---|"]
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["exp"]:
            acc[r["cat"]][1] += 1
            acc[r["cat"]][0] += r["exp"] == r["got"]
    for c, (k, n) in acc.items():
        L.append(f"| {c} | {k} | {n} |")
    tot = [sum(v[0] for v in acc.values()), sum(v[1] for v in acc.values())]
    L += ["", f"- Overall intent: {tot[0]}/{tot[1]}", "- Expected labels are drafts written by the assistant; review them before trusting a number.", "",
          "## Intent misses", "", "| text | category | expected | got | conf | source |", "|---|---|---|---|---|---|"]
    L += [f"| {r['text']} | {r['cat']} | {r['exp']} | {r['got']} | {r['conf']:.2f} | {r['src']} |"
          for r in rows if r["exp"] and r["exp"] != r["got"]]
    L += ["", "## Flag checks", "", "| text | expected | got |", "|---|---|---|"]
    L += [f"| {r['text']!r} | {r['exp_flag']} | {r['got_flag']} |" for r in rows if r["exp_flag"] and r["exp_flag"] != r["got_flag"]]
    L += ["", "## Negation tagging (informational)", ""]
    L += [f"- {r['text']!r}: not_ token {'present' if r['neg_tag'] else 'absent'}" for r in rows if r["cat"] == "negation"]
    ov = [r for r in rows if str(r["src"]).startswith("override")]
    L += ["", f"## Overrides that fired on this set: {len(ov)}", ""]
    L += [f"- {r['text']!r} -> {r['got']} via {r['src']} (expected {r['exp']})" for r in ov]
    return "\n".join(L) + "\n"


def main():
    from nlp.pipeline import NlpPipeline
    pipe = NlpPipeline()
    pipe.warmup()
    text = render(run(pipe.analyze))
    cfg.REGRESSION_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg.REGRESSION_REPORT_FILE.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {cfg.REGRESSION_REPORT_FILE}")


if __name__ == "__main__":
    main()