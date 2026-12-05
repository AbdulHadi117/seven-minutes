"""Writes the class-balance plot and data report for M1."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import settings as cfg
from training.clean_data import dedupe_key


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def plot_balance(counts):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(x=counts.index, y=counts.values, color="#4C72B0", ax=ax)
    ax.axhline(cfg.MIN_PER_INTENT, color="red", linestyle="--", linewidth=1,
               label=f"minimum ({cfg.MIN_PER_INTENT})")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, str(v), ha="center", fontsize=9)
    ax.set_xlabel("Intent")
    ax.set_ylabel("Training sentences")
    ax.set_title("Class balance (train.csv)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(cfg.BALANCE_PLOT_FILE, dpi=150)
    plt.close(fig)


def main():
    if not cfg.TRAIN_FILE.exists():
        sys.exit(f"Missing {cfg.TRAIN_FILE}; run training.clean_data first.")
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cfg.TRAIN_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    counts = df["intent"].value_counts().reindex(cfg.INTENTS, fill_value=0)
    groups = df.groupby("intent")["group"].nunique().reindex(cfg.INTENTS, fill_value=0)
    chars = df["text"].str.len()
    words = df["text"].str.split().str.len()

    n_dups = int(df["text"].map(dedupe_key).duplicated().sum())
    mixed = df.groupby("group")["intent"].nunique()
    n_mixed = int((mixed > 1).sum())
    below = counts[counts < cfg.MIN_PER_INTENT]
    test_exists = cfg.LLM_TEST_FILE.exists()

    plot_balance(counts)

    lines = ["# Data report (M1)", ""]
    lines += [f"- Rows: {len(df)}", f"- Groups: {df['group'].nunique()}", ""]
    lines += ["## Class balance", ""]
    lines += [_table(["intent", "rows", "groups", "mean words", "max chars"],
                     [(i, counts[i], groups[i],
                       f"{words[df['intent'] == i].mean():.1f}" if counts[i] else "-",
                       int(chars[df['intent'] == i].max()) if counts[i] else "-")
                      for i in cfg.INTENTS]), ""]
    lines += [f"![class balance]({cfg.BALANCE_PLOT_FILE.name})", ""]
    lines += ["## Dropped during cleaning", ""]
    if cfg.DROPPED_FILE.exists():
        dr = pd.read_csv(cfg.DROPPED_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        by = dr["reason"].value_counts()
        lines += [_table(["reason", "rows"], list(by.items())) if len(by) else "None.", ""]
    else:
        lines += ["dropped.csv not found.", ""]
    lines += ["## M1 done checks", ""]
    lines += [_table(["check", "status"], [
        ("zero duplicates in train", "PASS" if n_dups == 0 else f"FAIL ({n_dups})"),
        ("groups single-intent", "PASS" if n_mixed == 0 else f"FAIL ({n_mixed})"),
        (f">= {cfg.MIN_PER_INTENT} per intent",
         "PASS" if below.empty else "FAIL (" + ", ".join(f"{k}={v}" for k, v in below.items()) + ")"),
        ("class balance plot", "PASS"),
        ("LLM-generated test set", "PRESENT" if test_exists else "MISSING"),
        ("train/test leakage", "run training.check_leakage" if test_exists
         else "NOT RUN (no test set)"),
    ]), ""]
    cfg.DATA_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {cfg.BALANCE_PLOT_FILE}\nWrote {cfg.DATA_REPORT_FILE}")


if __name__ == "__main__":
    main()