"""Check the three tables quoted in the Part 37 doc against the database.

Regenerated from the same SQL with the same formatting, and must appear verbatim.

python harness/cx_ppl_check.py
"""

from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC37 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART37_2026.md"


def ppl(con, cond):
    return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki where cond=?",
                                (cond,)).fetchone()[0])


# The conditions Part 37's doc quotes, fixed so adding poles for Part 38 cannot
# silently change which rows this checker regenerates.
CONDS37 = ("base", "axis0_neg_f1", "axis0_neg_f2", "axis2_neg_f2",
           "random_f2_1", "random_f2_2", "random_f2_3")


def check(con):
    conds = [r[0] for r in con.execute("select distinct cond from ppl_wiki")
             if r[0] in CONDS37]
    order = sorted(conds, key=lambda c: (c != "base", c.startswith("random"), c))
    b = ppl(con, "base")
    label = {"base": "base", "axis0_neg_f1": "axis0_neg f1.0",
             "axis0_neg_f2": "axis0_neg", "axis2_neg_f2": "axis2_neg",
             "random_f2_1": "random 1", "random_f2_2": "random 2",
             "random_f2_3": "random 3"}
    blocks = []

    rows = []
    for c in order:
        f = con.execute("select factor from ppl_wiki where cond=? limit 1", (c,)).fetchone()[0]
        p = ppl(con, c)
        rows.append(f"| {label[c]} | {f:.1f} | {p:.4f} | {p-b:+.4f} | {100*(p/b-1):+.2f}% |")
    blocks.append(("perplexity", "\n".join(rows)))

    rnd = [ppl(con, c) for c in order if c.startswith("random")]
    rm = sum(rnd) / len(rnd)
    rsd = (sum((x - rm) ** 2 for x in rnd) / len(rnd)) ** 0.5
    out = [f"| random 24 heads x2 (3 draws) | {rm:.4f} | {rm-b:+.4f} | {100*(rm/b-1):+.2f}% | -- |"]
    for c in order:
        if c == "base" or c.startswith("random"):
            continue
        if con.execute("select factor from ppl_wiki where cond=? limit 1", (c,)).fetchone()[0] <= 1.0:
            continue    # f = 1.0 is the sanity gate, not a control
        p = ppl(con, c)
        pole = {"axis0_neg_f2": "axis0 negative pole",
                "axis2_neg_f2": "axis2 negative pole"}[c]
        out.append(f"| {pole} | {p:.4f} | {p-b:+.4f} | {100*(p/b-1):+.2f}% | "
                   f"{(p-rm)/(rsd+1e-12):+.2f} |")
    blocks.append(("controls", "\n".join(out)))

    rows = []
    for c in order:
        cs = [math.exp(n / t) for n, t in con.execute(
            "select nll,ntok from ppl_wiki where cond=? order by chunk", (c,))]
        m = sum(cs) / len(cs)
        sd = (sum((x - m) ** 2 for x in cs) / len(cs)) ** 0.5
        rows.append(f"| {label[c]} | {min(cs):.2f} | {max(cs):.2f} | {sd:.3f} |")
    blocks.append(("spread", "\n".join(rows)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    text = DOC37.read_text(encoding="utf-8")
    blocks = check(con)
    bad = 0
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC37.name:46s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC37.name:46s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
