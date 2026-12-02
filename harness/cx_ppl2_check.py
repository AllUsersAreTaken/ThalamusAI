"""Check the Part 38 tables against the database.

Regenerated from the same SQL and formatting as the doc; must appear verbatim.

python harness/cx_ppl2_check.py
"""

from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC38 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART38_2026.md"

# Fixed so a later pole cannot silently change which rows this checker rebuilds.
CONDS38 = ("base", "axis0_neg_f1", "axis1_neg_f1", "axis2_neg_f1", "axis2_pos_f1",
           "axis0_neg_f2", "axis1_neg_f2", "axis2_neg_f2", "axis2_pos_f2",
           "random_f2_1", "random_f2_2", "random_f2_3")
POLE_ORDER = ("axis2_pos", "axis2_neg", "axis1_neg", "axis0_neg")


def ppl(con, cond):
    return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki where cond=?",
                                (cond,)).fetchone()[0])


def check(con):
    b = ppl(con, "base")
    rnd = [ppl(con, c) for c in CONDS38 if c.startswith("random")]
    rm = sum(rnd) / len(rnd)
    rsd = (sum((x - rm) ** 2 for x in rnd) / len(rnd)) ** 0.5

    blocks = []
    rows = [f"| base | {b:.4f} | +0.0000 | +0.00% | -- |"]
    for pole in POLE_ORDER:
        p = ppl(con, f"{pole}_f2")
        rows.append(f"| {pole} | {p:.4f} | {p-b:+.4f} | {100*(p/b-1):+.2f}% | "
                    f"{(p-rm)/(rsd+1e-12):+.2f} |")
    rows.append(f"| random 24 heads x2 (3 draws) | {rm:.4f} | {rm-b:+.4f} | "
                f"{100*(rm/b-1):+.2f}% | -- |")
    blocks.append(("poles", "\n".join(rows)))

    rows = []
    for pole in ("axis0_neg", "axis1_neg", "axis2_neg", "axis2_pos"):
        p = ppl(con, f"{pole}_f1")
        same = "yes" if abs(p - b) < 1e-9 else "no"
        rows.append(f"| {pole} | {p:.4f} | {p-b:+.4f} | {same} |")
    blocks.append(("gates", "\n".join(rows)))

    rows = []
    for cond, label in (("base", "base"), ("axis0_neg_f2", "axis0_neg"),
                        ("axis1_neg_f2", "axis1_neg"), ("axis2_neg_f2", "axis2_neg"),
                        ("axis2_pos_f2", "axis2_pos"), ("random_f2_1", "random 1"),
                        ("random_f2_2", "random 2"), ("random_f2_3", "random 3")):
        cs = [math.exp(n / t) for n, t in con.execute(
            "select nll,ntok from ppl_wiki where cond=? order by chunk", (cond,))]
        m = sum(cs) / len(cs)
        sd = (sum((x - m) ** 2 for x in cs) / len(cs)) ** 0.5
        rows.append(f"| {label} | {min(cs):.2f} | {max(cs):.2f} | {sd:.3f} |")
    blocks.append(("spread", "\n".join(rows)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    text = DOC38.read_text(encoding="utf-8")
    bad = 0
    blocks = check(con)
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC38.name:46s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC38.name:46s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
