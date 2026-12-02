"""Check the Part 40 tables against the database.

Regenerated from the same SQL and formatting as the doc; must appear verbatim.

python harness/cx_ppl4_check.py
"""

from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC40 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART40_2026.md"

DRAWS = 10
NEW = ("axis1_pos", "axis3_neg", "axis3_pos")
ALL7 = ("axis0_neg", "axis1_neg", "axis1_pos", "axis3_neg", "axis3_pos",
        "axis2_neg", "axis2_pos")


def ppl(con, table, cond, extra=""):
    return math.exp(con.execute(f"select sum(nll)/sum(ntok) from {table} where cond=? " + extra,
                                (cond,)).fetchone()[0])


def table_of(pole):
    return "ppl_wiki3" if pole in NEW else "ppl_wiki2"


def layer_stats(con, pole):
    axis, side = pole.split("_")[0][4:], pole.split("_")[1]
    tab = "ppl_wiki3" if pole in NEW else "ppl_wiki2"
    ps = [ppl(con, tab, f"offband_{axis}{side}", f"and draw={i}") for i in range(1, DRAWS + 1)]
    m = sum(ps) / len(ps)
    sd = (sum((x - m) ** 2 for x in ps) / len(ps)) ** 0.5
    return m, sd, sd / len(ps) ** 0.5


def check(con):
    b = ppl(con, "ppl_wiki3", "base")
    blocks = []

    rows = []
    for pole in NEW:
        p = ppl(con, "ppl_wiki3", f"{pole}_f2")
        m, sd, se = layer_stats(con, pole)
        rows.append(f"| {pole} | {p:.4f} | {100*(p/b-1):+.2f}% | {m:.4f} ± {sd:.4f} | "
                    f"{100*(m/b-1):+.2f}% | {p-m:+.4f} | {(p-m)/se:+.1f} |")
    blocks.append(("new poles", "\n".join(rows)))

    rows = []
    for pole in ALL7:
        tab = table_of(pole)
        p = ppl(con, tab, f"{pole}_f2")
        m, _, se = layer_stats(con, pole)
        rows.append(f"| {pole} | {p:.4f} | {p-m:+.4f} | {(p-m)/se:+.1f} |")
    blocks.append(("all seven", "\n".join(rows)))

    rows = []
    for pole in NEW:
        axis, side = pole.split("_")[0][4:], pole.split("_")[1]
        q = ppl(con, "ppl_wiki3", f"{pole}_f2")
        p = ppl(con, "ppl_wiki3", f"signflip_{axis}{side}")
        rows.append(f"| {pole} | {q:.4f} | {p:.4f} | {100*(p/b-1):+.2f}% |")
    blocks.append(("sign flip", "\n".join(rows)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    text = DOC40.read_text(encoding="utf-8")
    bad = 0
    blocks = check(con)
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC40.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC40.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
