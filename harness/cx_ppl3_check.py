"""Check the Part 39 tables against the database.

Regenerated from the same SQL and formatting as the doc; must appear verbatim.

python harness/cx_ppl3_check.py
"""

from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC39 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART39_2026.md"

POLE_ORDER = ("axis0_neg", "axis1_neg", "axis2_neg", "axis2_pos")
DRAWS = 10


def ppl(con, cond, extra=""):
    return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki2 where cond=? " + extra,
                                (cond,)).fetchone()[0])


def energy(con, axis, pole):
    al = con.execute("select layer,head from spec_pole where axis=? and pole=? "
                      "order by load limit 24", (axis, pole)).fetchall()
    own = set(al)
    layers = sorted({l for l, _ in al})
    q = ",".join(map(str, layers))
    rows = con.execute(f"select layer,head,norm from head_energy where layer in ({q})").fetchall()
    pn = sum(n for l, h, n in rows if (l, h) in own) / 24
    off = [n for l, h, n in rows if (l, h) not in own]
    return pn, sum(off) / len(off)


def check(con):
    b = ppl(con, "base")
    blocks = []

    rows = []
    for pole in POLE_ORDER:
        axis, side = pole.split("_")[0][4:], pole.split("_")[1]
        p = ppl(con, f"{pole}_f2")
        ps = [ppl(con, f"offband_{axis}{side}", f"and draw={i}") for i in range(1, DRAWS + 1)]
        m = sum(ps) / len(ps)
        sd = (sum((x - m) ** 2 for x in ps) / len(ps)) ** 0.5
        se = sd / len(ps) ** 0.5
        rows.append(f"| {pole} | {p:.4f} | {100*(p/b-1):+.2f}% | {m:.4f} ± {sd:.4f} | "
                    f"{100*(m/b-1):+.2f}% | {p-m:+.4f} | {(p-m)/se:+.1f} |")
    blocks.append(("layer control", "\n".join(rows)))

    rows = []
    for pole in POLE_ORDER:
        axis, side = pole.split("_")[0][4:], pole.split("_")[1]
        q = ppl(con, f"{pole}_f2")
        p = ppl(con, f"signflip_{axis}{side}")
        rows.append(f"| {pole} | {q:.4f} | {p:.4f} | {100*(p/b-1):+.2f}% |")
    blocks.append(("sign flip", "\n".join(rows)))

    rows = []
    for pole in POLE_ORDER:
        pn, off = energy(con, int(pole.split("_")[0][4:]), pole.split("_")[1])
        rows.append(f"| {pole} | {pn:.4f} | {off:.4f} | {pn/off:.3f} |")
    blocks.append(("energy", "\n".join(rows)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    text = DOC39.read_text(encoding="utf-8")
    bad = 0
    blocks = check(con)
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC39.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC39.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
