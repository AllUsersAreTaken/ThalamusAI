"""Check the Part 41 tables against the database.

Regenerated from the same SQL and formatting as the doc; must appear verbatim.

python harness/cx_keepout_check.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC41 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART41_2026.md"
TASK = "override"
KEEP_AXES = ((0, "neg"), (0, "pos"), (1, "neg"), (1, "pos"), (3, "neg"), (3, "pos"))
ARMS = ("keepin", "keepout", "layer")


def keepout_set(con):
    s = set()
    for ax, pol in KEEP_AXES:
        tab = "spec_pole3" if ax == 3 else "spec_pole"
        s |= {(int(l), int(h)) for l, h in con.execute(
            f"select layer,head from {tab} where axis=? and pole=? order by load limit 24",
            (ax, pol))}
    return s


def fam_shift(con, base, arm, draw):
    fam = {f: m for f, m in con.execute(
        "select family,metric from keepout_fam where task=? and arm=? and draw=?",
        (TASK, arm, draw))}
    dif = [fam[f] - base[f] for f in fam if f in base]
    return sum(abs(v) for v in dif) / len(dif)


def check(con):
    b = con.execute("select em,gap_acc,ppl from keepout_base where task=?", (TASK,)).fetchone()
    base = {f: m for f, m in con.execute(
        "select family,metric from surgft_base_fam where task=?", (TASK,))}
    rows = list(con.execute(
        "select arm,draw,em,gap_acc,ppl from keepout_arms where task=? order by arm,draw", (TASK,)))
    blocks = []

    out = []
    for arm, draw, em, ga, ppl in rows:
        out.append(f"| {arm} | {draw} | {em:.3f} | {ga:.3f} | {ppl:.4f} | "
                   f"{100*(ppl/b[2]-1):+.2f}% | {fam_shift(con, base, arm, draw):.3f} |")
    blocks.append(("arms", "\n".join(out)))

    out = []
    for arm in ARMS:
        rs = [r for r in rows if r[0] == arm]
        m = sum(r[4] for r in rs) / len(rs)
        sd = (sum((r[4] - m) ** 2 for r in rs) / len(rs)) ** 0.5
        fs = sum(fam_shift(con, base, r[0], r[1]) for r in rs) / len(rs)
        out.append(f"| {arm} | {sum(r[2] for r in rs)/len(rs):.3f} | "
                   f"{sum(r[3] for r in rs)/len(rs):.3f} | {m:.4f} | "
                   f"{100*(m/b[2]-1):+.2f}% | {sd:.4f} | {fs:.3f} |")
    blocks.append(("policy means", "\n".join(out)))

    ko = keepout_set(con)
    out = []
    for arm in ARMS:
        for draw, in con.execute("select distinct draw from keepout_heads where task=? and arm=? "
                                 "order by draw", (TASK, arm)):
            n = sum(1 for l, h in con.execute(
                "select layer,head from keepout_heads where task=? and arm=? and draw=?",
                (TASK, arm, draw)) if (int(l), int(h)) in ko)
            out.append(f"| {arm} | {draw} | {n} |")
    blocks.append(("overlap", "\n".join(out)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    text = DOC41.read_text(encoding="utf-8")
    bad = 0
    blocks = check(con)
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC41.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC41.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
