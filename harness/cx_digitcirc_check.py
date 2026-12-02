"""Check (or emit) the Part 44 and Part 45 tables from the database.

python harness/cx_digitcirc_check.py            # verify both docs
python harness/cx_digitcirc_check.py --emit      # print blocks to paste
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC44 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART44_2026.md"
DOC45 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART45_2026.md"


def one(con, q, args=()):
    return con.execute(q, args).fetchone()[0]


def blocks(con):
    out = []

    rows = []
    for fold in (0, 1, 2):
        pair = one(con, "select acc from digit_metric where fold=? and metric='pairwise'", (fold,))
        arg = one(con, "select acc from digit_metric where fold=? and metric='argmax'", (fold,))
        rows.append(f"| {fold} | {pair:.3f} | {arg:.3f} |")
    out.append((DOC44, "metric", "\n".join(rows)))

    rows = [f"| {f} | {r + 1} | L{l}H{h} | {d:.3f} |"
            for f, r, l, h, d in con.execute(
                "select fold, rank, layer, head, dla from digit_head where rank<8 "
                "order by fold, rank")]
    out.append((DOC44, "heads", "\n".join(rows)))

    rows = []
    for fold in (0, 1, 2):
        e = {c: one(con, "select acc from digit_eval where fold=? and cond=?", (fold, c))
             for c in ("base", "top8", "top16", "ablate8")}
        rands = [a for a, in con.execute(
            "select acc from digit_eval where fold=? and cond like 'rand%'", (fold,))]
        rows.append(f"| {fold} | {e['base']:.3f} | {e['top8']:.3f} | {e['top16']:.3f} | "
                    f"{e['ablate8']:.3f} | {sum(rands)/len(rands):.3f} |")
    out.append((DOC45, "eval", "\n".join(rows)))

    rows = []
    for fold in (0, 1, 2):
        b = one(con, "select acc from digit_eval where fold=? and cond='base'", (fold,))
        g = one(con, "select acc from digit_eval where fold=? and cond='top8'", (fold,))
        p = one(con, "select acc from digit_pos where fold=? and cond='top8_last'", (fold,))
        rows.append(f"| {fold} | {b:.3f} | {g:.3f} | {p:.3f} |")
    out.append((DOC45, "pos", "\n".join(rows)))

    rows = []
    for cond, label in (("base", "frozen model"), ("top8", "top-8 ×2, all positions"),
                        ("top8_last", "top-8 ×2, answer position only")):
        v = one(con, "select ppl from digit_ppl where cond=?", (cond,))
        rows.append(f"| {label} | {v:.4f} |")
    out.append((DOC45, "ppl", "\n".join(rows)))

    fams = [r[0] for r in con.execute("select distinct family from digit_fam order by family")]
    rows = []
    for f in fams:
        b = one(con, "select avg(acc) from digit_fam where cond='base' and family=?", (f,))
        g = one(con, "select avg(acc) from digit_fam where cond='top8' and family=?", (f,))
        rows.append(f"| `{f}` | {b:.3f} | {g:.3f} |")
    out.append((DOC45, "fam", "\n".join(rows)))

    top8 = {(int(l), int(h)) for l, h in con.execute(
        "select layer, head from digit_head where fold=0 and rank<8")}
    pole = {(int(l), int(h)) for l, h in con.execute(
        "select layer,head from spec_pole where axis=0 and pole='neg' order by load limit 24")}
    inter = sorted(top8 & pole)
    out.append((DOC44, "overlap",
                f"| fold-0 top 8 | {len(top8)} |\n"
                f"| of which axis-0 negative pole heads | {len(inter)} |\n"
                f"| shared heads | " + ", ".join(f"L{l}H{h}" for l, h in inter) + " |"))
    return out


def main():
    con = sqlite3.connect(str(DB))
    bl = blocks(con)
    if "--emit" in sys.argv:
        for doc, name, text in bl:
            print(f"### {doc.name} :: {name}\n{text}\n")
        return
    bad = 0
    for doc, name, block in bl:
        text = doc.read_text(encoding="utf-8")
        if block and block in text:
            print(f"OK   {doc.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {doc.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(bl)-bad}/{len(bl)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
