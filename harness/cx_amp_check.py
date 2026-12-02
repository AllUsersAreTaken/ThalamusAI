"""Check every table quoted in the Part 36 doc against the database.

Same contract as cx_mine_doc_check.py: each block is regenerated from the SQL the
doc claims to summarise, with the same formatting, and must appear verbatim.

python harness/cx_amp_check.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC36 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART36_2026.md"

AXES = (0, 1, 2)
SIZES = (6, 12, 24, 48)
POLE = 24
NROLE = 3


def sd(v):
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5


def sides(con, axis, pole):
    order = [f for f, _ in con.execute(
        "select family,u from spec_axis where axis=? order by u desc", (axis,))]
    return (order[:NROLE], order[-NROLE:]) if pole == "pos" else (order[-NROLE:], order[:NROLE])


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / (den + 1e-12)


def grow(con):
    """Rows of the f=2.0 random controls, per pole / control / side."""
    rows = []
    for pole in ("pos", "neg"):
        al, op = sides(con, 0, pole)
        for ctrl in ("random_any", "random_band"):
            for name, side in (("aligned", al), ("opposed", op)):
                rs = [(f, d, ab, aa) for f, d, ab, aa in con.execute(
                    "select family,delta,acc_base,acc_amp from amp_head "
                    "where axis=0 and pole=? and factor=2.0 and role=?", (pole, ctrl)) if f in side]
                rows.append((pole, ctrl, name, rs))
    return rows


def check(con):
    blocks = []

    # ---- Table 1: size-response
    out = []
    for axis in AXES:
        for pole in ("pos", "neg"):
            full = con.execute("select avg(drop_v) from amp_sweep where axis=? and pole=? and k=? "
                               "and mode='own' and role='aligned'", (axis, pole, max(SIZES))).fetchone()[0]
            for k in SIZES:
                al, op, rnd, rsd, n = con.execute(
                    "select avg(case when role='aligned' then drop_v end), "
                    "avg(case when role='opposed' then drop_v end), "
                    "avg(case when role='random' then drop_v end), "
                    "sqrt(avg(case when role='random' then drop_v*drop_v end) - "
                    "avg(case when role='random' then drop_v end)*"
                    "avg(case when role='random' then drop_v end)), "
                    "count(case when role='random' then 1 end) "
                    "from amp_sweep where axis=? and pole=? and k=? and mode='own'",
                    (axis, pole, k)).fetchone()
                out.append(f"| {axis} | {pole} | {k} | {al:+.2f} | {op:+.2f} | "
                           f"{rnd:+.2f} ± {rsd:.2f} | {100*al/full:.0f}% |")
    blocks.append(("size-response", "\n".join(out)))

    # ---- Table 2: shared-mode cross-check
    out = []
    for axis, pole, al, op, rnd in con.execute(
            "select axis,pole,avg(case when role='aligned' then drop_v end),"
            "avg(case when role='opposed' then drop_v end),"
            "avg(case when role='random' then drop_v end) from amp_sweep "
            "where mode='shared' group by axis,pole order by axis, "
            "case pole when 'pos' then 0 else 1 end"):
        out.append(f"| {axis} | {pole} | {al:+.2f} | {op:+.2f} | {rnd:+.2f} |")
    blocks.append(("shared cross-check", "\n".join(out)))

    # ---- Table 3: amplification of the axis-0 poles
    out = []
    for pole in ("pos", "neg"):
        al, op = sides(con, 0, pole)
        for factor in (1.0, 1.5, 2.0):
            dm = {}
            da = {}
            for name, side in (("aligned", al), ("opposed", op)):
                rs = [(d, m) for f, d, m in con.execute(
                    "select family,delta,acc_amp-acc_base from amp_head where axis=0 and pole=? "
                    "and factor=? and role in ('aligned','opposed')", (pole, factor)) if f in side]
                dm[name] = sum(x for x, _ in rs) / len(rs)
                da[name] = sum(y for _, y in rs) / len(rs)
            out.append(f"| {pole} | {factor:.1f} | {dm['aligned']:+.3f} | {dm['opposed']:+.3f} | "
                       f"{da['aligned']:+.2f} | {da['opposed']:+.2f} |")
    blocks.append(("amplification", "\n".join(out)))

    # ---- Table 4: random-gain controls
    out = []
    for pole, ctrl, name, rs in grow(con):
        out.append(f"| {pole} | {ctrl.replace('random_any', 'random anywhere').replace('random_band', 'random in band')} | "
                   f"{name} | {sum(d for _, d, _, _ in rs)/len(rs):+.3f} ± {sd([d for _, d, _, _ in rs]):.3f} | "
                   f"{sum(aa-ab for _, _, ab, aa in rs)/len(rs):+.2f} |")
    blocks.append(("random gain", "\n".join(out)))

    # ---- Table 5: single-head dose-response
    out = []
    for axis in AXES:
        for pole in ("pos", "neg"):
            for role in ("aligned", "opposed"):
                rows = con.execute("select load,drop_v from amp_single where axis=? and pole=? and role=?",
                                   (axis, pole, role)).fetchall()
                out.append(f"| {axis} | {pole} | {role} | "
                           f"{sum(d for _, d in rows)/len(rows):+.3f} | "
                           f"{spearman([abs(l) for l, _ in rows], [d for _, d in rows]):+.3f} |")
    blocks.append(("single head", "\n".join(out)))

    # ---- Table 6: additivity
    out = []
    for pole in ("pos", "neg"):
        al, _ = sides(con, 0, pole)
        joint = con.execute("select avg(drop_v) from amp_sweep where axis=0 and pole=? and k=24 "
                            "and mode='own' and role='aligned'", (pole,)).fetchone()[0]
        per = []
        for f in al:
            s = con.execute("select sum(drop_v),count(*) from amp_single where axis=0 and pole=? "
                            "and family=? and role='aligned'", (pole, f)).fetchone()
            if s[1] == POLE:
                per.append(s[0])
        ss = sum(per) / len(per)
        out.append(f"| {pole} | {joint:+.3f} | {ss:+.3f} | {joint/ss:.2f} |")
    blocks.append(("additivity", "\n".join(out)))

    # ---- Table 7: accuracy under gain
    out = []
    order = con.execute("select family,u from spec_axis where axis=0 order by u desc").fetchall()
    keep = order[:3] + order[-3:]
    for fam, u in keep:
        n = con.execute("select n from mine_family where family=?", (fam,)).fetchone()[0]
        q = ("select acc_base,acc_amp from amp_head where axis=0 and pole=? and factor=2.0 "
             "and role in ('aligned','opposed') and family=?")
        ab, a_pos = con.execute(q, ("pos", fam)).fetchone()
        _, a_neg = con.execute(q, ("neg", fam)).fetchone()
        out.append(f"| `{fam}` | {u:+.2f} | {int(round(ab))}/{n} | {int(round(a_pos))} | {int(round(a_neg))} |")
    blocks.append(("accuracy", "\n".join(out)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    blocks = check(con)
    text = DOC36.read_text(encoding="utf-8")
    bad = 0
    for name, block in blocks:
        if block and block in text:
            print(f"OK   {DOC36.name:46s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC36.name:46s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
