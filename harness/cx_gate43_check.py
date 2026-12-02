"""Check (or emit) every table in the Part 43 record from the database.

python harness/cx_gate43_check.py           # verify doc, exit 0/1
python harness/cx_gate43_check.py --emit     # print blocks to paste
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC = ROOT / "docs/CONNECTOME_QWEN3_06B_PART43_2026.md"
CONDS = ("base", "ungated", "gated")


def get(con, tab, cond, key):
    r = con.execute(f"select acc, metric from {tab} where cond=? and key=?",
                    (cond, key)).fetchone()
    return r if r else (float("nan"), float("nan"))


def series_series(con, tab, cond):
    """Item-weighted held-out hard-series accuracy (counts in gate43_n)."""
    pairs = con.execute(f"select a.acc, n.n from {tab} a join gate43_n n on a.key=n.key "
                        "where a.cond=? and a.key like 'series/%'", (cond,)).fetchall()
    return sum(a * n for a, n in pairs) / sum(n for _, n in pairs)


def fam_shift(con, tab, cond):
    rs = con.execute(f"select a.metric - b.metric from {tab} a join {tab} b "
                     "on a.key=b.key where a.cond=? and b.cond='base' and a.key like 'fam/%'",
                     (cond,)).fetchall()
    return len(rs), sum(r[0] for r in rs) / len(rs), min(r[0] for r in rs)


def blocks(con):
    out = []

    rows = [f"| {n} | {l} | {s:.3f} | {ser:.3f} | {fp:.3f} | {fu:.3f} | {p:.4f} |"
            for n, l, s, ser, fp, fu, p in con.execute(
                "select list_n, layer, sel_score, series_acc, fpr_seen, fpr_unseen, ppl "
                "from gate43_sweep order by list_n")]
    out.append(("sweep", "\n".join(rows)))

    # arms: A = Part 42 gate (gate_eval / gate_reformat), B = list-only,
    # C = combined (gate43_eval).
    rows = []
    a_ppl = con.execute("select acc from gate_eval where cond='gated' and key='ppl'").fetchone()[0]
    a_list = con.execute("select acc from gate_reformat where cond='list' and key='neg'").fetchone()[0]
    a_n, a_m, a_w = fam_shift(con, "gate_eval", "gated")
    rows.append(f"| A wiki-only (Part 42) | {series_series(con, 'gate_eval', 'gated'):.3f} | "
                f"{a_ppl:.4f} | {a_list:.3f} | — | {a_m:+.3f} ({a_w:+.3f}) |")
    b_ppl = con.execute("select acc from gate43_armB where cond='gated' and key='ppl'").fetchone()[0]
    b_list = con.execute("select acc from gate43_armB where key='fire/neg_comma'").fetchone()[0]
    b_uns = con.execute("select acc from gate43_armB where key='fire/neg_unseen'").fetchone()[0]
    b_n, b_m, b_w = fam_shift(con, "gate43_armB", "gated")
    rows.append(f"| B list-only | {series_series(con, 'gate43_armB', 'gated'):.3f} | "
                f"{b_ppl:.4f} | {b_list:.3f} | {b_uns:.3f} | {b_m:+.3f} ({b_w:+.3f}) |")
    c_ppl = con.execute("select acc from gate43_eval where cond='gated' and key='ppl'").fetchone()[0]
    c_list = con.execute("select acc from gate43_eval where key='fire/neg_comma'").fetchone()[0]
    c_uns = con.execute("select acc from gate43_eval where key='fire/neg_unseen'").fetchone()[0]
    c_n, c_m, c_w = fam_shift(con, "gate43_eval", "gated")
    rows.append(f"| C combined | {series_series(con, 'gate43_eval', 'gated'):.3f} | "
                f"{c_ppl:.4f} | {c_list:.3f} | {c_uns:.3f} | {c_m:+.3f} ({c_w:+.3f}) |")
    out.append(("arms", "\n".join(rows)))

    keys = [r[0] for r in con.execute(
        "select distinct key from gate43_eval where key like 'series/%' order by key")]
    rows = []
    for k in keys:
        cells = [f"{a:.2f} / {m:+.2f}" for a, m in (get(con, "gate43_eval", c, k) for c in CONDS)]
        rows.append(f"| `{k[7:]}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    out.append(("series", "\n".join(rows)))

    rows = []
    for k in ("fire/series_comma", "fire/series_arrow", "fire/neg_comma", "fire/neg_arrow",
              "fire/neg_unseen", "fire/neg_unseen_arrow", "fire_wiki"):
        v = con.execute("select acc from gate43_eval where cond='gated' and key=?", (k,)).fetchone()
        rows.append(f"| `{k[5:]}` | {v[0]:.3f} |")
    out.append(("fires", "\n".join(rows)))

    rows = [f"| `{k[6:]}` | {con.execute('select acc from gate43_eval where key=?', (k,)).fetchone()[0]:.3f} |"
            for k in ("balac/comma", "balac/arrow", "balac/unseen", "balac/unseen_arrow")]
    out.append(("balance", "\n".join(rows)))

    rows = []
    for c in ("ungated", "gated"):
        n, m, w = fam_shift(con, "gate43_eval", c)
        rows.append(f"| {c} | {n} | {m:+.3f} | {w:+.3f} |")
    out.append(("fam", "\n".join(rows)))

    rows = []
    for k in keys:
        p = get(con, "gate43_eval", "gated", k)[0]
        r = con.execute("select acc from gate43_control where cond='control' and key=?",
                        (k,)).fetchone()[0]
        rows.append(f"| `{k[7:]}` | {p:.2f} | {r:.2f} | {p-r:+.2f} |")
    out.append(("spec", "\n".join(rows)))

    rows = []
    for t, ba, ga, gf in con.execute(
            "select b.key, b.acc, g.acc, g.fire from gate43_list b join gate43_list g "
            "on b.key=g.key where b.cond='base' and g.cond='gated' order by b.key"):
        ca = con.execute("select acc from gate43_control where cond='control_list' and key=?",
                         (t,)).fetchone()[0]
        rows.append(f"| `{t[5:]}` | {ba:.2f} | {ga:.2f} | {ca:.2f} | {gf:.2f} |")
    out.append(("listC", "\n".join(rows)))

    rows = []
    for t, ba, ga, gf in con.execute(
            "select b.key, b.acc, g.acc, g.fire from gate43_armB_list b join gate43_armB_list g "
            "on b.key=g.key where b.cond='base' and g.cond='gated' order by b.key"):
        ca = con.execute("select acc from gate43_armB_control where cond='control_list' "
                         "and key=?", (t,)).fetchone()[0]
        rows.append(f"| `{t[5:]}` | {ba:.2f} | {ga:.2f} | {ca:.2f} | {gf:.2f} |")
    out.append(("listB", "\n".join(rows)))

    ex = dict(con.execute("select k, v from gate43_exact"))
    out.append(("exact", f"| positions fired | {int(ex['fires'])} |\n"
                         f"| max abs Δlogit | {ex['max_dlogit']:.3e} |"))
    return out


def main():
    con = sqlite3.connect(str(DB))
    bl = blocks(con)
    if "--emit" in sys.argv:
        for name, text in bl:
            print(f"### {name}\n{text}\n")
        return
    text = DOC.read_text(encoding="utf-8")
    bad = 0
    for name, block in bl:
        if block and block in text:
            print(f"OK   {DOC.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(bl)-bad}/{len(bl)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
