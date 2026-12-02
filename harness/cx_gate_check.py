"""Check the Part 42 tables against the database (or emit them).

Every table row in the doc is regenerated here from the same SQL, so a number can
only be published if the database still produces it.

python harness/cx_gate_check.py            # verify doc
python harness/cx_gate_check.py --emit      # print the rows to paste
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC42 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART42_2026.md"
CONDS = ("base", "ungated", "gated")


def get(con, cond, key):
    r = con.execute("select acc, metric from gate_eval where cond=? and key=?",
                    (cond, key)).fetchone()
    return r if r else (float("nan"), float("nan"))


def blocks(con):
    out = []

    rows = [f"| {l} | {tb:.3f} | {vb:.3f} | {rec:.3f} | {fpr:.3f} | {thr:+.2f} |"
            for l, tb, vb, rec, fpr, thr in con.execute(
                "select layer, bal_train, bal_wiki, recall, fpr, thr from gate_fit "
                "order by layer")]
    out.append(("fit", "\n".join(rows)))

    keys = [r[0] for r in con.execute(
        "select distinct key from gate_eval where key like 'series/%' order by key")]
    rows = []
    for k in keys:
        cells = [f"{a:.2f} / {m:+.2f}" for a, m in (get(con, c, k) for c in CONDS)]
        rows.append(f"| `{k[7:]}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    out.append(("hard", "\n".join(rows)))

    fires = [(k[5:], float(f)) for k, f in con.execute(
        "select key, acc from gate_eval where cond='gated' and key like 'fire/fam/%' "
        "order by acc desc") if float(f) > 0]
    out.append(("fire", "\n".join(f"| `{k}` | {f:.3f} |" for k, f in fires)))

    ppl = " | ".join(f"{c} {get(con, c, 'ppl')[0]:.4f}" for c in CONDS)
    fire = " | ".join(f"{c} {get(con, c, 'fire_wiki')[0]:.3f}" for c in CONDS)
    out.append(("ppl", f"| `ppl` | {ppl} |\n| wiki positions gated | {fire} |"))

    rows = []
    for k in keys:
        p = get(con, "gated", k)[0]
        r = con.execute("select acc from gate_control where key=?", (k,)).fetchone()
        if r:
            rows.append(f"| `{k[7:]}` | {p:.2f} | {r[0]:.2f} | {p-r[0]:+.2f} |")
    out.append(("spec", "\n".join(rows)))

    if con.execute("select count(*) from gate_reformat").fetchone()[0]:
        v = {(c, k): a for c, k, a in con.execute(
            "select cond, key, acc from gate_reformat")}
        rows = [f"| recall, comma | {v['comma', 'pos']:.3f} |",
                f"| recall, arrow | {v['arrow', 'pos']:.3f} |",
                f"| FPR, wiki | {v['wiki', 'neg']:.3f} |",
                f"| FPR, comma-list | {v['list', 'neg']:.3f} |",
                f"| balanced acc, comma vs wiki | "
                f"{0.5*(v['comma', 'pos']+1-v['wiki', 'neg']):.3f} |",
                f"| balanced acc, arrow vs comma-list | "
                f"{0.5*(v['arrow', 'pos']+1-v['list', 'neg']):.3f} |",
                f"| balanced acc, comma vs comma-list | "
                f"{0.5*(v['comma', 'pos']+1-v['list', 'neg']):.3f} |",
                f"| balanced acc, arrow vs wiki | "
                f"{0.5*(v['arrow', 'pos']+1-v['wiki', 'neg']):.3f} |"]
        out.append(("reformat", "\n".join(rows)))

    rows = []
    for c in ("ungated", "gated", "control"):
        rs = con.execute(
            "select a.metric - b.metric from gate_eval a join gate_eval b "
            "on a.key=b.key where a.cond=? and b.cond='base' and a.key like 'fam/%'",
            (c,)).fetchall()
        if rs:
            rows.append(f"| {c} | {len(rs)} | {sum(r[0] for r in rs)/len(rs):+.3f} | "
                        f"{min(r[0] for r in rs):+.3f} |")
    out.append(("fam", "\n".join(rows)))
    return out


def main():
    con = sqlite3.connect(str(DB))
    bl = blocks(con)
    if "--emit" in sys.argv:
        for name, text in bl:
            print(f"### {name}\n{text}\n")
        return
    text = DOC42.read_text(encoding="utf-8")
    bad = 0
    for name, block in bl:
        if block and block in text:
            print(f"OK   {DOC42.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC42.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(bl)-bad}/{len(bl)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
