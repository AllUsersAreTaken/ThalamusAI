"""Check every table quoted in the Part 33/34/35 docs against the database.

Each block is regenerated from the same SQL the doc claims to summarise, with
the exact same formatting, and must appear verbatim in the doc. A formatting
change in the doc therefore fails rather than silently drifting from the data.

python harness/cx_mine_doc_check.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC33 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART33_2026.md"
DOC34 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART34_2026.md"
DOC35 = ROOT / "docs/CONNECTOME_QWEN3_06B_PART35_2026.md"


def check(con):
    blocks = []

    # ---- Part 33: kept families
    rows = con.execute("select family,n,base,gap,top from mine_family where floor_ok=1 order by family")
    blocks.append((DOC33, "families kept", "\n".join(
        f"| `{f}` | {n} | {b:+.3f} | {t} | {g:.1e} |" for f, n, b, g, t in rows)))

    # ---- Part 33: rejected families
    rows = con.execute("select family,n,base from mine_family where floor_ok=0 order by family")
    out = []
    for f, n, b in rows:
        if b is None:
            out.append(f"| `{f}` | {n} | -- | fewer than 6 pairs |")
        else:
            out.append(f"| `{f}` | {n} | {b:+.3f} | base below 0.60 |")
    blocks.append((DOC33, "families rejected", "\n".join(out)))

    # ---- Part 33: coverage vs the old atlas
    rows = con.execute("select k,avg(frac_in_old),min(frac_in_old),max(frac_in_old) "
                       "from mine_cover group by k order by k")
    blocks.append((DOC33, "coverage", "\n".join(
        f"| {k} | {m:.3f} | {lo:.2f} | {hi:.2f} |" for k, m, lo, hi in rows)))

    # ---- Part 33: raw head graph
    rows = con.execute("select thr,edges,comps,big,max_size from mine_thr order by thr")
    blocks.append((DOC33, "raw graph", "\n".join(
        f"| {t:.1f} | {e} | {c} | {b} | {m} |" for t, e, c, b, m in rows)))

    # ---- Part 33: newly implicated heads
    rows = con.execute("select layer,head,best_family,share,old_best from mine_newheads "
                       "order by share desc limit 8")
    blocks.append((DOC33, "new heads", "\n".join(
        f"| L{l}H{h} | `{f}` | {s:.3f} | {o:.2f} |" for l, h, f, s, o in rows)))

    # ---- Part 34: centred head graph
    rows = con.execute("select thr,edges,comps,big,max_size from spec_thr order by thr")
    blocks.append((DOC34, "centred graph", "\n".join(
        f"| {t:.1f} | {e} | {c} | {b} | {m} |" for t, e, c, b, m in rows)))

    # ---- Part 34: raw vs centred half-split
    raw = con.execute("select thr,commA,coherence,null_mean,null_sd from mine_half").fetchone()
    cen = con.execute("select thr,commA,coherence,null_mean,null_sd from spec_half").fetchone()
    raw_e = con.execute("select edges from mine_thr where thr=?", (raw[0],)).fetchone()[0]
    cen_e = con.execute("select edges from spec_thr where thr=?", (cen[0],)).fetchone()[0]
    blocks.append((DOC34, "half-split", "\n".join([
        f"| raw (Part 33) | {raw_e} | {raw[1]} | {raw[2]:.3f} | {raw[3]:.3f} +- {raw[4]:.3f} |",
        f"| centred (Part 34) | {cen_e} | {cen[1]} | {cen[2]:.3f} | {cen[3]:.3f} +- {cen[4]:.3f} |"])))

    # ---- Part 34: behaviour graph
    rows = con.execute("select thr,edges,comps,big,max_size from behav_thr order by thr")
    blocks.append((DOC34, "behaviour graph", "\n".join(
        f"| {t:.1f} | {e} | {c} | {b} | {m} |" for t, e, c, b, m in rows)))

    # ---- Part 34: behaviour networks
    rows = con.execute("select comm,size,members from behav_comm order by comm")
    blocks.append((DOC34, "behaviour networks", "\n".join(
        f"| {c} | {s} | " + " ".join(f"`{m}`" for m in mem.split()) + " |"
        for c, s, mem in rows)))

    # ---- Part 34: strongest then weakest behaviour pairs
    top = list(con.execute("select a,b,sim from behav_pairs order by sim desc limit 6"))
    low = list(con.execute("select a,b,sim from behav_pairs order by sim limit 4"))[::-1]
    blocks.append((DOC34, "behaviour pairs", "\n".join(
        [f"| `{a}` / `{b}` | {s:.3f} |" for a, b, s in top + low])))

    # ---- Part 35: spectrum
    rows = con.execute("select rank,s,null_mean,null_sd,z,frac from spec_eig "
                       "where rank < 9 order by rank")
    blocks.append((DOC35, "spectrum", "\n".join(
        f"| {i} | {s:.1f} | {m:.1f} | {sd:.2f} | {z:+.1f} | {fr*100:.1f}% |"
        for i, s, m, sd, z, fr in rows)))

    # ---- Part 35: axis content (4 pro, 4 anti per axis)
    out = []
    for ax in range(3):
        rows = [r for r in con.execute("select family,u from spec_axis where axis=? order by u desc", (ax,))]
        pro = ", ".join(f"`{f}` {u:+.2f}" for f, u in rows[:4])
        anti = ", ".join(f"`{f}` {u:+.2f}" for f, u in rows[-4:][::-1])
        out.append(f"| {ax} | {pro} | {anti} |")
    blocks.append((DOC35, "axis content", "\n".join(out)))

    # ---- Part 35: axis-0 negative pole
    rows = con.execute("select layer,head,load from spec_pole where axis=0 and pole='neg' "
                       "order by load limit 6")
    blocks.append((DOC35, "axis-0 pole", "\n".join(
        f"| L{l}H{h} | {v:.3f} |" for l, h, v in rows)))

    # ---- Part 35: double dissociation
    out = []
    for ax in range(3):
        u = {f: v for f, v in con.execute("select family,u from spec_axis where axis=?", (ax,))}
        order = sorted(u, key=lambda f: -u[f])
        for pole in ("pos", "neg"):
            drop = {f: d for f, d in con.execute(
                "select family,drop_v from spec_dissoc where axis=? and pole=? and kind='side'", (ax, pole))}
            dp = sum(drop[f] for f in order[:3]) / 3
            da = sum(drop[f] for f in order[-3:]) / 3
            rnd = con.execute("select avg(drop_v) from spec_dissoc "
                              "where axis=? and pole=? and kind='random'", (ax, pole)).fetchone()[0]
            out.append(f"| {ax} | {pole} | {dp:+.2f} | {da:+.2f} | {rnd:+.2f} |")
    blocks.append((DOC35, "dissociation", "\n".join(out)))
    return blocks


def main():
    con = sqlite3.connect(str(DB))
    blocks = check(con)
    texts = {p: p.read_text(encoding="utf-8") for p in (DOC33, DOC34, DOC35)}
    bad = 0
    for path, name, block in blocks:
        if block and block in texts[path]:
            print(f"OK   {path.name:48s} {name}")
        else:
            bad += 1
            print(f"FAIL {path.name:48s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(blocks)-bad}/{len(blocks)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
