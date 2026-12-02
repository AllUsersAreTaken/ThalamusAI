"""Report for cx_negautopsy: single-position ablations, normalised by write norm.

The raw delta of a single-position ablation is confounded with the size of the
write being removed. Leverage = |delta| / mean|write| at that position, so a head
that carries 40 % of its own write into the decision outranks a big head that
carries 2 %.
"""

from __future__ import annotations

import sqlite3

import cx_common as C

FAMS = ["negation", "factual", "override"]


def main():
    con = sqlite3.connect(str(C.DB))
    con.execute("ATTACH DATABASE ':memory:' AS m")
    for pos in ("flip", "ans"):
        C.log(f"\n=== {pos}: head ablations, ranked by leverage (|delta| / mean|write|) ===")
        for fam in FAMS:
            rows = con.execute("""
                select a.layer, a.head, a.delta, n.mean_abs, abs(a.delta)/(n.mean_abs+1e-9) lev
                from head_pos_ablate a join pos_norms n
                  on n.family=a.family and n.layer=a.layer and n.head=a.head and n.pos=a.pos
                where a.family=? and a.pos=?
                order by lev desc limit 8""", (fam, pos)).fetchall()
            base = con.execute("select base from head_pos_ablate where family=? and pos=? limit 1",
                               (fam, pos)).fetchone()[0]
            C.log(f"[{fam}] base {base:+.2f}: " + ", ".join(
                f"L{r[0]}H{r[1]} d{r[2]:+.2f} |w|{r[3]:.2f} lev{r[4]:.2f}" for r in rows))

    C.log("\n=== ans: layer-level, heads vs MLP (mlp norm at head=-1) ===")
    for fam in FAMS:
        base = con.execute("select base from layer_pos_ablate where family=? and pos='ans' limit 1",
                           (fam,)).fetchone()[0]
        for kind in ("heads", "mlp"):
            rows = con.execute("""
                select a.layer, a.delta, n.mean_abs, abs(a.delta)/(n.mean_abs+1e-9) lev
                from layer_pos_ablate a join pos_norms n
                  on n.family=a.family and n.layer=a.layer and n.head=-1 and n.pos=a.pos
                where a.family=? and a.pos='ans' and a.kind=?
                order by lev desc limit 5""", (fam, kind)).fetchall()
            C.log(f"[{fam} {kind}] base {base:+.2f}: " + ", ".join(
                f"L{r[0]} d{r[1]:+.2f} |w|{r[2]:.2f} lev{r[3]:.2f}" for r in rows))

    C.log("\n=== where the flip-token information is still decisive (offset-0 patch, half rule) ===")
    for fam in ["negation"] + FAMS[1:]:
        rows = con.execute("select layer, metric from patch2d where family=? and pos=0 order by layer",
                           (fam,)).fetchall()
        if not rows:
            continue
        l0 = rows[0][1]
        # Part 6's rule is signed: the patched metric must stay >= half the L0 value
        half = [l for l, m in rows if m >= l0 / 2]
        C.log(f"[{fam}] L0 {l0:+.2f} -> last layer >= half: L{max(half)} "
              f"(L8 {dict(rows)[8]:+.2f}, L20 {dict(rows)[20]:+.2f}, L27 {dict(rows)[27]:+.2f})")


if __name__ == "__main__":
    main()
