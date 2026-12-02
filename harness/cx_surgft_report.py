"""Report for cx_surgft: target gain against collateral damage.

Two numbers per arm:
  target      held-out exact match on the trained task, minus the base rate
  collateral  max |delta metric| over the eleven families that were not trained,
              plus the wiki perplexity change

The frontier question is whether circuit_wo buys more target per unit of
collateral than rand_wo and lora at the same parameter count.

Note on inference: exact match is stored per arm, not per memo, so arms are
compared as independent proportions (Wilson interval, Fisher exact). The same 150
held-out memos are used by every arm, so the true test is paired and this is
conservative.
"""

from __future__ import annotations

import math
import sqlite3

import cx_common as C

# task -> the atlas family whose metric its training should move. arith_carry has
# no atlas family of its own (the atlas arithmetic family is the no-carry split),
# so every family counts as collateral there.
TRAINED = {"override": "override", "arithmetic": "arithmetic"}


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    con = sqlite3.connect(str(C.DB))
    N = 150
    for task in ("override", "arithmetic", "arith_carry"):
        rows = con.execute("select arm, trainable, steps, train_em, em, gap_acc, gap, ppl "
                           "from surgft where task=? order by rowid", (task,)).fetchall()
        if not rows:
            continue
        base = con.execute("select em, gap, ppl from surgft where task=? and arm='base'", (task,)).fetchone()
        C.log(f"\n=== {task}: base EM {base[0]:.3f} gap {base[1]:+.2f} ppl {base[2]:.4f} ===")
        C.log(f"{'arm':14s} {'params':>9s} {'trainEM':>7s} {'heldEM':>7s} {'dEM':>6s} "
              f"{'95% CI':>14s} {'gap':>7s} {'ppl':>7s} {'dppl%':>7s} {'maxColl':>8s} {'meanColl':>9s}")
        for arm, npar, steps, tr, em, gacc, gap, ppl in rows:
            lo, hi = wilson(round(em * N), N)
            fam = con.execute("select family, metric from surgft_fam where task=? and arm=?", (task, arm)).fetchall()
            bfam = dict(con.execute("select family, metric from surgft_base_fam where task=?", (task,)).fetchall())
            tr_fam = TRAINED.get(task)
            coll = [abs(m - bfam[f]) for f, m in fam if f in bfam and f != tr_fam]
            if not coll:      # the base row has no family entries of its own
                coll = [0.0]
            dppl = 100 * (ppl - base[2]) / base[2]
            ci = f"[{lo:.2f},{hi:.2f}]"
            trs = "    n/m" if (tr == 0.0 and arm != "base") else f"{tr:7.3f}"
            C.log(f"{arm:14s} {npar:9,d} {trs} {em:7.3f} {em-base[0]:+6.3f} {ci:>14s} "
                  f"{gap:+7.2f} {ppl:7.4f} {dppl:+7.2f} {max(coll):8.2f} {sum(coll)/len(coll):9.2f}")
        # per-family detail for the trained family and the biggest collateral hits
        for arm in [r[0] for r in rows if r[0] != "base"]:
            fam = con.execute("select family, metric, acc from surgft_fam where task=? and arm=? "
                              "order by family", (task, arm)).fetchall()
            bfam = dict(con.execute("select family, metric from surgft_base_fam where task=?", (task,)).fetchall())
            tr_fam = TRAINED.get(task)
            worst = sorted(((abs(m - bfam[f]), f, m, bfam[f]) for f, m, a in fam
                            if f != tr_fam and f in bfam), reverse=True)[:3]
            t = [x for x in fam if x[0] == tr_fam]
            head = (f"trained family {t[0][0]}: {bfam[t[0][0]]:+.2f} -> {t[0][1]:+.2f} "
                    f"(acc {t[0][2]:.2f}) | " if t else "no matching atlas family | ")
            C.log(f"  {arm:13s} {head}worst collateral: " +
                  ", ".join(f"{f} {b:+.2f}->{m:+.2f}" for _, f, m, b in worst))


if __name__ == "__main__":
    main()
