"""Part 32 -- the atlas's error bar, and the symbols its read was fitted on.

Parts 25-30 quote fitted binding numbers on an even/odd split of the mirrored
pairs.  Part 31 found that this split is *not* an item split for binding: the
pair index sets the query symbol (`q = syms[i % 4]`), so even pairs ask only
about p and r and odd pairs only about q and s.  Every fitted binding number
in the atlas is therefore fitted on two query symbols and tested on the other
two, and Part 31's 4-shot re-pricing showed the gap is 20-30 pp wide at the
depths it checked (0.772 parity vs 0.974 random halves at depth 8).

This part measures that gap at **every** depth of the 0-shot table (Part 30's
`cmp_exit`, the table the papers quote), turns "cover the deployment's
symbols" into a curve, and runs the comparison cell as the control that the
confound is binding-specific rather than a property of the split itself.

  A. Random pair-halves.  At each of the 27 depths, the same closed-form
     ridge fitted on 5 random halves of the pairs (10 fitted/tested
     directions), with Part 30's own parity fold and penalty rule beside it.
     `parity - random` is the bias of the atlas's fold.

  B. Per-symbol map.  Fit on the other three query symbols, test on the
     held-out one: a 4 x 27 heat map of how much each symbol's verdict is
     readable from a read fitted without it.

  C. Coverage curve.  Fit on k of the four query symbols and test on the
     rest (k = 1, 2, 3; every split of each size), for the head and for the
     one-threshold scalar.  k = 3 is "the deployment uses a symbol the fit
     never saw".

  D. Control.  The same two splits on the 0-shot comparison cell, whose
     pair index does not set the operand roles.  If parity and random agree
     there, the confound belongs to the binding template.

Nothing is trained; every fit is closed-form ridge with Part 30's relative
penalty (lam = 1.0 * number of fitted items), and the scalar is one Yes-No
threshold fitted on the train fold.  The ridge is solved in the sample-space
(dual) form, which gives the same predictions as the primal solve to 6e-06
in the log.

  python harness/cx_cover.py --stage map --pool bind --n 100
  python harness/cx_cover.py --stage map --pool cmp  --n 100
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
import time

import numpy as np

import cx_common as C
import cx_cmp as K
import cx_probe as P
import cx_apply as A
import cx_triage as T

DEPTHS = tuple(range(1, C.L))     # state entering layer d; d = 1..27
REPS = 5                           # random pair-halves, both directions each
SYMS = "pqrs"
KS = (1, 2, 3)                    # coverage sizes
QS = re.compile(r"Question: Is ([a-z]) = (\d+)\?")


def acc(pred, gold):
    return float(np.mean((pred > 0) == (gold > 0)))


def fit_dual(Xtr, gtr):
    """The same ridge as P.ridge, solved in the sample space.

    With 1,024 features and ~150 fitted pairs the primal solve is a
    1,024 x 1,024 system at 652 ms on this machine; the dual form
    w = Z^T (Z Z^T + lam I)^-1 s gives identical predictions (6.3e-06 max
    difference, logged from the first depth) at 30 ms.  lam is Part 30's
    relative rule, 1.0 per fitted item.
    """
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    Km = Z @ Z.T
    a = np.linalg.solve(Km + 1.0 * len(gtr) * np.eye(len(Km)), gtr)
    return mu, sd, Z.T @ a


def fit_test(Xtr, gtr, Xte, gte):
    mu, sd, w = fit_dual(Xtr, gtr)
    return acc(P.score(Xte, (mu, sd, w)), gte)


def cut_test(mtr, gtr, mte, gte):
    a, thr = P.honest_cut(mtr, gtr, mte, gte)
    return float(a), float(thr)


def query_symbols(items):
    out = []
    for it in items:
        m = QS.search(it["text"])
        if m is None:
            raise SystemExit(f"no query symbol in {it['text']!r}")
        out.append(m.group(1))
    return np.array(out)


def halves(pairs, rng, reps=REPS):
    """Random pair-halves: (train index, test index) both directions, per rep."""
    uniq = np.unique(pairs)
    out = []
    for _ in range(reps):
        perm = rng.permutation(uniq)
        h = len(perm) // 2
        for a, b in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
            out.append((np.isin(pairs, a), np.isin(pairs, b)))
    return out


def splits_for(sym, k):
    """Every fit/test split that holds out the complement of a k-symbol subset."""
    out = []
    for combo in itertools.combinations(SYMS, k):
        tr = np.isin(sym, combo)
        out.append((tr, ~tr))
    return out


def pool_stage(tok, model, con, cell, pool_n, shots, yes, no):
    metric = "binding" if cell == "binding" else "e_gt"
    items, yes, no = A.pool_items(tok, metric, pool_n, shots)
    gold = np.array([1.0 if it["gold"] == yes else -1.0 for it in items])
    pairs = np.array([it["pair"] for it in items])
    sym = query_symbols(items) if cell == "binding" else None
    t0 = time.time()
    ms, cap = P.scan(model, items, yes, no, layers=DEPTHS, chunk=25)
    ms = np.array(ms)
    base = acc(ms, gold)
    oracle, othr = P.oracle_cut(ms, gold)
    C.log(f"[cover] {cell} s{shots} n={len(items)} base {base:.3f} oracle "
          f"{oracle:.3f} @thr {othr:+.2f} captured {len(DEPTHS)} depths in "
          f"{time.time() - t0:.0f}s")
    if sym is not None:
        C.log("[cover] query symbols: " + ", ".join(
            f"{s}={int((sym == s).sum())}" for s in SYMS))

    # ---- C. the scalar has no depth: its coverage is one constant fact
    scalar_cov = {}
    if sym is not None:
        for k in KS:
            accs, bases = [], []
            for tr, te in splits_for(sym, k):
                a, _ = cut_test(ms[tr], gold[tr], ms[te], gold[te])
                accs.append(a)
                bases.append(acc(ms[te], gold[te]))
            v = np.array(accs)
            scalar_cov[k] = (round(float(v.mean()), 3), round(float(v.std(ddof=1)), 3)
                             if len(v) > 1 else 0.0, round(float(np.mean(bases)), 3),
                             len(v))
        C.log("[cover] scalar coverage (fit k of 4 symbols, test the rest): " + ", ".join(
            f"k{k} {scalar_cov[k][0]:.3f} ±{scalar_cov[k][1]:.3f}" for k in KS)
            + f" (base {scalar_cov[KS[-1]][2]:.3f})")

    tr0, te0 = pairs % 2 == 0, pairs % 2 != 0
    rng = np.random.default_rng(32)
    hs = halves(pairs, rng)
    rows_d, rows_s, rows_c = [], [], []
    for k in KS:  # scalar rows are depth-free, so they are stored at depth 0
        if k not in scalar_cov:      # the comparison pool has no query symbol
            continue
        rows_c.append(dict(depth=0, kind="scalar", k=k, splits=scalar_cov[k][3],
                           acc=scalar_cov[k][0], sd=scalar_cov[k][1],
                           base=scalar_cov[k][2]))
    for d in DEPTHS:
        X = cap[d]
        # ---- A. Part 30's parity fold and penalty, beside random halves
        par = []
        for f in (0, 1):
            tr, te = pairs % 2 == f, pairs % 2 != f
            par.append(fit_test(X[tr], gold[tr], X[te], gold[te]))
        parity = float(np.mean(par))
        rand = np.array([fit_test(X[tr], gold[tr], X[te], gold[te]) for tr, te in hs])
        if d == DEPTHS[0]:
            mu0, sd0, w0 = P.ridge(X[tr0], gold[tr0], 1.0 * int(tr0.sum()))
            mu1, sd1, w1 = fit_dual(X[tr0], gold[tr0])
            z = (X - mu0) / sd0
            C.log("[cover] dual vs primal ridge: max prediction diff "
                  f"{float(np.abs(z @ w0 - z @ w1).max()):.2e}")
        rows_d.append(dict(depth=d, n=len(items), base=round(base, 3),
                           oracle=round(oracle, 3), parity=round(parity, 3),
                           folds=[round(p, 3) for p in par],
                           rand_mean=round(float(rand.mean()), 3),
                           rand_sd=round(float(rand.std(ddof=1)), 3),
                           lo=round(float(rand.min()), 3),
                           hi=round(float(rand.max()), 3)))

        # ---- B/C exist only where the pair index sets the query symbol
        sym_txt = curve_txt = ""
        if sym is not None:
            per = {}
            for s in SYMS:
                te = sym == s
                tr = ~te
                a = fit_test(X[tr], gold[tr], X[te], gold[te])
                per[s] = (a, int(te.sum()), acc(ms[te], gold[te]),
                          T.binom_p(int(round(a * int(te.sum()))), int(te.sum())))
                rows_s.append(dict(depth=d, sym=s, n=int(te.sum()), acc=round(a, 3),
                                   base=round(acc(ms[te], gold[te]), 3), p=per[s][3]))
            sym_txt = " sym " + " ".join(f"{s} {per[s][0]:.3f}" for s in SYMS)

            for k in KS:
                accs, bases = [], []
                for tr, te in splits_for(sym, k):
                    accs.append(fit_test(X[tr], gold[tr], X[te], gold[te]))
                    bases.append(acc(ms[te], gold[te]))
                v = np.array(accs)
                rows_c.append(dict(depth=d, kind="head", k=k, splits=len(v),
                                   acc=round(float(v.mean()), 3),
                                   sd=round(float(v.std(ddof=1)), 3) if len(v) > 1 else 0.0,
                                   base=round(float(np.mean(bases)), 3)))
            head = {(r["kind"], r["k"]): r for r in rows_c if r["depth"] == d}
            curve_txt = (" | coverage head k3 {:.3f} k2 {:.3f} k1 {:.3f} "
                         "(scalar k3 {:.3f})").format(
                             head[("head", 3)]["acc"], head[("head", 2)]["acc"],
                             head[("head", 1)]["acc"], scalar_cov[3][0])

        C.log(f"[cover] {cell} s{shots} d={d:02d} base {base:.3f} parity {parity:.3f} "
              f"random {rand.mean():.3f} ±{rand.std(ddof=1):.3f} "
              f"(range [{rand.min():.3f}, {rand.max():.3f}], bias "
              f"{parity - rand.mean():+.3f}){sym_txt}{curve_txt}")

    con.execute("CREATE TABLE IF NOT EXISTS cover_depth (pool TEXT, shots INT, depth INT, "
                "n INT, base REAL, oracle REAL, parity REAL, rand_mean REAL, rand_sd REAL, "
                "lo REAL, hi REAL, bias REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cover_sym (pool TEXT, shots INT, depth INT, "
                "sym TEXT, n INT, acc REAL, base REAL, p REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cover_curve (pool TEXT, shots INT, depth INT, "
                "kind TEXT, k INT, splits INT, acc REAL, sd REAL, base REAL)")
    con.execute("DELETE FROM cover_depth WHERE pool=? AND shots=?", (cell, shots))
    con.execute("DELETE FROM cover_sym WHERE pool=? AND shots=?", (cell, shots))
    con.execute("DELETE FROM cover_curve WHERE pool=? AND shots=?", (cell, shots))
    for r in rows_d:
        con.execute("INSERT INTO cover_depth VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (cell, shots, r["depth"], r["n"], r["base"], r["oracle"],
                     r["parity"], r["rand_mean"], r["rand_sd"], r["lo"], r["hi"],
                     round(r["parity"] - r["rand_mean"], 3)))
    for r in rows_s:
        con.execute("INSERT INTO cover_sym VALUES (?,?,?,?,?,?,?,?)",
                    (cell, shots, r["depth"], r["sym"], r["n"], r["acc"], r["base"], r["p"]))
    for r in rows_c:
        con.execute("INSERT INTO cover_curve VALUES (?,?,?,?,?,?,?,?,?)",
                    (cell, shots, r["depth"], r["kind"], r["k"], r["splits"],
                     r["acc"], r["sd"], r["base"]))
    con.commit()

    out = dict(pool=cell, shots=shots, n=len(items), base=round(base, 3),
               oracle=round(oracle, 3), oracle_thr=round(othr, 2),
               scalar_coverage={str(k): scalar_cov[k] for k in scalar_cov},
               rows=rows_d, symbols=rows_s, curve=rows_c)
    p = C.ROOT / "logs" / f"cx_cover_{cell}_s{shots}_n{len(items)}.json"
    p.write_text(json.dumps(out, indent=1))
    C.log(f"[cover] -> {p.relative_to(C.ROOT)}")

    par = np.array([r["parity"] for r in rows_d])
    rnd = np.array([r["rand_mean"] for r in rows_d])
    C.log(f"[cover] {cell}: parity - random over {len(par)} depths: mean "
          f"{np.mean(par - rnd):+.3f}, min {np.min(par - rnd):+.3f}, "
          f"max {np.max(par - rnd):+.3f}")
    best = max(rows_d, key=lambda r: r["rand_mean"])
    C.log(f"[cover] {cell}: strongest fitted read at depth {best['depth']} "
          f"random {best['rand_mean']:.3f} ±{best['rand_sd']:.3f} "
          f"(parity {best['parity']:.3f}, bias {best['parity'] - best['rand_mean']:+.3f})")
    if sym is not None:
        bs = [r for r in rows_c if r["kind"] == "head" and r["k"] == 3
              and r["depth"] == best["depth"]]
        if bs:
            C.log(f"[cover] {cell}: at depth {best['depth']}, head fitted on 3 of 4 "
                  f"symbols reads the 4th at {bs[0]['acc']:.3f} (base {bs[0]['base']:.3f})")
    return out


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 0)
    pool = C.next_arg("--pool") or "bind"
    stage = C.next_arg("--stage") or "map"
    _, yes, no = T.build(tok, 1, shots)
    model.eval()
    cell = "binding" if pool in ("bind", "binding") else "cmp"
    C.log(f"[cover] stage={stage} pool={cell} n={n} shots={shots} "
          f"depths={DEPTHS[0]}..{DEPTHS[-1]}")
    if stage != "map":
        raise SystemExit(f"unknown --stage {stage}")
    con = sqlite3.connect(str(C.DB))
    pool_stage(tok, model, con, cell, n, shots, yes, no)


if __name__ == "__main__":
    main()
