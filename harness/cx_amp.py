"""Part 36: the causal dose-response of an axis pole, and gain as the mirror of lesion.

Part 35 found five behavioural axes above a permutation null and showed that
jointly mean-ablating a 24-head pole produces a double dissociation. Two things
were left open, both of which decide what kind of object a pole is:

  1. SIZE. Is the pole a threshold (any 24 heads, all-or-nothing) or a graded
     dose (the effect grows with the loading mass you remove)? Sweep nested
     prefixes of the loading order, k = 6, 12, 24, 48, per axis and pole, with
     random same-size head sets as the control. Nested prefixes matter: k=6 is a
     subset of k=24, so the curve is a dose curve rather than four unrelated
     measurements.

  2. GAIN. Mean-ablation is a lesion; it can only show that a pole is necessary.
     The causal complement is amplification: scale the same heads' o_proj input
     by f > 1 and ask whether the families aligned with the pole IMPROVE while
     the opposed families DEGRADE. That crossover is a stronger claim than any
     drop, because a non-specific gain change would move both sides the same way.
     Controls: f = 1.0 (hook must reproduce baseline exactly), and 24 random
     heads drawn (a) anywhere or (b) from the pole's own layer band, each at the
     same f, on the same six families.

One more dose measurement at head level: single-head ablation on each of the 24
pole heads, correlated with that head's loading. A clean pole should show a
monotone relation between |loading| and the damage its removal does.

Ablation in this harness replaces a head with its mean computed on the SAME
family's batch (signal removal), and the k=24 rows are also run in `shared` mode
(one family's mean applied to all, as in Part 35) so the two harnesses can be
checked against each other rather than assumed consistent.

python harness/cx_amp.py --stage sweep|single|amp|report|all
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
from cx_connect import head_means, joint_ablate, load_pairs, profiles
from cx_spectrum import centred, svd

SIZES = (6, 12, 24, 48)     # nested prefix lengths
AXES = (0, 1, 2)            # axes Part 35 took above the null and verified
POLE = 24                   # Part 35's pole size, kept as the reference point
FACTORS = (1.0, 1.5, 2.0)   # amplification; 1.0 is the hook sanity check
DRAWS = 3                   # random head sets per amplification control
DRAWS_SWEEP = 10            # random head sets per size/pole (the damage spread is wide)
NROLE = 3                   # families per aligned / opposed side


def axes_of(con):
    fams, P = profiles(con)
    U, S, Vh = svd(centred(P))
    return fams, U, S, Vh


def sides(u, fams, tag):
    """Families most aligned and most opposed with a pole of this sign."""
    order = sorted(fams, key=lambda f: -u[f])
    return (order[:NROLE], order[-NROLE:]) if tag == "pos" else (order[-NROLE:], order[:NROLE])


def pole_heads(Vh, i, tag):
    """All 448 heads in this pole's loading order, best first."""
    v = Vh[i]
    idx = torch.argsort(v, descending=(tag == "pos")).tolist()
    return [(h // C.H, h % C.H) for h in idx]


@torch.no_grad()
def amplify(model, b, heads, factor):
    """Scale the o_proj input slice of each listed head by `factor`."""
    byl = {}
    for l, h in heads:
        byl.setdefault(l, []).append(h)
    hs = []
    for l, hh in byl.items():
        def patch(mod, inp, l=l, hh=tuple(hh), f=factor):
            x = inp[0].clone()
            for h in hh:
                x[:, :, h * C.DH:(h + 1) * C.DH] *= f
            return (x,)
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(patch))
    m = C.metrics(model, b)
    for h in hs:
        h.remove()
    return m


def stage_sweep(model, con, tok):
    t0 = time.time()
    fams, U, S, Vh = axes_of(con)
    pairs = load_pairs(con, tok)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= 6}
    base = {f: C.metrics(model, cache[f]) for f in cache}
    rng = random.Random(17)
    allh = [(l, h) for l in range(C.L) for h in range(C.H)]
    con.execute("DROP TABLE IF EXISTS amp_sweep")
    con.execute("CREATE TABLE amp_sweep (axis INT, pole TEXT, k INT, mode TEXT, family TEXT, u REAL, "
                "role TEXT, base REAL, metric REAL, drop_v REAL)")
    rows = []
    for i in AXES:
        u = {f: float(U[fi, i]) for fi, f in enumerate(fams)}
        for tag in ("pos", "neg"):
            order = pole_heads(Vh, i, tag)
            al, op = sides(u, fams, tag)
            al = [f for f in al if f in cache]
            op = [f for f in op if f in cache]
            if not al or not op:
                continue
            means = {f: head_means(model, cache[f]) for f in set(al) | set(op)}
            for k in SIZES:
                heads = order[:k]
                for role, fl in (("aligned", al), ("opposed", op)):
                    for f in fl:
                        m = joint_ablate(model, cache[f], means[f], heads)
                        rows.append((i, tag, k, "own", f, u[f], role, float(base[f].mean()),
                                     float(m.mean()), float((base[f] - m).mean())))
                for _ in range(DRAWS_SWEEP):
                    draw = rng.sample(allh, k)
                    for f in al:
                        m = joint_ablate(model, cache[f], means[f], draw)
                        rows.append((i, tag, k, "own", f, u[f], "random", float(base[f].mean()),
                                     float(m.mean()), float((base[f] - m).mean())))
            # cross-harness check: Part 35's shared-mean patch, k = POLE only
            sh = head_means(model, cache[al[0]])
            for role, fl in (("aligned", al), ("opposed", op)):
                for f in fl:
                    m = joint_ablate(model, cache[f], sh, order[:POLE])
                    rows.append((i, tag, POLE, "shared", f, u[f], role, float(base[f].mean()),
                                 float(m.mean()), float((base[f] - m).mean())))
            for _ in range(DRAWS_SWEEP):
                draw = rng.sample(allh, POLE)
                for f in al:
                    m = joint_ablate(model, cache[f], sh, draw)
                    rows.append((i, tag, POLE, "shared", f, u[f], "random", float(base[f].mean()),
                                 float(m.mean()), float((base[f] - m).mean())))
            C.log(f"[sw] axis {i} {tag}: k {SIZES} done ({time.time()-t0:.0f}s)")
    con.executemany("INSERT INTO amp_sweep VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    for i in AXES:
        for tag in ("pos", "neg"):
            for mode in ("own", "shared"):
                ks = [k for (a, t, k, md, *_rest) in rows if a == i and t == tag and md == mode]
                if not ks:
                    continue
                full = avg(rows, i, tag, mode, max(ks), "aligned")
                C.log(f"[sw] axis {i} {tag} {mode}: " + "  ".join(
                    f"k{k} al {avg(rows, i, tag, mode, k, 'aligned'):+.2f} "
                    f"op {avg(rows, i, tag, mode, k, 'opposed'):+.2f} "
                    f"rnd {avg(rows, i, tag, mode, k, 'random'):+.2f}"
                    + (f" ({100*avg(rows, i, tag, mode, k, 'aligned')/full:.0f}% of k{max(ks)})" if full else "")
                    for k in sorted(set(ks))))
    C.log(f"[sw] {len(rows)} rows, {time.time()-t0:.0f}s")


def avg(rows, i, tag, mode, k, role):
    v = [d for (a, t, kk, md, f, uu, r, b, m, d) in rows
         if a == i and t == tag and md == mode and kk == k and r == role]
    return sum(v) / max(len(v), 1)


def stage_single(model, con, tok):
    """Single-head ablation on the pole heads vs that head's loading."""
    t0 = time.time()
    fams, U, S, Vh = axes_of(con)
    pairs = load_pairs(con, tok)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= 6}
    base = {f: C.metrics(model, cache[f]) for f in cache}
    con.execute("DROP TABLE IF EXISTS amp_single")
    con.execute("CREATE TABLE amp_single (axis INT, pole TEXT, layer INT, head INT, load REAL, "
                "family TEXT, u REAL, role TEXT, base REAL, metric REAL, drop_v REAL)")
    rows = []
    for i in AXES:
        u = {f: float(U[fi, i]) for fi, f in enumerate(fams)}
        for tag in ("pos", "neg"):
            al, op = sides(u, fams, tag)
            al = [f for f in al[:2] if f in cache]
            op = [f for f in op[:2] if f in cache]
            if not al or not op:
                continue
            means = {f: head_means(model, cache[f]) for f in al + op}
            for l, h in pole_heads(Vh, i, tag)[:POLE]:
                for role, fl in (("aligned", al), ("opposed", op)):
                    for f in fl:
                        m = joint_ablate(model, cache[f], means[f], [(l, h)])
                        rows.append((i, tag, l, h, float(Vh[i, l * C.H + h]), f, u[f], role,
                                     float(base[f].mean()), float(m.mean()),
                                     float((base[f] - m).mean())))
            C.log(f"[s1] axis {i} {tag} done ({time.time()-t0:.0f}s)")
    con.executemany("INSERT INTO amp_single VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    for i in AXES:
        for tag in ("pos", "neg"):
            for role in ("aligned", "opposed"):
                xs, ys = [], []
                for (a, t, l, h, ld, f, uu, r, b, m, d) in rows:
                    if a == i and t == tag and r == role:
                        xs.append(abs(ld))
                        ys.append(d)
                C.log(f"[s1] axis {i} {tag} {role}: n {len(xs)}  rho(|load|, drop) "
                      f"{spearman(xs, ys):+.3f}  drop mean {sum(ys)/max(len(ys),1):+.3f}")
    C.log(f"[s1] {len(rows)} rows, {time.time()-t0:.0f}s")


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
    if len(xs) < 3:
        return 0.0
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / (den + 1e-12)


def stage_amp(model, con, tok):
    """Amplify a pole; aligned families must rise, opposed families fall."""
    t0 = time.time()
    fams, U, S, Vh = axes_of(con)
    pairs = load_pairs(con, tok)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= 6}
    base = {f: C.metrics(model, cache[f]) for f in cache}
    rng = random.Random(23)
    con.execute("DROP TABLE IF EXISTS amp_head")
    con.execute("CREATE TABLE amp_head (axis INT, pole TEXT, factor REAL, family TEXT, u REAL, "
                "role TEXT, base REAL, metric REAL, delta REAL, acc_base INT, acc_amp INT)")
    rows = []
    allh = [(l, h) for l in range(C.L) for h in range(C.H)]
    i = 0
    u = {f: float(U[fi, i]) for fi, f in enumerate(fams)}
    for tag in ("pos", "neg"):
        order = pole_heads(Vh, i, tag)
        heads = order[:POLE]
        al, op = sides(u, fams, tag)
        al = [f for f in al if f in cache]
        op = [f for f in op if f in cache]
        if not al or not op:
            continue
        fl = al + op
        band = list(range(min(l for l, _ in heads), max(l for l, _ in heads) + 1))
        bandh = [(l, h) for l in band for h in range(C.H)]
        for factor in FACTORS:
            for role, fams_ in (("aligned", al), ("opposed", op)):
                for f in fams_:
                    m = amplify(model, cache[f], heads, factor)
                    rows.append((i, tag, factor, f, u[f], role, float(base[f].mean()),
                                 float(m.mean()), float((m - base[f]).mean()),
                                 int((base[f] > 0).sum()), int((m > 0).sum())))
            C.log(f"[amp] axis {i} {tag} f{factor}: al "
                  f"{mean_delta(rows, i, tag, factor, 'aligned'):+.3f} op "
                  f"{mean_delta(rows, i, tag, factor, 'opposed'):+.3f}")
        for ctrl, pool in (("random_any", allh), ("random_band", bandh)):
            for _ in range(DRAWS):
                draw = rng.sample(pool, POLE)
                for role, fams_ in (("aligned", al), ("opposed", op)):
                    for f in fams_:
                        m = amplify(model, cache[f], draw, 2.0)
                        rows.append((i, tag, 2.0, f, u[f], ctrl, float(base[f].mean()),
                                     float(m.mean()), float((m - base[f]).mean()),
                                     int((base[f] > 0).sum()), int((m > 0).sum())))
            C.log(f"[amp] axis {i} {tag} {ctrl} f2.0: al "
                  f"{mean_delta(rows, i, tag, 2.0, ctrl, al):+.3f} op "
                  f"{mean_delta(rows, i, tag, 2.0, ctrl, op):+.3f}")
    con.executemany("INSERT INTO amp_head VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[amp] {len(rows)} rows, {time.time()-t0:.0f}s")


def mean_delta(rows, i, tag, factor, role, side=None):
    v = [d for (a, t, f_, fam, uu, r, b, m, d, ab, aa) in rows
         if a == i and t == tag and abs(f_ - factor) < 1e-9 and r == role
         and (side is None or fam in side)]
    return sum(v) / max(len(v), 1)


def sd(v):
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5


def pole_sides(con, axis, pole):
    """The same aligned/opposed family sets the measurement used."""
    rows = con.execute("select family,u from spec_axis where axis=? order by u desc", (axis,)).fetchall()
    order = [f for f, _ in rows]
    return (order[:NROLE], order[-NROLE:]) if pole == "pos" else (order[-NROLE:], order[:NROLE])


def stage_report(con):
    """Print the exact numbers the Part 36 doc quotes, straight from sqlite."""
    C.log("[rep] pole-size sweep, own means (drop in nats; 3 aligned, 3 opposed, 10 random x 3)")
    for axis in AXES:
        for pole in ("pos", "neg"):
            ks = [r[0] for r in con.execute(
                "select distinct k from amp_sweep where axis=? and pole=? and mode='own' order by k",
                (axis, pole))]
            if not ks:
                continue
            full = con.execute("select avg(drop_v) from amp_sweep where axis=? and pole=? and k=? "
                               "and mode='own' and role='aligned'", (axis, pole, max(ks))).fetchone()[0]
            for k in ks:
                row = con.execute(
                    "select avg(case when role='aligned' then drop_v end), "
                    "avg(case when role='opposed' then drop_v end), "
                    "avg(case when role='random' then drop_v end), "
                    "sqrt(avg(case when role='random' then drop_v*drop_v end) - "
                    "avg(case when role='random' then drop_v end)*"
                    "avg(case when role='random' then drop_v end)), "
                    "count(case when role='random' then 1 end) "
                    "from amp_sweep where axis=? and pole=? and k=? and mode='own'",
                    (axis, pole, k)).fetchone()
                C.log(f"[rep] axis {axis} {pole} k{k:2d}: al {row[0]:+.3f}  op {row[1]:+.3f}  "
                      f"rnd {row[2]:+.3f}+-{row[3]:.3f} (n{row[4]})  {100*row[0]/full:.0f}%")
    C.log("[rep] k=24 shared-mean cross-check against Part 35")
    for row in con.execute(
            "select axis,pole,avg(case when role='aligned' then drop_v end),"
            "avg(case when role='opposed' then drop_v end),"
            "avg(case when role='random' then drop_v end) from amp_sweep "
            "where mode='shared' group by axis,pole order by axis,pole"):
        C.log(f"[rep] shared axis {row[0]} {row[1]}: al {row[2]:+.3f}  op {row[3]:+.3f}  rnd {row[4]:+.3f}")

    C.log("[rep] amplification delta (nats, positive = family improved)")
    for axis in AXES:
        for pole in ("pos", "neg"):
            for row in con.execute(
                    "select factor,role,avg(delta),avg(acc_amp-acc_base) from amp_head "
                    "where axis=? and pole=? group by factor,role order by factor,role",
                    (axis, pole)):
                C.log(f"[rep] amp {pole:3s} f{row[0]} {row[1]:11s}: delta {row[2]:+.3f}  dacc {row[3]:+.2f}")
    C.log("[rep] amplification random controls, split by side (10 head sets? see n)")
    for pole in ("pos", "neg"):
        al, op = pole_sides(con, 0, pole)
        for ctrl in ("random_any", "random_band"):
            for name, side in (("aligned", al), ("opposed", op)):
                v = [d for f, d in con.execute(
                    "select family,delta from amp_head where axis=0 and pole=? and factor=2.0 and role=?",
                    (pole, ctrl)) if f in side]
                C.log(f"[rep] amp {pole:3s} {ctrl:11s} {name:8s}: {sum(v)/max(len(v),1):+.3f}+-{sd(v):.3f} (n{len(v)})")

    C.log("[rep] single-head dose-response (24 heads, 2 aligned + 2 opposed families)")
    for axis in AXES:
        for pole in ("pos", "neg"):
            for role in ("aligned", "opposed"):
                rows = con.execute("select load,drop_v from amp_single where axis=? and pole=? and role=?",
                                   (axis, pole, role)).fetchall()
                if not rows:
                    continue
                C.log(f"[rep] single axis {axis} {pole} {role:8s}: n {len(rows)}  "
                      f"mean {sum(d for _, d in rows)/len(rows):+.3f}  "
                      f"rho {spearman([abs(l) for l, _ in rows], [d for _, d in rows]):+.3f}")

    C.log("[rep] additivity: joint k=24 drop vs sum of its 24 single-head drops (aligned side)")
    for pole in ("pos", "neg"):
        al, _ = pole_sides(con, 0, pole)
        joint = con.execute("select avg(drop_v) from amp_sweep where axis=0 and pole=? and k=24 "
                            "and mode='own' and role='aligned'", (pole,)).fetchone()[0]
        per = []
        for f in al:
            s = con.execute("select sum(drop_v),count(*) from amp_single where axis=0 and pole=? "
                            "and family=? and role='aligned'", (pole, f)).fetchone()
            if s[1] == POLE:
                per.append(s[0])
        C.log(f"[rep] add {pole:3s}: joint {joint:+.3f}  sum-single {sum(per)/max(len(per),1):+.3f} "
              f" ratio {joint/max(sum(per)/max(len(per),1), 1e-9):.2f} (n{len(per)} families)")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage == "report":
        stage_report(con)
        return
    tok, model = C.load_model()
    if stage in ("sweep", "all"):
        stage_sweep(model, con, tok)
    if stage in ("single", "all"):
        stage_single(model, con, tok)
    if stage in ("amp", "all"):
        stage_amp(model, con, tok)
    C.log(f"[amp] stage {stage} done")


if __name__ == "__main__":
    main()
