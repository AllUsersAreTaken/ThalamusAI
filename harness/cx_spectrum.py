"""Part 35: the axis of the connectome -- spectrum, poles, double dissociation.

Why this exists. Parts 33 and 34 tried to read circuits off a threshold graph:

  * raw head DLA profiles: one component of all 448 heads at thr 0.3/0.4/0.5
    (45,051 edges at 0.5) and half-split coherence equal to the null (0.996 vs
    0.996 +- 0.001);
  * after centring each head across families (Part 34): still one component at
    thr 0.3/0.4/0.5 (19,033 edges at 0.5), half-split 1.000 vs null 1.000.

A degeneracy that survives centring and reproduces perfectly across halves is
not noise; it says the head-profile matrix is low rank. So measure the rank
directly instead of guessing a threshold: the 18-family x 448-head matrix is
decomposed with an exact SVD, each singular value is compared with a
permutation null (each family's head labels shuffled independently -- keeps
every family's distribution, destroys head-family structure), and the effective
rank is reported.

If the space is (near) rank one, "head communities" do not exist and the
circuit object is the two POLES of an axis: heads with the most positive and
most negative loading. Each pole is then tested by joint mean-ablation for a
double dissociation: the pole must hurt the families loading with its sign and
spare the families loading against it. That is a much stronger claim than a
community that merely correlates.

Stages:
  eig      singular-value spectrum vs permutation null, effective rank, top
           axes, pole membership, family loadings
  verify   joint ablation of each pole on pro-families / anti-families / random
           same-size head sets (double dissociation)

python harness/cx_spectrum.py --stage eig|verify|all
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
from cx_connect import head_means, joint_ablate, load_pairs, profiles

REPS = 200          # permutation null draws
TOP = 3             # axes inspected and verified
POLE = 24           # heads per pole
SIG = 3.0           # "above null" in null sd


def centred(P):
    Zs = (P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-9)
    return Zs - Zs.mean(0, keepdim=True)


def svd(X):
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return U, S, Vh


def eff_rank(S):
    s2 = S.pow(2)
    return float(s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12))


def stage_eig(con):
    t0 = time.time()
    fams, P = profiles(con)
    X = centred(P)
    U, S, Vh = svd(X)
    r = len(S)
    C.log(f"[eig] {len(fams)} families x {C.L*C.H} heads, rank bound {r}, "
          f"effective rank {eff_rank(S):.2f}")
    C.log("[eig] spectrum: " + " ".join(f"{float(s):.1f}" for s in S))

    # permutation null: each family's head labels shuffled independently
    rng = random.Random(3)
    nulls = torch.zeros(REPS, r)
    for rep in range(REPS):
        Xp = X.clone()
        for f in range(X.shape[0]):
            Xp[f] = X[f][torch.tensor(rng.sample(range(X.shape[1]), X.shape[1]))]
        nulls[rep] = svd(Xp)[1]
    nm, ns = nulls.mean(0), nulls.std(0)
    con.execute("DROP TABLE IF EXISTS spec_eig")
    con.execute("CREATE TABLE spec_eig (rank INT, s REAL, null_mean REAL, null_sd REAL, z REAL, "
                "above INT, frac REAL)")
    rows = []
    for i in range(r):
        z = float((S[i] - nm[i]) / (ns[i] + 1e-9))
        rows.append((i, float(S[i]), float(nm[i]), float(ns[i]), z, int(z > SIG),
                     float(S[i].pow(2) / S.pow(2).sum())))
    con.executemany("INSERT INTO spec_eig VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    for i, s, m, sd, z, ab, fr in rows[:8]:
        C.log(f"[eig] axis {i}: s {s:6.1f} null {m:5.1f}+-{sd:4.1f} z {z:+6.1f} "
              f"{'ABOVE' if ab else 'null'} var {fr*100:5.1f}%")
    above = [i for i, *_ , ab, _ in [(x[0], x[1], x[2], x[3], x[4], x[5], x[6]) for x in rows] if ab]
    C.log(f"[eig] axes above null at z>{SIG}: {len(above)} ({above[:10]})")

    # family loadings and poles for the top axes
    con.execute("DROP TABLE IF EXISTS spec_axis")
    con.execute("CREATE TABLE spec_axis (axis INT, s REAL, family TEXT, u REAL)")
    con.execute("DROP TABLE IF EXISTS spec_pole")
    con.execute("CREATE TABLE spec_pole (axis INT, pole TEXT, layer INT, head INT, load REAL)")
    arows, prows = [], []
    for i in range(min(TOP, r)):
        for fi, f in enumerate(fams):
            arows.append((i, float(S[i]), f, float(U[fi, i])))
        for tag, idx in (("pos", Vh[i].topk(POLE).indices), ("neg", (-Vh[i]).topk(POLE).indices)):
            for h in idx.tolist():
                prows.append((i, tag, h // C.H, h % C.H, float(Vh[i, h])))
    con.executemany("INSERT INTO spec_axis VALUES (?,?,?,?)", arows)
    con.executemany("INSERT INTO spec_pole VALUES (?,?,?,?,?)", prows)
    con.commit()
    for i in range(min(TOP, r)):
        u = [(float(U[fi, i]), f) for fi, f in enumerate(fams)]
        up = sorted(u, reverse=True)
        C.log(f"[eig] axis {i} pro: " + ", ".join(f"{f} {v:+.2f}" for v, f in up[:4]))
        C.log(f"[eig] axis {i} anti: " + ", ".join(f"{f} {v:+.2f}" for v, f in up[-4:]))
    C.log(f"[eig] done {time.time()-t0:.0f}s")


def stage_verify(model, con, tok, comps=TOP, rand=3):
    t0 = time.time()
    fams, P = profiles(con)
    X = centred(P)
    U, S, Vh = svd(X)
    rng = random.Random(13)
    pairs = load_pairs(con, tok)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= 6}
    base = {f: C.metrics(model, cache[f]) for f in cache}
    con.execute("DROP TABLE IF EXISTS spec_dissoc")
    con.execute("CREATE TABLE spec_dissoc (axis INT, pole TEXT, family TEXT, u REAL, kind TEXT, "
                "base REAL, metric REAL, drop_v REAL)")
    allh = [(l, h) for l in range(C.L) for h in range(C.H)]
    for i in range(min(comps, len(S))):
        for tag, idx in (("pos", Vh[i].topk(POLE).indices), ("neg", (-Vh[i]).topk(POLE).indices)):
            heads = [(h // C.H, h % C.H) for h in idx.tolist()]
            u = {f: float(U[fi, i]) for fi, f in enumerate(fams)}
            order = sorted(fams, key=lambda f: -u[f])
            pro_f = [f for f in order[:3] if f in cache]
            anti_f = [f for f in order[-3:] if f in cache]
            if not pro_f or not anti_f:
                continue
            means = head_means(model, cache[pro_f[0]])
            rows = []
            for f in set(pro_f) | set(anti_f):
                m = joint_ablate(model, cache[f], means, heads)
                rows.append((i, tag, f, u[f], "side", float(base[f].mean()),
                             float(m.mean()), float((base[f] - m).mean())))
            rnd = []
            for _ in range(rand):
                draw = rng.sample(allh, len(heads))
                m = joint_ablate(model, cache[pro_f[0]], means, draw)
                rnd.append(float((base[pro_f[0]] - m).mean()))
                rows.append((i, tag, pro_f[0], u[pro_f[0]], "random", float(base[pro_f[0]].mean()),
                             float(m.mean()), rnd[-1]))
            con.executemany("INSERT INTO spec_dissoc VALUES (?,?,?,?,?,?,?,?)", rows)
            con.commit()
            dp = sum(d for (_, t, f, _, k, _, _, d) in rows
                     if k == "side" and t == tag and f in pro_f)
            da = sum(d for (_, t, f, _, k, _, _, d) in rows if k == "side" and t == tag and f in anti_f)
            C.log(f"[ds] axis {i} pole {tag}: pro-families {dp/len(pro_f):+.2f} "
                  f"({','.join(pro_f)}) | anti-families {da/len(anti_f):+.2f} "
                  f"({','.join(anti_f)}) | random {sum(rnd)/max(len(rnd),1):+.2f} "
                  f"({time.time()-t0:.0f}s)")
    C.log(f"[ds] done {time.time()-t0:.0f}s")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage in ("eig", "all"):
        stage_eig(con)
    if stage in ("verify", "all"):
        tok, model = C.load_model()
        stage_verify(model, con, tok)
    C.log(f"[spec] stage {stage} done")


if __name__ == "__main__":
    main()
