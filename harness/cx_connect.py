"""Part 34: specialisation connectome -- structure after removing the global mode.

What Part 33 measured and why this pass exists:

  * Part 33's threshold graph on raw head DLA profiles was degenerate. At thr 0.3,
    0.4 and 0.5 every one of the 448 heads formed a single component (45,051
    edges at 0.5), and the half-split reproducibility of that graph equalled the
    permutation null exactly (0.996 vs 0.996 +- 0.001). So raw DLA profiles do
    not isolate circuits: head-level DLA is dominated by one global output axis,
    a direction every head reads with the same sign.

  * The coverage table is still informative: a new family's top-5 heads are
    already in the old 12-family atlas 68.9 % of the time, but 22 heads are
    newly implicated.

This pass removes that global axis. Each head's profile is centred across
families, so only the family-specific pattern remains ("which behaviours does
this head specialise in"), and the same centring is applied independently inside
each half of the prompts for the reproducibility check. Two graphs follow:

  spec    head-head similarity of the centred profiles -> head communities
  behav   family-family similarity -> which behaviours share a circuit
          (the behavioural "fMRI" counterpart of the head graph)

Both use the same pre-declared 0.5 threshold with a 0.3..0.7 sweep beside it, and
the head graph is tested against a permutation null so a degenerate result cannot
be mistaken for structure. Each community with >= 3 heads is then verified by
joint mean-ablation on its home family against every other family and against
random same-size head sets.

python harness/cx_connect.py --stage spec|behav|verify|all
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C

THR = 0.5
THRS = (0.3, 0.4, 0.5, 0.6, 0.7)
MIN_COMM = 3        # a community needs at least this many heads
MIN_N = 6


def profiles(con):
    fams = [r[0] for r in con.execute("select family from mine_family where floor_ok=1 order by family")]
    P = torch.zeros(len(fams), C.L * C.H)
    for i, f in enumerate(fams):
        for l, h, d in con.execute("select layer,head,dla from mine_profile where family=?", (f,)):
            P[i, l * C.H + h] = d
    return fams, P


def zrows(P):
    """z-score each family across heads (per-family scale), then centre each head
    across families (removes each head's global output magnitude)."""
    Zs = (P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-9)
    return Zs - Zs.mean(0, keepdim=True)


def cos_heads(X):
    nrm = X / (X.norm(dim=0, keepdim=True) + 1e-9)
    M = nrm.T @ nrm
    M.fill_diagonal_(0)
    return M


def cos_fams(X):
    nrm = X / (X.norm(dim=1, keepdim=True) + 1e-9)
    M = nrm @ nrm.T
    M.fill_diagonal_(0)
    return M


def union(M, thr):
    """Components of the threshold graph M >= thr, plus the edge count."""
    n = M.shape[0]
    adj = (M >= thr)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = torch.nonzero(adj, as_tuple=True)
    for i, j in zip(ii.tolist(), jj.tolist()):
        if i < j:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), int(adj.sum()) // 2


def stage_spec(con):
    fams, P = profiles(con)
    X = zrows(P)
    M = cos_heads(X)
    con.execute("DROP TABLE IF EXISTS spec_thr")
    con.execute("CREATE TABLE spec_thr (thr REAL, edges INT, comps INT, big INT, max_size INT)")
    con.execute("DROP TABLE IF EXISTS spec_comm")
    con.execute("CREATE TABLE spec_comm (comm INT, size INT, home TEXT, mass REAL, cover REAL, heads TEXT)")
    trows, comms = [], None
    for thr in THRS:
        cs, edges = union(M, thr)
        sizes = sorted((len(c) for c in cs), reverse=True)
        trows.append((thr, edges, len(cs), sum(1 for s in sizes if s >= MIN_COMM), sizes[0]))
        if abs(thr - THR) < 1e-9:
            comms = cs
    con.executemany("INSERT INTO spec_thr VALUES (?,?,?,?,?)", trows)
    for thr, e, c, big, mx in trows:
        C.log(f"[sp] thr {thr:.1f}: {e} edges, {c} comps, {big} with >={MIN_COMM} heads, largest {mx}")
    assert comms is not None
    rows = []
    for ci, heads in enumerate(sorted(comms, key=len, reverse=True)):
        if len(heads) < MIN_COMM:
            continue
        mass = {f: float(P[i, heads].sum()) for i, f in enumerate(fams)}
        home = max(mass, key=lambda f: mass[f])
        # how much of the community's absolute mass sits in its home family
        absmass = {f: float(P[i, heads].abs().sum()) for i, f in enumerate(fams)}
        cover = absmass[home] / (sum(absmass.values()) + 1e-9)
        rows.append((ci, len(heads), home, mass[home], cover,
                     " ".join(f"L{h // C.H}H{h % C.H}" for h in heads[:24])))
    con.executemany("INSERT INTO spec_comm VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[sp] {len(rows)} communities with >={MIN_COMM} heads at thr {THR}")
    for r in rows[:12]:
        C.log(f"[sp] #{r[0]:02d} size {r[1]:2d} home {r[2]:16s} mass {r[3]:+.2f} cover {r[4]:.2f} "
              f"| {r[5][:88]}")

    # half-split: re-centre per head independently inside each half
    con.execute("DROP TABLE IF EXISTS spec_half")
    con.execute("CREATE TABLE spec_half (thr REAL, nA INT, nB INT, commA INT, coherence REAL, "
                "null_mean REAL, null_sd REAL, reps INT)")
    half = {0: torch.zeros(len(fams), C.L * C.H), 1: torch.zeros(len(fams), C.L * C.H)}
    cnt = {0: 0, 1: 0}
    for i, f in enumerate(fams):
        for idx, l, h, d in con.execute(
                "select idx,layer,head,dla from mine_dla where family=?", (f,)):
            half[idx % 2][i, l * C.H + h] += d
            cnt[idx % 2] += 1
    XA, XB = zrows(half[0] / max(cnt[0], 1)), zrows(half[1] / max(cnt[1], 1))
    mA, mB = cos_heads(XA), cos_heads(XB)
    cA, _ = union(mA, THR)
    cB, _ = union(mB, THR)
    labB = {i: ci for ci, cs in enumerate(cB) for i in cs}
    staff = [c for c in cA if len(c) >= MIN_COMM]
    tot = ok = 0
    for c in staff:
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                tot += 1
                ok += int(labB.get(c[a]) == labB.get(c[b]))
    coh = ok / max(tot, 1)
    rng = random.Random(5)
    nulls = []
    for _ in range(200):
        o = k = 0
        for c in staff:
            draw = rng.sample(range(C.L * C.H), len(c))
            for a in range(len(draw)):
                for b in range(a + 1, len(draw)):
                    o += 1
                    k += int(labB.get(draw[a]) == labB.get(draw[b]))
        nulls.append(k / max(o, 1))
    nm = sum(nulls) / len(nulls)
    ns = (sum((x - nm) ** 2 for x in nulls) / len(nulls)) ** 0.5
    con.execute("INSERT INTO spec_half VALUES (?,?,?,?,?,?,?,?)",
                (THR, len(cA), len(cB), len(staff), coh, nm, ns, 200))
    con.commit()
    z = (coh - nm) / max(ns, 1e-9)
    C.log(f"[hf] thr {THR}: {len(cA)} A-comps ({len(staff)} with >={MIN_COMM}), {len(cB)} B-comps; "
          f"half-split coherence {coh:.3f} vs null {nm:.3f}+-{ns:.3f} ({z:+.1f} sd)")


def stage_behav(con):
    """The behavioural connectome: which families recruit the same heads."""
    fams, P = profiles(con)
    Zs = (P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-9)
    M = cos_fams(Zs)
    con.execute("DROP TABLE IF EXISTS behav_thr")
    con.execute("CREATE TABLE behav_thr (thr REAL, edges INT, comps INT, big INT, max_size INT)")
    con.execute("DROP TABLE IF EXISTS behav_comm")
    con.execute("CREATE TABLE behav_comm (comm INT, size INT, members TEXT)")
    trows, comms = [], None
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        cs, edges = union(M, thr)
        sizes = sorted((len(c) for c in cs), reverse=True)
        trows.append((thr, edges, len(cs), sum(1 for s in sizes if s >= 2), sizes[0]))
        if abs(thr - THR) < 1e-9:
            comms = cs
    con.executemany("INSERT INTO behav_thr VALUES (?,?,?,?,?)", trows)
    for thr, e, c, big, mx in trows:
        C.log(f"[bh] thr {thr:.1f}: {e} edges, {c} comps, {big} with >=2 families, largest {mx}")
    assert comms is not None
    rows = []
    for ci, idx in enumerate(sorted(comms, key=len, reverse=True)):
        if len(idx) < 2:
            continue
        rows.append((ci, len(idx), " ".join(fams[i] for i in idx)))
    con.executemany("INSERT INTO behav_comm VALUES (?,?,?)", rows)
    # strongest pair of behaviours
    con.execute("DROP TABLE IF EXISTS behav_pairs")
    con.execute("CREATE TABLE behav_pairs (a TEXT, b TEXT, sim REAL)")
    n = len(fams)
    prows = [((fams[i]), (fams[j]), float(M[i, j]))
             for i in range(n) for j in range(i + 1, n)]
    prows.sort(key=lambda r: -r[2])
    con.executemany("INSERT INTO behav_pairs VALUES (?,?,?)", prows)
    con.commit()
    C.log(f"[bh] {len(rows)} behaviour networks with >=2 families at thr {THR}")
    for r in rows[:10]:
        C.log(f"[bh] #{r[0]:02d} size {r[1]:2d} | {r[2]}")
    C.log("[bh] strongest behaviour pairs: " + ", ".join(
        f"{a}/{b} {s:.2f}" for a, b, s in prows[:6]))
    C.log("[bh] weakest behaviour pairs: " + ", ".join(
        f"{a}/{b} {s:.2f}" for a, b, s in prows[-4:]))


# ---------------------------------------------------------------- verify
def head_means(model, b):
    means, hs = {}, []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            x = inp[0].detach()
            mm = b.mask[:, :, None].to(x.dtype)
            means[l] = ((x * mm).sum((0, 1)) / mm.sum()).view(C.H, C.DH)
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    with torch.no_grad():
        C.run(model, b)
    for h in hs:
        h.remove()
    return means


@torch.no_grad()
def joint_ablate(model, b, means, heads):
    byl = {}
    for l, h in heads:
        byl.setdefault(l, []).append(h)
    hs = []
    for l, hh in byl.items():
        def patch(mod, inp, l=l, hh=tuple(hh)):
            x = inp[0].clone()
            for h in hh:
                x[:, :, h * C.DH:(h + 1) * C.DH] = means[l][h]
            return (x,)
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(patch))
    m = C.metrics(model, b)
    for h in hs:
        h.remove()
    return m


def load_pairs(con, tok):
    out = {}
    for f, i, prompt, tgt, foil in con.execute(
            "select family,idx,prompt,target,foil from mine_pairs order by family,idx"):
        out.setdefault(f, []).append(dict(task=f, prompt=prompt,
                                         ids=tok.encode(prompt, add_special_tokens=False),
                                         target=tgt, foil=foil))
    return out


def stage_verify(model, con, tok, top=6, rand=3):
    t0 = time.time()
    fams, P = profiles(con)
    M = cos_heads(zrows(P))
    cs, _ = union(M, THR)
    cs = [c for c in sorted(cs, key=len, reverse=True) if len(c) >= MIN_COMM][:top]
    pairs = load_pairs(con, tok)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= MIN_N}
    con.execute("DROP TABLE IF EXISTS spec_verify")
    con.execute("CREATE TABLE spec_verify (comm INT, size INT, home TEXT, family TEXT, kind TEXT, "
                "base REAL, metric REAL, drop REAL)")
    rng = random.Random(11)
    base = {f: C.metrics(model, cache[f]) for f in cache}
    for ci, heads in enumerate(cs):
        hh = [(i // C.H, i % C.H) for i in heads]
        mass = {f: float(P[i, heads].sum()) for i, f in enumerate(fams)}
        home = max(mass, key=lambda f: mass[f])
        if home not in cache:
            C.log(f"[vf] #{ci}: home {home} has no batch, skipped")
            continue
        means = head_means(model, cache[home])
        rows, drops = [], {}
        for f in cache:
            m = joint_ablate(model, cache[f], means, hh)
            d = float((base[f] - m).mean())
            drops[f] = d
            rows.append((ci, len(heads), home, f, "family", float(base[f].mean()),
                         float(m.mean()), d))
        rnd = []
        for _ in range(rand):
            draw = rng.sample([(l, h) for l in range(C.L) for h in range(C.H)], len(hh))
            m = joint_ablate(model, cache[home], means, draw)
            d = float((base[home] - m).mean())
            rnd.append(d)
            rows.append((ci, len(heads), home, home, "random", float(base[home].mean()),
                         float(m.mean()), d))
        con.executemany("INSERT INTO spec_verify VALUES (?,?,?,?,?,?,?,?)", rows)
        con.commit()
        others = [drops[f] for f in drops if f != home]
        C.log(f"[vf] #{ci:02d} size {len(heads):2d} home {home:16s} drop {drops[home]:+.2f} "
              f"| other families {sum(others)/max(len(others),1):+.2f} "
              f"(max {max(others):+.2f}) | random {sum(rnd)/max(len(rnd),1):+.2f} "
              f"({time.time()-t0:.0f}s)")
    C.log(f"[vf] done {time.time()-t0:.0f}s")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage in ("spec", "behav", "all"):
        stage_spec(con)
        stage_behav(con)
    if stage in ("verify", "all"):
        tok, model = C.load_model()
        stage_verify(model, con, tok)
    C.log(f"[conn] stage {stage} done")


if __name__ == "__main__":
    main()
