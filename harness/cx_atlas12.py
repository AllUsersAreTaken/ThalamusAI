"""Level 10: the 12-family spatiotemporal connectome.

Stages (each writes its own table, resumable):
  patch   2D (layer x position) counterfactual patch map, all positions at once by
          replicating each prompt T times (one forward per layer, not per position)
  switch  per-family top-1 head W_O x2/x4 against a norm-matched control head
  neuron  top-20 neuron clamp verification per family
  matrix  cross-family head DLA profile + specialization summary

python harness/cx_atlas12.py --stage patch|switch|neuron|matrix|all
"""

from __future__ import annotations

import math
import sqlite3
import time

import torch

import cx_common as C
import cx_neurons as N

FAMS = ["induction", "prev_token", "dup_suppress", "syntax", "factual", "arithmetic",
        "override", "negation", "ioi", "codevar", "antonym", "sv_agree"]


def load_pairs(con, tok):
    out = {}
    for (f, i, prompt, cf, ntok, tgt, foil, flip, kind, ndiff) in con.execute(
            "select family, idx, prompt, cf, ntok, target, foil, flip, kind, ndiff from pairs12 order by family, idx"):
        out.setdefault(f, []).append(dict(task=f, prompt=prompt, cf=cf,
                                          ids=tok.encode(prompt, add_special_tokens=False),
                                          cf_ids=tok.encode(cf, add_special_tokens=False),
                                          target=tgt, foil=foil, flip=flip, kind=kind, ndiff=ndiff))
    return out


def flat_metric(logits, tgt, foil):
    lg = logits[:, 0, :]  # (B,V); indexing this with a long tensor would add an axis
    return lg.gather(1, tgt[:, None]).squeeze(1) - lg.gather(1, foil[:, None]).squeeze(1)


@torch.no_grad()
def patch2d(model, tok, con, fam, ents, npairs=32):
    ents = ents[:npairs]
    t0 = time.time()
    b = C.Batch(ents)
    xb = C.Batch([dict(task=e["task"], ids=e["cf_ids"], target=e["target"], foil=e["foil"],
                       prompt=e["cf"]) for e in ents])
    assert b.T == xb.T, f"{fam}: pair length mismatch"
    T, n = b.T, b.B
    ar = torch.arange(n, device="cuda")
    C.log(f"[2d] {fam}: n={n} T={T}")

    clean = {}
    hs = [layer.register_forward_pre_hook(
        lambda m, i, l=l: clean.__setitem__(l, i[0].detach().clone()))
        for l, layer in enumerate(model.model.layers)]
    base_clean = C.metrics(model, b)
    for h in hs:
        h.remove()
    base_cf = C.metrics(model, xb)

    flip_t = torch.tensor([max(e["flip"], 0) for e in ents], device="cuda")
    # guard: minimal pairs -- one flipped token at L0 must reproduce clean exactly;
    # swap families change several roles, so the whole L0 residual is transplanted
    def hook_flip(mod, inp):
        x = inp[0].clone()
        if ents[0]["kind"] == "min":
            x[ar, flip_t] = clean[0][ar, flip_t]
        else:
            x[:] = clean[0]
        return (x,)

    hd = model.model.layers[0].register_forward_pre_hook(hook_flip)
    m_flip = C.metrics(model, xb)
    hd.remove()
    gap = float((m_flip - base_clean).abs().max())
    assert gap < 0.05, f"{fam}: L0 identity guard does not reproduce clean ({gap:.3f})"
    C.log(f"[2d] {fam}: identity guard gap {gap:.2e} nats ({ents[0]['kind']})")

    # absolute positions mean different token roles across prompts (override mixes four
    # sentence bodies), so the map axis is the offset from the flipped token
    lens = torch.tensor([len(e["ids"]) for e in ents], device="cuda")
    lo = -int(flip_t.min())
    hi = int((lens - 1 - flip_t).min())
    offs = list(range(lo, hi + 1))
    C.log(f"[2d] {fam}: offsets {lo}..{hi} ({len(offs)} positions)")
    rows = []
    for l in range(C.L):
        for o in offs:
            pt = flip_t + o

            def hook(mod, inp, l=l, pt=pt):
                x = inp[0].clone()
                x[ar, pt] = clean[l][ar, pt]
                return (x,)

            hd = model.model.layers[l].register_forward_pre_hook(hook)
            m = C.metrics(model, xb)
            hd.remove()
            rows.append((fam, l, o, float(m.mean()), float((m > 0).float().mean()), n))
        if l % 7 == 0:
            C.log(f"[2d] {fam} L{l:2d} mean {float(m.mean()):+.2f} ({time.time()-t0:.0f}s)")
    con.executemany("INSERT INTO patch2d VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[2d] {fam}: {len(rows)} cells in {time.time()-t0:.0f}s | cf base {float(base_cf.mean()):+.2f} "
          f"clean {float(base_clean.mean()):+.2f}")
    return base_cf


def stage_patch(model, tok, con, pairs):
    if not C.next_arg("--families"):
        con.execute("DROP TABLE IF EXISTS patch2d")
        con.execute("CREATE TABLE patch2d (family TEXT, layer INT, pos INT, metric REAL, frac_pos REAL, n INT)")
    else:
        con.execute("CREATE TABLE IF NOT EXISTS patch2d (family TEXT, layer INT, pos INT, metric REAL, "
                    "frac_pos REAL, n INT)")  # pos is now an offset from the flipped token
        for f in C.next_arg("--families").split(","):
            con.execute("DELETE FROM patch2d WHERE family=?", (f,))
        con.commit()
    only = C.next_arg("--families")
    for fam in FAMS:
        if fam not in pairs or (only and fam not in only.split(",")):
            continue
        patch2d(model, tok, con, fam, pairs[fam])
    con.commit()
    C.log("[2d] done")


def stage_switch(model, con, pairs):
    con.execute("DROP TABLE IF EXISTS switch12")
    con.execute("CREATE TABLE switch12 (family TEXT, head TEXT, ctrl TEXT, m1 REAL, x2 REAL, x4 REAL, "
                "c2 REAL, c4 REAL, frac1 REAL, frac2 REAL, frac4 REAL, fc2 REAL, fc4 REAL)")
    for fam in FAMS:
        if fam not in pairs:
            continue
        b = C.Batch(pairs[fam])
        met, dla, _, _ = N.direct(model, b)
        base = float(met.mean())
        idx = int(dla.abs().mean(1).sum(0).argmax())
        l, h = divmod(idx, C.H)
        # norm-matched control: another head whose mean |act| at the answer is closest
        acts = {}
        ar, p = b.ar, b.last
        hs = [layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l2=l2: acts.__setitem__(l2, i[0].detach()[ar, p].view(b.B, C.H, C.DH)))
            for l2, layer in enumerate(model.model.layers)]
        with torch.no_grad():
            C.run(model, b)
        for x in hs:
            x.remove()
        na = torch.stack([acts[l2].abs().mean((0, 2)) for l2 in range(C.L)])  # (L,H)
        tgt_norm = na[l, h]
        cand = [(abs(float(na[l2, hh]) - float(tgt_norm)), l2, hh) for l2 in range(C.L) for hh in range(C.H)
                if (l2, hh) != (l, h)]
        _, cl, ch = min(cand)
        W = model.model.layers[l].self_attn.o_proj.weight
        Wc = model.model.layers[cl].self_attn.o_proj.weight
        s, sc = slice(h * C.DH, (h + 1) * C.DH), slice(ch * C.DH, (ch + 1) * C.DH)
        o, oc = W.data[:, s].clone(), Wc.data[:, sc].clone()
        res = {}
        for tag, w, sl, orig, k in (("x2", W, s, o, 2.0), ("x4", W, s, o, 4.0),
                                    ("c2", Wc, sc, oc, 2.0), ("c4", Wc, sc, oc, 4.0)):
            w.data[:, sl] = orig * k
            res[tag] = C.metrics(model, b)
            w.data[:, sl] = orig
        con.execute("INSERT INTO switch12 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (fam, f"L{l}H{h}", f"L{cl}H{ch}", base, float(res["x2"].mean()), float(res["x4"].mean()),
                     float(res["c2"].mean()), float(res["c4"].mean()),
                     float((met > 0).float().mean()), float((res["x2"] > 0).float().mean()),
                     float((res["x4"] > 0).float().mean()),
                     float((res["c2"] > 0).float().mean()), float((res["c4"] > 0).float().mean())))
        con.commit()
        C.log(f"[sw] {fam:13s} L{l}H{h} base {base:+.2f} x2 {float(res['x2'].mean()):+.2f} "
              f"x4 {float(res['x4'].mean()):+.2f} | ctrl L{cl}H{ch} "
              f"{float(res['c2'].mean()):+.2f}/{float(res['c4'].mean()):+.2f}")


def stage_neuron(model, con, pairs, top=20):
    con.execute("DROP TABLE IF EXISTS neuron12")
    con.execute("CREATE TABLE neuron12 (family TEXT, rank INT, layer INT, neuron INT, attr REAL, delta REAL)")
    con.execute("DROP TABLE IF EXISTS neuron12_ctrl")
    con.execute("CREATE TABLE neuron12_ctrl (family TEXT, kind TEXT, n INT, mean_delta REAL)")
    for fam in FAMS:
        if fam not in pairs:
            continue
        b = C.Batch(pairs[fam])
        met, _, dla_n, _ = N.direct(model, b)
        a = torch.cat([dla_n[l] for l in range(C.L)], 1).sum(0)
        vals, inds = a.abs().topk(min(top, a.numel()))
        deltas = torch.stack([N.clamp_delta(model, b, met, *divmod(int(i), C.I)) for i in inds]).mean(1)
        rows = [(fam, r, *divmod(int(i), C.I), float(a[i]), float(d)) for r, (i, d) in enumerate(zip(inds, deltas))]
        con.executemany("INSERT INTO neuron12 VALUES (?,?,?,?,?,?)", rows)
        g = torch.Generator().manual_seed(7)
        rand = torch.randint(0, C.L * C.I, (top,), generator=g)
        rd = torch.stack([N.clamp_delta(model, b, met, *divmod(int(i), C.I)) for i in rand]).mean(1)
        con.execute("INSERT INTO neuron12_ctrl VALUES (?,?,?,?)", (fam, "top", len(deltas), float(deltas.mean())))
        con.execute("INSERT INTO neuron12_ctrl VALUES (?,?,?,?)", (fam, "random", top, float(rd.mean())))
        con.commit()
        C.log(f"[n12] {fam:13s} top{top} mean {float(deltas.mean()):+.4f} | random {float(rd.mean()):+.5f}")


def stage_matrix(model, con, pairs):
    con.execute("DROP TABLE IF EXISTS head_profile12")
    con.execute("CREATE TABLE head_profile12 (family TEXT, layer INT, head INT, dla REAL)")
    rows = []
    for fam in FAMS:
        if fam not in pairs:
            continue
        b = C.Batch(pairs[fam])
        met, dla, _, _ = N.direct(model, b)
        d = dla.mean(1)  # (L,H)
        rows += [(fam, l, h, float(d[l, h])) for l in range(C.L) for h in range(C.H)]
        C.log(f"[mx] {fam:13s} base {float(met.mean()):+.2f} top head {int(d.abs().argmax())//C.H} "
              f"L{int(d.abs().argmax())//C.H}H{int(d.abs().argmax())%C.H} {float(d.abs().max()):+.3f}")
    con.executemany("INSERT INTO head_profile12 VALUES (?,?,?,?)", rows)
    con.execute("DROP TABLE IF EXISTS head_spec12")
    con.execute("CREATE TABLE head_spec12 (layer INT, head INT, n_fam_top5 INT, best_family TEXT, best_dla REAL, "
                "mean_abs REAL, spec REAL)")
    spec = []
    for l in range(C.L):
        for h in range(C.H):
            v = [r[3] for r in rows if r[1] == l and r[2] == h]
            fams = [r[0] for r in rows if r[1] == l and r[2] == h]
            if not v:
                continue
            a = torch.tensor(v)
            tot = float(a.abs().sum()) + 1e-12
            p = (a.abs() / tot)
            ent = float(-(p.clamp_min(1e-12).log() * p).sum())
            spec.append((l, h, 0, fams[int(a.abs().argmax())], float(a[abs(a).argmax()]),
                         float(a.abs().mean()), 1.0 - ent / math.log(len(v))))
    spec.sort(key=lambda r: -r[6])
    con.executemany("INSERT INTO head_spec12 VALUES (?,?,?,?,?,?,?)", spec)
    con.commit()
    C.log("[mx] most specialised heads: " + ", ".join(f"L{r[0]}H{r[1]}({r[3]},{r[6]:.2f})" for r in spec[:8]))


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = load_pairs(con, tok)
    if stage in ("patch", "all"):
        stage_patch(model, tok, con, pairs)
    if stage in ("switch", "all"):
        stage_switch(model, con, pairs)
    if stage in ("neuron", "all"):
        stage_neuron(model, con, pairs)
    if stage in ("matrix", "all"):
        stage_matrix(model, con, pairs)
    C.log(f"[a12] stage {stage} done")


if __name__ == "__main__":
    main()
