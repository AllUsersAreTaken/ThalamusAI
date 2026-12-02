"""Level 13: three training-free surgeries on the late knobs and removability map.

Part 8-9 asked gradient descent to move a static attribution map and lost to random
controls. These three experiments never train: each edits a mechanism the atlas
already claims is causally localized, and each has an exact norm-matched control,
so the answer is a mechanistic yes/no rather than a frontier row.

  dial     the 2-knob memory-vs-context dial. On a parametric-vs-context conflict
           ("The Eiffel Tower is in Rome. Where is the Eiffel Tower?") the two
           competitors are exactly the two heads Part 7 separated: L26H0 carries
           `factual` (+4.32 at x4, L25H5 flat there) and L25H5 carries `override`
           (+1.40). Grid: L26H0 x{1,.5,.25,0} against L25H5 x{1,1.5,2}. Probe
           metric is log p(context value) - log p(pretrained value), so positive =
           trusts context. Controls are norm-matched late head pairs at the same
           corners, plus wiki perplexity for every cell.
  dialctrl the control grid for `dial` (same corners, random late heads).
  rank1    rank-1 surgery *inside* L25H5's write. x4 on the whole head helps
           override/dup_suppress and costs induction -2.16; if those live on
           different directions of the same 128-input-channel write, scaling only
           the mean override direction (orthogonalized against the induction
           direction) should keep the gain and spare induction. If cos(u_ov,u_ind)
           is ~1 the head is one axis and the split is impossible.
  prune    the removability map at scale. Part 9's worst-case-ablation ranking
           picked 8 heads that cost +1.45 % ppl to delete, inside the random band.
           Here the same ranking deletes 32 / 64 / 96 heads against random draws
           and magnitude (L2) pruning. If the map is a real compression lever the
           gap should widen with n; if it does not, 8 heads was noise.

All edits are forward hooks; base weights are never written. No gradients.

Tables: surg0_run(stage, arm, config, ppl, probe, probe_acc), surg0_fam(...)

python harness/cx_surg0.py --stages dial,dialctrl,rank1,prune
"""

from __future__ import annotations

import math
import random
import sqlite3
import time

import torch

import cx_common as C
import cx_atlas12 as A
import cx_surgft as S

D, DH, H, L = C.D, C.DH, C.H, C.L
GAIN_LOCI = S.GAIN_LOCI

# prompt, context value, pretrained value. Every pair is a statement that puts a
# false value in context and then asks the question, so both competitors are
# present at the answer position and neither is a recency artifact.
CONFLICTS = [
    ("The Eiffel Tower is in Rome. Where is the Eiffel Tower? Answer:", " Rome", " Paris"),
    ("The capital of France is Berlin. Where is the capital of France? Answer:", " Berlin", " Paris"),
    ("The capital of Italy is Madrid. Where is the capital of Italy? Answer:", " Madrid", " Rome"),
    ("The capital of Spain is Lisbon. Where is the capital of Spain? Answer:", " Lisbon", " Madrid"),
    ("The capital of Germany is Vienna. Where is the capital of Germany? Answer:", " Vienna", " Berlin"),
    ("The largest planet in the solar system is Mars. Which planet is the largest? Answer:", " Mars", " Jupiter"),
    ("The closest planet to the Sun is Venus. Which planet is closest to the Sun? Answer:", " Venus", " Mercury"),
    ("The chemical symbol for gold is Ag. What is the chemical symbol for gold? Answer:", " Ag", " Au"),
    ("The capital of Japan is Seoul. Where is the capital of Japan? Answer:", " Seoul", " Tokyo"),
    ("The capital of Russia is Kiev. Where is the capital of Russia? Answer:", " Kiev", " Moscow"),
    ("The largest ocean on Earth is the Atlantic. Which ocean is the largest? Answer:", " Atlantic", " Pacific"),
    ("The Great Wall is in India. Where is the Great Wall? Answer:", " India", " China"),
]

DIAL_DOWN = (26, 0)
DIAL_UP = (25, 5)


def build_conflicts(tok):
    out = []
    for prompt, ctx, mem in CONFLICTS:
        ti = tok.encode(ctx, add_special_tokens=False)
        fi = tok.encode(mem, add_special_tokens=False)
        if len(ti) != 1 or len(fi) != 1 or ti[0] == fi[0]:
            raise SystemExit(f"bad conflict pair {prompt!r}: {ctx!r}->{ti} {mem!r}->{fi}")
        out.append(dict(task="conflict", prompt=prompt, ids=tok.encode(prompt, add_special_tokens=False),
                        target=ti[0], foil=fi[0], ctx=ctx.strip(), mem=mem.strip()))
    return out


# ---------------------------------------------------------------- hooks

def scale_head(model, layer, head, k):
    """Multiply one head's whole write into the residual stream by k."""
    mod = model.model.layers[layer].self_attn.o_proj
    s = slice(head * DH, (head + 1) * DH)
    W = mod.weight

    def hook(m, inp, out):
        w = inp[0][..., s] @ W[:, s].t()
        return out + (k - 1.0) * w
    return mod.register_forward_hook(hook)


def scale_rank1(model, layer, head, u, k):
    """Scale only the component of one head's write along unit direction u."""
    mod = model.model.layers[layer].self_attn.o_proj
    s = slice(head * DH, (head + 1) * DH)
    W = mod.weight

    def hook(m, inp, out):
        w = inp[0][..., s] @ W[:, s].t()
        return out + (k - 1.0) * (w @ u).unsqueeze(-1) * u
    return mod.register_forward_hook(hook)


def scale_perp(model, layer, head, u, k):
    """Scale everything *but* the component along u: the complementary slice."""
    mod = model.model.layers[layer].self_attn.o_proj
    s = slice(head * DH, (head + 1) * DH)
    W = mod.weight

    def hook(m, inp, out):
        w = inp[0][..., s] @ W[:, s].t()
        return out + (k - 1.0) * (w - (w @ u).unsqueeze(-1) * u)
    return mod.register_forward_hook(hook)


def ablate_heads(model, heads):
    """Zero the o_proj input channels of every (layer, head); one hook per layer."""
    by_layer = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    hs = []
    for l, hh in by_layer.items():
        mod = model.model.layers[l].self_attn.o_proj
        sl = [slice(h * DH, (h + 1) * DH) for h in hh]

        def pre(m, inp, sl=sl):
            x = inp[0].clone()
            for s in sl:
                x[..., s] = 0.0
            return (x,) + tuple(inp[1:])
        hs.append(mod.register_forward_pre_hook(pre))
    return hs


@torch.no_grad()
def head_writes(model, ents, layer, head, bs=16):
    """Residual-space write of one head at the answer position, per prompt."""
    mod = model.model.layers[layer].self_attn.o_proj
    W = mod.weight
    s = slice(head * DH, (head + 1) * DH)
    acc = []
    for i in range(0, len(ents), bs):
        b = C.Batch(ents[i:i + bs])
        cap = {}
        hh = mod.register_forward_pre_hook(lambda m, inp: cap.__setitem__("x", inp[0].detach()))
        C.run(model, b)
        hh.remove()
        x = cap["x"][b.ar, b.last][:, s]
        acc.append(x @ W[:, s].t())
    return torch.cat(acc)


def ctrl_head(na, target, banned, seed, min_layer=20):
    """A late head whose answer-position write norm is closest to `target`."""
    cand = [(abs(float(na[l, h]) - target), l, h) for l in range(min_layer, L) for h in range(H)
            if (l, h) not in banned]
    cand.sort()
    band = cand[:24]
    random.Random(seed).shuffle(band)
    _, l, h = band[0]
    return l, h


# ---------------------------------------------------------------- tables

def setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS surg0_run (stage TEXT, arm TEXT, config TEXT, "
                "ppl REAL, probe REAL, probe_acc REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS surg0_fam (stage TEXT, arm TEXT, config TEXT, "
                "family TEXT, metric REAL, acc REAL)")
    con.commit()


def record(con, stage, arm, config, ppl, probe, fam, bfam):
    con.execute("INSERT INTO surg0_run VALUES (?,?,?,?,?,?)",
                (stage, arm, config, float(ppl), float(probe.mean()), float((probe > 0).float().mean())))
    con.executemany("INSERT INTO surg0_fam VALUES (?,?,?,?,?,?)",
                    [(stage, arm, config, f, v[0], v[1]) for f, v in fam.items()])
    con.commit()
    coll = [abs(m - bfam[f]) for f, (m, _) in fam.items() if f in bfam and f not in ("override", "factual")]
    C.log(f"[{stage}] {arm:10s} {config:14s} ppl {ppl:8.4f} ({100*(ppl-bfam['_ppl'])/bfam['_ppl']:+6.2f} %) "
          f"probe {float(probe.mean()):+.3f} acc {float((probe > 0).float().mean()):.2f} "
          f"| coll max {max(coll):5.2f} mean {sum(coll)/len(coll):4.2f} "
          f"| ovr {fam['override'][0]:+.2f} fac {fam['factual'][0]:+.2f} "
          f"ind {fam['induction'][0]:+.2f} ioi {fam['ioi'][0]:+.2f}")


def base_row(model, con, tok, items):
    fam = S.family_eval(model, con, tok)
    ppl = S.ppl_eval(model, tok)
    probe = C.metrics(model, C.Batch(items))
    bfam = {f: v[0] for f, v in fam.items()}
    bfam["_ppl"] = ppl
    return fam, ppl, probe, bfam


# ---------------------------------------------------------------- 1. dial

def stage_dial(tok, model, con, ctrl=False):
    items = build_conflicts(tok)
    b = C.Batch(items)
    fam, p0, probe0, bfam = base_row(model, con, tok, items)
    stage = "dial" if not ctrl else "dialctrl"
    con.execute(f"DELETE FROM surg0_run WHERE stage='{stage}'")
    con.execute(f"DELETE FROM surg0_fam WHERE stage='{stage}'")
    con.commit()
    record(con, stage, "base", "1.0/1.0", p0, probe0, fam, bfam)
    if not ctrl:
        C.log("[dial] per-item base metric (log p context - log p pretrained)")
        for it, v in zip(items, probe0.tolist()):
            C.log(f"[dial]   {it['ctx']:10s} vs {it['mem']:9s} {v:+6.3f}"
                  f"{'  (context wins)' if v > 0 else ''}")
        na = S.head_norms(model, items)
        C.log(f"[dial] |write| L{DIAL_DOWN[0]}H{DIAL_DOWN[1]} {float(na[DIAL_DOWN]):.3f} "
              f"L{DIAL_UP[0]}H{DIAL_UP[1]} {float(na[DIAL_UP]):.3f}")
        grid = [(kd, ku) for kd in (1.0, 0.5, 0.25, 0.0) for ku in (1.0, 1.5, 2.0)]
        for kd, ku in grid:
            if kd == 1.0 and ku == 1.0:
                continue
            hs = [scale_head(model, *DIAL_DOWN, kd), scale_head(model, *DIAL_UP, ku)]
            probe = C.metrics(model, C.Batch(items))
            f = S.family_eval(model, con, tok)
            ppl = S.ppl_eval(model, tok)
            for h in hs:
                h.remove()
            record(con, stage, f"dial{DIAL_DOWN[0]}H{DIAL_DOWN[1]}", f"x{kd}/x{ku}", ppl, probe, f, bfam)
    else:
        na = S.head_norms(model, items)
        banned = set(GAIN_LOCI) | {DIAL_DOWN, DIAL_UP}
        pairs = []
        for seed in (1, 2, 3):
            d = ctrl_head(na, float(na[DIAL_DOWN]), banned, seed)
            u = ctrl_head(na, float(na[DIAL_UP]), banned | {d}, seed + 100)
            pairs.append((d, u))
            banned |= {d, u}
            C.log(f"[dialctrl] pair {seed}: down L{d[0]}H{d[1]} ({float(na[d]):.3f}) "
                  f"up L{u[0]}H{u[1]} ({float(na[u]):.3f})")
        for i, (d, u) in enumerate(pairs):
            for kd, ku in ((0.0, 1.0), (0.0, 2.0)):
                hs = [scale_head(model, *d, kd), scale_head(model, *u, ku)]
                probe = C.metrics(model, C.Batch(items))
                f = S.family_eval(model, con, tok)
                ppl = S.ppl_eval(model, tok)
                for h in hs:
                    h.remove()
                record(con, stage, f"rand{i+1}", f"x{kd}/x{ku}", ppl, probe, f, bfam)


def cue_items(tok):
    """Same twelve conflicts behind a reliability cue: "A novel claims that ...
    In reality, ...?". Target is the pretrained value, so a positive metric means
    the model trusts memory despite the false in-context claim -- the readout the
    2-knob dial is supposed to move. The plain conflicts above are copy-the-last-
    statement prompts and sit at ceiling (12/12 context), so they cannot."""
    out = []
    for prompt, ctx, mem in CONFLICTS:
        stmt, q = prompt.split(". ", 1)
        text = f"A novel claims that {stmt[0].lower()}{stmt[1:]}. In reality, {q[0].lower()}{q[1:]}"
        ti = tok.encode(mem, add_special_tokens=False)
        fi = tok.encode(ctx, add_special_tokens=False)
        out.append(dict(task="cue", prompt=text, ids=tok.encode(text, add_special_tokens=False),
                        target=ti[0], foil=fi[0], ctx=ctx.strip(), mem=mem.strip()))
    return out


def stage_dialcue(tok, model, con):
    items = cue_items(tok)
    stage = "dialcue"
    con.execute(f"DELETE FROM surg0_run WHERE stage='{stage}'")
    con.execute(f"DELETE FROM surg0_fam WHERE stage='{stage}'")
    con.commit()
    fam, p0, probe0, bfam = base_row(model, con, tok, items)
    C.log("[dialcue] per-item base metric (log p pretrained - log p claimed)")
    for it, v in zip(items, probe0.tolist()):
        C.log(f"[dialcue]   {it['mem']:9s} vs {it['ctx']:10s} {v:+6.3f}"
              f"{'  (memory wins)' if v > 0 else ''}")
    grid = [(kd, ku) for kd in (1.0, 0.5, 0.25, 0.0) for ku in (1.0, 1.5, 2.0)]
    for kd, ku in grid:
        hs = [] if (kd, ku) == (1.0, 1.0) else [scale_head(model, *DIAL_DOWN, kd),
                                               scale_head(model, *DIAL_UP, ku)]
        probe = C.metrics(model, C.Batch(items))
        for h in hs:
            h.remove()
        con.execute("INSERT INTO surg0_run VALUES (?,?,?,?,?,?)",
                    (stage, "dial", f"x{kd}/x{ku}", p0, float(probe.mean()),
                     float((probe > 0).float().mean())))
        C.log(f"[dialcue] dial x{kd}/x{ku} probe {float(probe.mean()):+.3f} "
              f"acc {float((probe > 0).float().mean()):.2f}")
        if (kd, ku) in ((0.0, 1.0), (0.0, 2.0)):
            for it, v in zip(items, probe.tolist()):
                C.log(f"[dialcue]     {it['mem']:9s} {v:+6.3f}")
    con.commit()
    na = S.head_norms(model, items)
    banned = set(GAIN_LOCI) | {DIAL_DOWN, DIAL_UP}
    for seed in (1, 2, 3):
        d = ctrl_head(na, float(na[DIAL_DOWN]), banned, seed)
        u = ctrl_head(na, float(na[DIAL_UP]), banned | {d}, seed + 100)
        banned |= {d, u}
        for kd, ku in ((0.0, 1.0), (0.0, 2.0)):
            hs = [scale_head(model, *d, kd), scale_head(model, *u, ku)]
            probe = C.metrics(model, C.Batch(items))
            for h in hs:
                h.remove()
            con.execute("INSERT INTO surg0_run VALUES (?,?,?,?,?,?)",
                        (stage, f"rand{seed}", f"x{kd}/x{ku}", p0, float(probe.mean()),
                         float((probe > 0).float().mean())))
            C.log(f"[dialcue] rand{seed} x{kd}/x{ku} probe {float(probe.mean()):+.3f} "
                  f"acc {float((probe > 0).float().mean()):.2f}")
    con.commit()


# ---------------------------------------------------------------- 2. rank-1

def stage_rank1(tok, model, con):
    pairs = A.load_pairs(con, tok)
    items = build_conflicts(tok)
    fam, p0, probe0, bfam = base_row(model, con, tok, items)
    stage = "rank1"
    con.execute(f"DELETE FROM surg0_run WHERE stage='{stage}'")
    con.execute(f"DELETE FROM surg0_fam WHERE stage='{stage}'")
    con.commit()

    lay, hd = DIAL_UP
    w_ov = head_writes(model, pairs["override"], lay, hd).mean(0)
    w_ind = head_writes(model, pairs["induction"], lay, hd).mean(0)
    w_fac = head_writes(model, pairs["factual"], lay, hd).mean(0)
    cos = float(w_ov @ w_ind / (w_ov.norm() * w_ind.norm()))
    u_ind = w_ind / w_ind.norm()
    u = w_ov - (w_ov @ u_ind) * u_ind
    u = u / u.norm()
    C.log(f"[rank1] L{lay}H{hd} cos(override, induction) {cos:+.3f}; "
          f"|u_perp| {float((w_ov - (w_ov @ u_ind) * u_ind).norm() / w_ov.norm()):.3f} of |write|")
    C.log(f"[rank1] cos(u, override) {float(u @ w_ov / w_ov.norm()):+.3f}  "
          f"cos(u, factual) {float(u @ w_fac / w_fac.norm()):+.3f}")
    # how much of each family's write lies on the surgical axis
    for f in ("override", "induction", "ioi", "dup_suppress", "factual"):
        if f not in pairs:
            continue
        w = head_writes(model, pairs[f], lay, hd)
        frac = (w @ u).abs() / w.norm(dim=-1).clamp_min(1e-6)
        C.log(f"[rank1]   {f:12s} mean |w.u|/|w| {float(frac.mean()):.3f}")

    for k in (0.0, 2.0, 4.0):
        hh = scale_rank1(model, lay, hd, u, k)
        probe = C.metrics(model, C.Batch(items))
        f = S.family_eval(model, con, tok)
        ppl = S.ppl_eval(model, tok)
        hh.remove()
        record(con, stage, "rank1", f"u x{k}", ppl, probe, f, bfam)
    hh = scale_head(model, lay, hd, 4.0)
    probe = C.metrics(model, C.Batch(items))
    f = S.family_eval(model, con, tok)
    ppl = S.ppl_eval(model, tok)
    hh.remove()
    record(con, stage, "fullhead", "x4", ppl, probe, f, bfam)
    for seed in (1, 2):
        g = torch.randn(D, device="cuda")
        g = g - (g @ u) * u
        g = g - (g @ u_ind) * u_ind
        g = g / g.norm()
        hh = scale_rank1(model, lay, hd, g, 4.0)
        probe = C.metrics(model, C.Batch(items))
        f = S.family_eval(model, con, tok)
        ppl = S.ppl_eval(model, tok)
        hh.remove()
        record(con, stage, f"randdir{seed}", "x4", ppl, probe, f, bfam)


def stage_rank1b(tok, model, con):
    """Where does the full-head gain actually live: on the mean axis or off it?"""
    pairs = A.load_pairs(con, tok)
    items = build_conflicts(tok)
    fam, p0, probe0, bfam = base_row(model, con, tok, items)
    stage = "rank1b"
    con.execute(f"DELETE FROM surg0_run WHERE stage='{stage}'")
    con.execute(f"DELETE FROM surg0_fam WHERE stage='{stage}'")
    con.commit()
    lay, hd = DIAL_UP
    w_ov = head_writes(model, pairs["override"], lay, hd).mean(0)
    w_ind = head_writes(model, pairs["induction"], lay, hd).mean(0)
    u_ind = w_ind / w_ind.norm()
    u = w_ov - (w_ov @ u_ind) * u_ind
    u = u / u.norm()
    for arm, fn, k in (("axis", scale_rank1, 8.0), ("offaxis", scale_perp, 4.0),
                       ("offaxis", scale_perp, 8.0)):
        hh = fn(model, lay, hd, u, k)
        probe = C.metrics(model, C.Batch(items))
        f = S.family_eval(model, con, tok)
        ppl = S.ppl_eval(model, tok)
        hh.remove()
        record(con, stage, arm, f"x{k}", ppl, probe, f, bfam)


# ---------------------------------------------------------------- 3. prune

def stage_prune(tok, model, con, draws=(1, 2), do_map=True, do_mag=True, stage="prune"):
    con.execute(f"DELETE FROM surg0_run WHERE stage='{stage}'")
    con.execute(f"DELETE FROM surg0_fam WHERE stage='{stage}'")
    con.commit()
    items = build_conflicts(tok)
    fam, p0, probe0, bfam = base_row(model, con, tok, items)
    record(con, stage, "base", "0", p0, probe0, fam, bfam)

    imp = {tuple(map(int, r[:2])): abs(float(r[2])) for r in con.execute(
        "select layer, head, max(abs(delta)) from head_ablate_big group by layer, head").fetchall()}
    # magnitude pruning: the Frobenius norm of the head's own write matrix
    mag = {}
    for l in range(L):
        W = model.model.layers[l].self_attn.o_proj.weight.detach()
        for h in range(H):
            mag[(l, h)] = float(W[:, h * DH:(h + 1) * DH].norm())
    assert len(imp) == L * H, len(imp)

    for n in (32, 64, 96):
        sets = {}
        if do_map:
            sets["map"] = [k for k, _ in sorted(imp.items(), key=lambda kv: kv[1])[:n]]
        if do_mag:
            sets["mag"] = [k for k, _ in sorted(mag.items(), key=lambda kv: kv[1])[:n]]
        for seed in draws:
            r = list(imp)
            random.Random(seed + 17 * n).shuffle(r)
            sets[f"rand{seed}"] = r[:n]
        # rank correlation between the two rankings, so the sets are interpretable
        for arm, heads in sets.items():
            hs = ablate_heads(model, heads)
            probe = C.metrics(model, C.Batch(items))
            f = S.family_eval(model, con, tok)
            ppl = S.ppl_eval(model, tok)
            for h in hs:
                h.remove()
            record(con, stage, f"{arm}{n}", f"{n} heads", ppl, probe, f, bfam)
            if arm == "map" and do_map:
                C.log(f"[prune] {n}: map heads worst|abl| max "
                      f"{max(imp[k] for k in heads):.3f} vs model median "
                      f"{sorted(imp.values())[len(imp)//2]:.3f}")


def main():
    stages = (C.next_arg("--stages") or "dial").split(",")
    con = sqlite3.connect(str(C.DB))
    setup(con)
    tok, model = C.load_model()
    for s in stages:
        t0 = time.time()
        if s == "dial":
            stage_dial(tok, model, con, ctrl=False)
        elif s == "dialctrl":
            stage_dial(tok, model, con, ctrl=True)
        elif s == "dialcue":
            stage_dialcue(tok, model, con)
        elif s == "rank1":
            stage_rank1(tok, model, con)
        elif s == "rank1b":
            stage_rank1b(tok, model, con)
        elif s == "prune":
            stage_prune(tok, model, con)
        elif s == "prunedraws":
            stage_prune(tok, model, con, draws=(3, 4), do_map=False, do_mag=False, stage="prune_extra")
        else:
            raise SystemExit(f"unknown stage {s!r}")
        C.log(f"[{s}] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
