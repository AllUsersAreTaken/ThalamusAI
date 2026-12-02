"""Part 31 -- the 4-shot binding cell, priced the way a wrapper would use it.

Part 30 priced both applications on the 0-shot cells and left the binding
4-shot cell unmeasured.  This part measures it alone, per cell and per prompt
prefix (the 4-shot demo prefix), and it fixes the one number Part 30 could
not defend: the exit wrapper's speedup was a *prefill-shaped* forward at
B = 8, T = 14, not a decode step.  Here the wrapper is timed where it would
be used: one KV-cached decode step at batch 1.

The cell (Part 30's quote): binding 4-shot, base 0.685, oracle 0.795.

  A. calib.  One scalar (a Yes-No threshold) fitted on held-out margins.
     Pools of 100 and 200 mirrored pairs; the curve offers k pairs (2k
     margins) and `all` is the whole fit fold.  For a 200-pair pool the
      100-pair fit is literal: 100 pairs fit, 100 pairs tested.
     Report per fold, so a 1.5 pp difference can be read against noise.

  B. exit.  A closed-form head on the read-position state entering depths
     8-16, fitted on even pairs and tested on odd (the `own` column), plus
     both shot-count transfers (fit 0-shot, test 4-shot and the reverse) as
     the shot-invariance null.

  C. decode.  The wrapper as deployed: prefill a 4-shot binding prompt,
     then one token per step with a real KV cache, B = 1.  Full decode step
     (28 layers + final norm + lm_head) vs the wrapper (layers 0..d-1 + the
     head read, no lm_head).  The truncated forward is built from the
     model's own layers and norm, and its state is checked against the
     state captured in a full forward with the same cache.

Nothing is trained, nothing is patched permanently; every fitted number is
a closed-form ridge on half the mirrored pairs.  Timing is this one RTX
4060, medians of CUDA events, and it is decode-shaped only here.

  python harness/cx_bind4.py --stage calib --n 200
  python harness/cx_bind4.py --stage exit --n 200
  python harness/cx_bind4.py --stage decode --n 200
"""

from __future__ import annotations

import copy
import json
import sqlite3
import time

import numpy as np
import torch

import cx_common as C
import cx_cmp as K
import cx_probe as P
import cx_apply as A
import cx_triage as T

DEPTHS = (8, 10, 12, 14, 16)           # exit depths asked for
STEPS = (1, 8, 10, 12, 14, 16, 27)       # depths in the decode layer fit
KS = (1, 2, 5, 10, 25, 50)               # fit-fold pairs offered to the scalar
N100 = 100                              # the small pool, and the transfer pool
DECODE_STEPS = 24                       # timed decode steps per depth
HEAD_OUT = 2                            # the wrapper's head is 1024 -> 2


# ---------------------------------------------------------------- A. calib


def curve(ms, g, p, ks=KS):
    """Held-out accuracy of one threshold fitted on k balanced pairs.

    k = None is every pair of the fit fold: on a 200-pair pool that is the
    literal 100-pairs-fit / 100-pairs-test deployment.  Each fold is
    reported, not just the mean, because the fold difference is the noise
    the 30-part record cannot resolve.
    """
    folds = [(p % 2 == 0, p % 2 != 0), (p % 2 != 0, p % 2 == 0)]
    out = []
    for k in list(ks) + [None]:
        accs, thrs, labels = [], [], []
        for tr, te in folds:
            trp = np.unique(p[tr])
            if k is None:
                pick = tr
            else:
                kk = min(k, len(trp))
                chosen = trp[:: max(1, len(trp) // kk)][:kk]
                pick = tr & np.isin(p, chosen)
            acc, thr = P.honest_cut(ms[pick], g[pick], ms[te], g[te])
            accs.append(float(acc))
            thrs.append(float(thr))
            labels.append(int(pick.sum()))
        out.append(dict(pairs=k, labels=int(round(float(np.mean(labels)))),
                        acc=round(float(np.mean(accs)), 3),
                        folds=[round(a, 3) for a in accs],
                        thr=[round(t, 2) for t in thrs]))
    return out


def calib_stage(tok, model, n, yes, no):
    """The scalar, on binding 4-shot, at two pool sizes."""
    rows = []
    for pool_n in sorted({N100, n}):
        t0 = time.time()
        items, ms, g, p, _, _ = A.scan_pool(tok, model, "binding", pool_n, 4)
        ms, g, p = np.array(ms), np.array(g), np.array(p)
        base = float(np.mean((ms > 0) == (g > 0)))
        oacc, othr = P.oracle_cut(ms, g)
        C.log(f"[calib] bind4 n={pool_n} pairs={len(items) // 2} items={len(items)} "
              f"base {base:.3f} oracle {oacc:.3f} @thr {othr:+.2f} "
              f"in {time.time() - t0:.0f}s")
        for r in curve(ms, g, p):
            r.update(pool=pool_n, base=round(base, 3), oracle=round(oacc, 3))
            rows.append(r)
            C.log(f"[calib] bind4 n={pool_n} {r['labels']:3d} labels "
                  f"({r['pairs']} pairs) acc {r['acc']:.3f} folds {r['folds']} "
                  f"thr {r['thr']}")
        # in-sample ceiling: the same threshold fitted on the test fold itself
        inacc, inthr = P.honest_cut(ms, g, ms, g)
        C.log(f"[calib] bind4 n={pool_n} in-sample all-pairs fit {inacc:.3f} "
              f"@thr {inthr:+.2f} (optimistic)")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS bind4_curve (n INT, pairs INT, labels INT, "
                "fold INT, acc REAL, thr REAL, base REAL, oracle REAL)")
    con.execute("DELETE FROM bind4_curve")
    for r in rows:
        for f in (0, 1):
            con.execute("INSERT INTO bind4_curve VALUES (?,?,?,?,?,?,?,?)",
                        (r["pool"], r["pairs"], r["labels"], f, r["folds"][f],
                         r["thr"][f], r["base"], r["oracle"]))
    con.commit()
    p = C.ROOT / "logs" / f"cx_bind4_calib_n{n}.json"
    p.write_text(json.dumps(dict(n=n, cell="binding", shots=4, rows=rows), indent=1))
    C.log(f"[calib] -> {p.relative_to(C.ROOT)}")


# ---------------------------------------------------------------- B. exit


def normed(model, X):
    """The final norm of a captured state: what a truncated forward returns."""
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X)).to("cuda")
        return model.model.norm(x).float().cpu().numpy()


def build_small(model, d):
    """A model that runs exactly layers 0..d-1, sharing the real modules."""
    with torch.device("meta"):
        small = type(model.model)(model.config)
    small.embed_tokens = model.model.embed_tokens
    small.layers = torch.nn.ModuleList(list(model.model.layers[:d]))
    small.norm = model.model.norm
    small.rotary_emb = model.model.rotary_emb
    small.gradient_checkpointing = False
    left = [name for name, par in small.named_parameters() if par.is_meta]
    if left:
        raise SystemExit(f"depth {d}: meta tensors left: {left[:4]}")
    small.eval()
    return small


def fit(X, g):
    return P.ridge(X, g, 1.0 * len(X))


def test(X, m, g):
    return float(np.mean((P.score(X, m) > 0) == (g > 0)))


def own_acc(X, g, p):
    """Fitted on even pairs, tested on odd, and the reverse; mean of folds."""
    accs = []
    for f in (0, 1):
        tr, te = p % 2 == f, p % 2 != f
        mu, sd, w = P.ridge(X[tr], g[tr], 1.0 * int(tr.sum()))
        accs.append(float(np.mean((P.score(X, (mu, sd, w), te) > 0) == (g[te] > 0))))
    return float(np.mean(accs)), [round(a, 3) for a in accs]


def exit_stage(tok, model, n, yes, no):
    """Does a 4-shot binding head exist early, and is it shot-invariant?"""
    items4, ms4, g4, p4, _, _ = A.scan_pool(tok, model, "binding", n, 4)
    ms4, g4, p4 = np.array(ms4), np.array(g4), np.array(p4)
    base4 = float(np.mean((ms4 > 0) == (g4 > 0)))
    o4, t4 = P.oracle_cut(ms4, g4)
    items0, ms0, g0, p0, _, _ = A.scan_pool(tok, model, "binding", N100, 0)
    ms0, g0, p0 = np.array(ms0), np.array(g0), np.array(p0)
    base0 = float(np.mean((ms0 > 0) == (g0 > 0)))
    o0, _ = P.oracle_cut(ms0, g0)
    C.log(f"[exit] binding 4-shot n={len(items4)} base {base4:.3f} oracle {o4:.3f} "
          f"@thr {t4:+.2f} | 0-shot n={len(items0)} base {base0:.3f} oracle {o0:.3f}")

    t0 = time.time()
    ms4b, cap4 = P.scan(model, items4, yes, no, layers=DEPTHS)
    drift = float(np.abs(np.array(ms4b) - ms4).max())
    ms0b, cap0 = P.scan(model, items0, yes, no, layers=DEPTHS)
    drift0 = float(np.abs(np.array(ms0b) - ms0).max())
    C.log(f"[exit] captured depths {DEPTHS} in {time.time() - t0:.0f}s; "
          f"margin drift 4-shot {drift:.2e}, 0-shot {drift0:.2e}")
    B4 = {d: normed(model, cap4[d]) for d in DEPTHS}
    B0 = {d: normed(model, cap0[d]) for d in DEPTHS}

    # The wrapper's state: layers 0..d-1 then the final norm, in a real
    # truncated forward.  It must equal the norm of the state the full
    # forward reaches at layer d's input, and the head is fitted on that.
    ids, mask, last = K.batched(items4[:25])
    ar = torch.arange(ids.shape[0], device="cuda")
    checks = {}
    for d in DEPTHS:
        small = build_small(model, d)
        with torch.no_grad():
            enc = small(input_ids=ids, attention_mask=mask, use_cache=False)
        got = enc.last_hidden_state[ar, last]
        ref = torch.from_numpy(np.ascontiguousarray(B4[d][: ids.shape[0]])).to("cuda")
        checks[d] = float((got - ref).abs().max() / ref.abs().max())
        C.log(f"[exit] depth {d:02d} truncated(0..{d - 1}) + norm vs norm of captured "
              f"full-forward state: max rel diff {checks[d]:.2e}")

    # The even/odd partition is *not* an item split here: pair index sets the
    # query symbol (even asks p/r, odd asks q/s), so it is a symbol-slot split.
    # Random pair-halves are the primary protocol; the parity column stays so
    # the size of that confound is on the record.
    rng = np.random.default_rng(31)
    pairs4 = np.unique(p4)
    rows = []
    for d in DEPTHS:
        own_p, folds = own_acc(B4[d], g4, p4)
        rand = []
        for _ in range(REPS):
            perm = rng.permutation(pairs4)
            h = len(perm) // 2
            for a in (perm[:h], perm[h:]):
                tr = np.isin(p4, a)
                rand.append(test(B4[d][~tr], fit(B4[d][tr], g4[tr]), g4[~tr]))
        r = np.array(rand)
        own_r = round(float(r.mean()), 3)
        m4 = fit(B4[d], g4)
        to0 = test(B0[d], m4, g0)          # fitted on 4-shot, applied to 0-shot
        to4 = test(B4[d], fit(B0[d], g0), g4)  # fitted on 0-shot, applied to 4-shot
        o4d, _ = P.oracle_cut(ms4, g4)
        rows.append(dict(depth=d, own_random=own_r, own_sd=round(float(r.std(ddof=1)), 3),
                         own_parity=round(own_p, 3), folds=folds,
                         base=round(base4, 3), oracle=round(o4d, 3),
                         to0=round(to0, 3), to4=round(to4, 3),
                         match=checks[d]))
        C.log(f"[exit] bind4 depth {d:02d} random halves {own_r:.3f} "
              f"(sd {r.std(ddof=1):.3f}, range [{r.min():.3f}, {r.max():.3f}]) "
              f"| parity split {own_p:.3f} folds {folds} (base {base4:.3f}, "
              f"oracle {o4d:.3f}) | 4-shot->0-shot {to0:.3f} 0-shot->4-shot {to4:.3f}")

    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS bind4_exit")
    con.execute("CREATE TABLE bind4_exit (n INT, depth INT, own_random REAL, own_sd REAL, "
                "own_parity REAL, base REAL, oracle REAL, to0 REAL, to4 REAL, match REAL)")
    for r in rows:
        con.execute("INSERT INTO bind4_exit VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (len(items4), r["depth"], r["own_random"], r["own_sd"],
                     r["own_parity"], r["base"], r["oracle"], r["to0"], r["to4"],
                     r["match"]))
    con.commit()
    p = C.ROOT / "logs" / f"cx_bind4_exit_n{n}.json"
    p.write_text(json.dumps(dict(n=n, cell="binding", shots=4, items=len(items4),
                                 base=round(base4, 3), oracle=round(o4, 3),
                                 base0=round(base0, 3), oracle0=round(o0, 3),
                                 items0=len(items0), rows=rows, checks=checks),
                            indent=1))
    C.log(f"[exit] -> {p.relative_to(C.ROOT)}")


# ---------------------------------------------------------------- B'. reps

REPS = 10


def reps_stage(tok, model, n, yes, no):
    """The same fits over random pair-halves, so a fold artifact cannot pass.

    The fixed even/odd partition is one sample of the pair set.  If the head
    at a depth is real, random halves land on the same accuracy; if a depth
    is riding one lucky partition, the spread across halves shows it.
    """
    items, ms, g, p, _, _ = A.scan_pool(tok, model, "binding", n, 4)
    ms, g, p = np.array(ms), np.array(g), np.array(p)
    base = float(np.mean((ms > 0) == (g > 0)))
    oacc, _ = P.oracle_cut(ms, g)
    _, cap = P.scan(model, items, yes, no, layers=DEPTHS)
    B = {d: normed(model, cap[d]) for d in DEPTHS}
    pairs = np.unique(p)
    rng = np.random.default_rng(31)
    rows = []
    for d in DEPTHS:
        accs = []
        for _ in range(REPS):
            perm = rng.permutation(pairs)
            h = len(perm) // 2
            for a, b in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
                tr = np.isin(p, a)
                accs.append(test(B[d][~tr], fit(B[d][tr], g[tr]), g[~tr]))
        a = np.array(accs)
        rows.append(dict(depth=d, mean=round(float(a.mean()), 3),
                         sd=round(float(a.std(ddof=1)), 3),
                         lo=round(float(a.min()), 3), hi=round(float(a.max()), 3)))
        C.log(f"[reps] bind4 depth {d:02d} mean {a.mean():.3f} sd {a.std(ddof=1):.3f} "
              f"range [{a.min():.3f}, {a.max():.3f}] over {len(a)} half-splits")
    # the scalar on the same random halves, at every labelled-pair count the
    # curve uses; the parity curve in `calib` is a symbol split, so this is the
    # unbiased version of the same measurement
    sc = {}
    for k in list(KS) + [100]:
        accs = []
        for _ in range(REPS):
            perm = rng.permutation(pairs)
            h = len(perm) // 2
            for a in (perm[:h], perm[h:]):
                fitp = a[: min(k, len(a))]
                tr = np.isin(p, fitp)
                te = ~np.isin(p, a)
                acc, _ = P.honest_cut(ms[tr], g[tr], ms[te], g[te])
                accs.append(float(acc))
        c = np.array(accs)
        sc[k] = dict(mean=round(float(c.mean()), 3), sd=round(float(c.std(ddof=1)), 3),
                     lo=round(float(c.min()), 3), hi=round(float(c.max()), 3))
        C.log(f"[reps] bind4 scalar {k} pairs fit: mean {c.mean():.3f} "
              f"sd {c.std(ddof=1):.3f} range [{c.min():.3f}, {c.max():.3f}]")
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS bind4_reps (n INT, kind TEXT, key INT, "
                "mean REAL, sd REAL, lo REAL, hi REAL, base REAL, oracle REAL)")
    con.execute("DELETE FROM bind4_reps")
    for r in rows:
        con.execute("INSERT INTO bind4_reps VALUES (?,?,?,?,?,?,?,?,?)",
                    (len(items), "head", r["depth"], r["mean"], r["sd"], r["lo"],
                     r["hi"], round(base, 3), round(oacc, 3)))
    for k, v in sc.items():
        con.execute("INSERT INTO bind4_reps VALUES (?,?,?,?,?,?,?,?,?)",
                    (len(items), "scalar", k, v["mean"], v["sd"], v["lo"], v["hi"],
                     round(base, 3), round(oacc, 3)))
    con.commit()
    pj = C.ROOT / "logs" / f"cx_bind4_reps_n{n}.json"
    pj.write_text(json.dumps(dict(n=n, items=len(items), base=round(base, 3),
                                  oracle=round(oacc, 3), reps=REPS, heads=rows,
                                  scalar=sc), indent=1))
    C.log(f"[reps] -> {pj.relative_to(C.ROOT)}")


# ---------------------------------------------------------------- C. decode


def timed(fn, pristine, warmup=3, repeats=DECODE_STEPS):
    """Median CUDA-event time of one step; the cache copy is outside the events."""
    def once():
        c = copy.deepcopy(pristine)
        torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn(c)
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b)

    for _ in range(warmup):
        once()
    return float(np.median([once() for _ in range(repeats)]))


def timed_many(fns, pristine, warmup=3, rounds=DECODE_STEPS):
    """Interleaved medians: every step is measured once per round.

    Measuring one depth back to back lets a clock or thermal drift land on
    that depth alone (the smoke run put depth 10 1.2 ms above the line
    through depths 8 and 12).  Round-robin makes drift common-mode.
    """
    def once(fn):
        c = copy.deepcopy(pristine)
        torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn(c)
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b)

    for _ in range(warmup):
        for fn in fns:
            once(fn)
    out = [[] for _ in fns]
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            out[i].append(once(fn))
    return [float(np.median(v)) for v in out]


def decode_stage(tok, model, n, yes, no):
    """The wrapper on a KV-cached decode step at batch 1, where it is used."""
    items, _, _, _, _, _ = A.scan_pool(tok, model, "binding", n, 4)
    item = items[0]
    ids = torch.tensor([item["ids"]], device="cuda")
    mask = torch.ones_like(ids)
    box = {}
    hl = model.lm_head.register_forward_pre_hook(
        lambda m, inp: box.__setitem__("x", inp[0][:, -1:].clone()))
    with torch.no_grad():
        pre = model(input_ids=ids, attention_mask=mask, use_cache=True)
    hl.remove()
    cache = pre.past_key_values
    Tp = ids.shape[1]
    nxt = int(pre.logits[0, -1].argmax())
    am = torch.ones((1, Tp + 1), dtype=torch.long, device="cuda")
    tok1 = torch.tensor([[nxt]], device="cuda")
    C.log(f"[decode] batch 1, prefill T={Tp} tokens, one decode step at cache "
          f"T={Tp}, next token {nxt}")

    W = torch.randn(C.D, HEAD_OUT, device="cuda")
    smalls = {d: build_small(model, d) for d in STEPS}

    def full_step(c):
        return model(input_ids=tok1, attention_mask=am,
                     past_key_values=c, use_cache=True)

    def wrap_step(c, small):
        enc = small(input_ids=tok1, attention_mask=am,
                    past_key_values=c, use_cache=True)
        return enc.last_hidden_state[0, -1] @ W

    fns = [full_step] + [lambda c, s=smalls[d]: wrap_step(c, s) for d in STEPS]
    times = timed_many(fns, cache)
    full_ms = times[0]
    parts = list(zip(STEPS, times[1:]))
    C.log(f"[decode] full decode step {full_ms:.2f} ms")

    # the vocabulary read at decode shape: one (1, 1, 1024) row against
    # 151,936 rows, i.e. the read an exit head replaces at every step
    vocab_ms = A.median_ms(lambda: model.lm_head(box["x"]))
    head_ms = A.median_ms(lambda: box["x"][0, 0] @ W)
    C.log(f"[decode] lm_head at (1,1,{C.D}): {vocab_ms:.2f} ms "
          f"({vocab_ms / full_ms:.3f} of the step); head read {head_ms * 1000:.1f} us")

    rows = []
    for d, t_ms in parts:
        if d in DEPTHS:
            saving = 1.0 - t_ms / full_ms
            rows.append(dict(depth=d, full_ms=round(full_ms, 2),
                             trunc_ms=round(t_ms, 2), saving=round(saving, 3),
                             layer_frac=round(d / C.L, 3)))
            C.log(f"[decode] depth {d:02d}: full {full_ms:.2f} ms, wrapper "
                  f"{t_ms:.2f} ms, saving {saving:.3f} (layer fraction "
                  f"{d / C.L:.3f}), speedup {full_ms / t_ms:.2f}x")

    # cache-path check at the middle depth: the wrapper's state must be the
    # norm of the state the full step reaches at layer d, with the same cache
    got = {}
    d = DEPTHS[len(DEPTHS) // 2]
    h = model.model.layers[d].register_forward_pre_hook(
        lambda m, inp: got.__setitem__("x", inp[0][:, -1].clone()))
    with torch.no_grad():
        model(input_ids=tok1, attention_mask=am,
              past_key_values=copy.deepcopy(cache), use_cache=True)
    h.remove()
    with torch.no_grad():
        enc = build_small(model, d)(input_ids=tok1, attention_mask=am,
                                    past_key_values=copy.deepcopy(cache),
                                    use_cache=True)
    ref = model.model.norm(got["x"])
    match = float((enc.last_hidden_state[:, -1] - ref).abs().max() / ref.abs().max())
    C.log(f"[decode] depth {d:02d} cached: wrapper vs full-forward state, "
          f"max rel diff {match:.2e}")

    # per-layer cost of a decode step, from the linear part of depth vs time
    x = np.array([p[0] for p in parts], dtype=float)
    y = np.array([p[1] for p in parts], dtype=float)
    slope, icept = np.polyfit(x, y, 1)
    pred = slope * x + icept
    rms = float(np.sqrt(np.mean((y - pred) ** 2)))
    C.log(f"[decode] step(d) = {icept:.2f} ms + {slope:.3f} ms/layer over {STEPS} "
          f"(rms {rms:.2f} ms); lm_head {vocab_ms:.2f} ms is the remaining "
          f"variable read")
    # bandwidth: one layer's fp32 weights divided by the measured per-layer time
    per_layer_mb = (4 * C.D * C.D + 3 * C.D * C.I) * 4 / 1e6
    gbs = per_layer_mb / slope
    C.log(f"[decode] one layer reads {per_layer_mb:.1f} MB; at {slope:.3f} ms "
          f"that is {gbs:.0f} GB/s, against 272 GB/s peak on this card")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS bind4_decode (depth INT, batch INT, "
                "t_past INT, full_ms REAL, trunc_ms REAL, saving REAL, "
                "layer_frac REAL, head_us REAL, match REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS bind4_layerfit (kind TEXT, batch INT, "
                "per_layer_ms REAL, fixed_ms REAL, rms REAL, per_layer_mb REAL, "
                "gbs REAL, full_ms REAL, vocab_ms REAL)")
    con.execute("DELETE FROM bind4_decode")
    con.execute("DELETE FROM bind4_layerfit")
    for r in rows:
        con.execute("INSERT INTO bind4_decode VALUES (?,?,?,?,?,?,?,?,?)",
                    (r["depth"], 1, Tp, r["full_ms"], r["trunc_ms"], r["saving"],
                     r["layer_frac"], round(head_ms * 1000, 1), match))
    con.execute("INSERT INTO bind4_layerfit VALUES (?,?,?,?,?,?,?,?,?)",
                ("decode", 1, round(float(slope), 3), round(float(icept), 2),
                 round(rms, 2), round(per_layer_mb, 1), round(float(gbs), 0),
                 round(full_ms, 2), round(vocab_ms, 2)))
    con.commit()
    p = C.ROOT / "logs" / f"cx_bind4_decode_n{n}.json"
    p.write_text(json.dumps(dict(n=n, batch=1, t_past=Tp, full_ms=round(full_ms, 2),
                                 vocab_ms=round(vocab_ms, 2),
                                 head_us=round(head_ms * 1000, 1), rows=rows,
                                 parts=[(d, round(t, 2)) for d, t in parts],
                                 slope=round(float(slope), 3),
                                 fixed=round(float(icept), 2), rms=round(rms, 2),
                                 per_layer_mb=round(per_layer_mb, 1),
                                 gbs=round(float(gbs), 0), match=match), indent=1))
    C.log(f"[decode] -> {p.relative_to(C.ROOT)}")


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 200)
    if C.next_arg("--smoke") is not None:
        n = 20
    stage = C.next_arg("--stage") or "calib"
    _, yes, no = T.build(tok, 1, 4)
    model.eval()
    C.log(f"[bind4] stage={stage} n={n} depths={DEPTHS}")
    if stage == "calib":
        calib_stage(tok, model, n, yes, no)
    elif stage == "exit":
        exit_stage(tok, model, n, yes, no)
    elif stage == "reps":
        reps_stage(tok, model, n, yes, no)
    elif stage == "decode":
        decode_stage(tok, model, n, yes, no)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
