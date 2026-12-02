"""Part 30 -- the applications, with their price measured before they are used.

Parts 26-29 localized the circuit; each part also proposed a use for it.  This
part asks what can actually be *built* from the measurements on the frozen
checkpoint, and prices each application.  Nothing is trained: both readouts are
closed-form fits on half the mirrored pairs and are tested on the other half.

  A. Calibration patch.  Part 28 showed the 0-shot comparison cell's errors are
     a threshold placed No-ward (every 0-shot error is a gold-Yes read as No) and
     that one threshold fitted on held-out margins reaches 0.995.  A deployment
     needs two prices: how many labelled pairs that one scalar needs (a curve),
     and whether the scalar transfers across shot counts and across cells.

  B. Early exit.  Part 29 showed a fitted linear head at depth 6-10 equals the
     full model on the comparison cell.  A deployment needs two prices: does one
     head serve a second cell (a family) or must every cell fit its own head,
     and what wall-clock skipping the remaining layers actually saves here.

Stage `calib` measures the threshold curve and the transfer matrix; stage
`exit` measures the head transfer and the wall-clock of a truncated forward.
The truncated forward executes layers 0..d-1 for real and stops at layer d, and
the state it stops on is checked against the state captured in a full forward.

This is measured on one RTX 4060; every timing is hardware-specific and the
timing is a full (uncached) forward over the measured prompts, not a single
KV-cached decode step.

  python harness/cx_apply.py --stage calib --n 100
  python harness/cx_apply.py --stage exit --n 100
"""

from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import torch

import cx_common as C
import cx_cmp as K
import cx_probe as P
import cx_triage as T

DEPTHS = (6, 8, 10, 12, 16)
KS = (1, 2, 5, 10, 25)                # labelled pairs offered to the one-scalar fit
PATCH_DEPTH = 10                       # depth whose head is priced as a read
BATCH = 8                              # prompts in the timed forward


# ---------------------------------------------------------------- pools


def pool_items(tok, cell, n, shots):
    """(items, yes, no) for one measured pool; binding is filtered from T.build."""
    if cell == "binding":
        full, yes, no = T.build(tok, n, shots)
        return [it for it in full if it["cell"] in ("b_true", "b_false")], yes, no
    items, yes, no = K.pool(tok, n, shots, cell)
    return items, yes, no


def gold_of(items, yes):
    return np.array([1.0 if it["gold"] == yes else -1.0 for it in items])


def scan_pool(tok, model, cell, n, shots):
    items, yes, no = pool_items(tok, cell, n, shots)
    ms = np.array(K.margins(model, items, yes, no))
    return items, ms, gold_of(items, yes), np.array([it["pair"] for it in items]), yes, no


# ---------------------------------------------------------------- A. calib


def threshold(ms, gold):
    """One scalar: the threshold that maximises accuracy on the given margins."""
    _, thr = P.honest_cut(ms, gold, ms, gold)
    return thr


def curve(ms, gold, pairs, ks=KS):
    """Test-fold accuracy of one threshold fitted on k pairs from the fit fold.

    k = None is every fit-fold pair (the Part 28 honest cut).  k labels means
    2k margins: the deployment buys labels in balanced pairs.
    """
    folds = [(pairs % 2 == 0, pairs % 2 != 0), (pairs % 2 != 0, pairs % 2 == 0)]
    rows = []
    for k in list(ks) + [None]:
        accs, labs = [], []
        for tr, te in folds:
            trp = np.unique(pairs[tr])
            if k is None:
                pick = tr
            else:
                kk = min(k, len(trp))
                chosen = trp[:: max(1, len(trp) // kk)][:kk]
                pick = tr & np.isin(pairs, chosen)
            _, thr = P.honest_cut(ms[pick], gold[pick], ms[te], gold[te])
            accs.append(float(np.mean((ms[te] > thr) == (gold[te] > 0))))
            labs.append(int(pick.sum()))
        rows.append(dict(labels=int(round(float(np.mean(labs)))), pairs=k,
                         acc=round(float(np.mean(accs)), 3)))
    return rows


def calib_stage(tok, model, n, shots, yes, no):
    """Is the one-scalar patch cheap to fit, and where does it apply?"""
    pools = [("cmp0", "e_gt", 0), ("cmp4", "e_gt", 4),
             ("bind0", "binding", 0), ("bind4", "binding", 4)]
    data, rows, xfer = {}, [], []
    for name, cell, sh in pools:
        t0 = time.time()
        items, ms, g, p, _, _ = scan_pool(tok, model, cell, n, sh)
        data[name] = (ms, g, p)
        base = float(np.mean((ms > 0) == (g > 0)))
        oacc, _ = P.oracle_cut(list(ms), g)
        C.log(f"[calib] {name} cell={cell} s{sh} n={len(items)} base {base:.3f} "
              f"oracle {oacc:.3f} in {time.time() - t0:.0f}s")
        for r in curve(ms, g, p):
            rows.append(dict(pool=name, phase=sh, base=round(base, 3),
                             oracle=round(oacc, 3), n=len(items), **r))
            C.log(f"[calib] {name} {r['labels']:3d} labels acc {r['acc']:.3f}")

    pairs = [("cmp0", "cmp4"), ("cmp4", "cmp0"),
             ("bind0", "bind4"), ("bind4", "bind0"),
             ("cmp0", "bind0"), ("bind0", "cmp0"),
             ("cmp4", "bind4"), ("bind4", "cmp4")]
    for s, d in pairs:
        src_ms, src_g, _ = data[s]
        dst_ms, dst_g, _ = data[d]
        thr = threshold(src_ms, src_g)
        a = float(np.mean((dst_ms > thr) == (dst_g > 0)))
        b = float(np.mean((dst_ms > 0) == (dst_g > 0)))
        xfer.append(dict(src=s, dst=d, thr=round(thr, 3), acc=round(a, 3),
                         base=round(b, 3), n=len(dst_ms)))
        C.log(f"[calib] threshold {s}->{d} thr {thr:+.2f} acc {a:.3f} "
              f"(dst at thr 0: {b:.3f})")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_calib (pool TEXT, shots INT, pairs INT, "
                "labels INT, n INT, acc REAL, base REAL, oracle REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cmp_thresh (src TEXT, dst TEXT, thr REAL, "
                "acc REAL, base REAL, n INT)")
    con.execute("DELETE FROM cmp_calib")
    con.execute("DELETE FROM cmp_thresh")
    for r in rows:
        con.execute("INSERT INTO cmp_calib VALUES (?,?,?,?,?,?,?,?)",
                    (r["pool"], r["phase"], r["pairs"], r["labels"], r["n"],
                     r["acc"], r["base"], r["oracle"]))
    for r in xfer:
        con.execute("INSERT INTO cmp_thresh VALUES (?,?,?,?,?,?)",
                    (r["src"], r["dst"], r["thr"], r["acc"], r["base"], r["n"]))
    con.commit()
    p = C.ROOT / "logs" / f"cx_apply_calib_s{shots}_n{n}.json"
    p.write_text(json.dumps(dict(n=n, curve=rows, transfer=xfer,
                                 base={k: round(float(np.mean((v[0] > 0) == (v[1] > 0))), 3)
                                       for k, v in data.items()}), indent=1))
    C.log(f"[calib] -> {p.relative_to(C.ROOT)}")


# ---------------------------------------------------------------- B. exit


class StopForward(Exception):
    pass


@torch.no_grad()
def truncated(model, ids, mask, depth, last=None):
    """Run layers 0..depth-1 and stop at layer `depth`'s input.

    The stop hook doubles as the capture of the exit head's input, at each
    item's read position, so the truncated forward is the full forward minus
    the layers it did not execute; nothing is reimplemented.
    """
    got = {}
    hs = []

    def cap(mod, inp):
        x = inp[0]
        if last is None:
            got["x"] = x[:, -1].clone()
        else:
            got["x"] = x[torch.arange(x.shape[0], device=x.device), last].clone()

    def stop(mod, inp):
        raise StopForward

    hs.append(model.model.layers[depth].register_forward_pre_hook(cap))
    hs.append(model.model.layers[depth].register_forward_pre_hook(stop))
    try:
        model(input_ids=ids, attention_mask=mask, use_cache=False)
    except StopForward:
        pass
    finally:
        for h in hs:
            h.remove()
    if "x" not in got:
        raise SystemExit(f"layer {depth} was never reached")
    return got["x"]


@torch.no_grad()
def median_ms(fn, warmup=3, repeats=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def exit_stage(tok, model, n, shots, yes, no):
    """Does one exit head serve a second cell, and what does skipping cost?"""
    cmp_items, yes, no = K.pool(tok, n, shots, "e_gt")
    full, _, _ = T.build(tok, n, shots)
    bind = [it for it in full if it["cell"] in ("b_true", "b_false")]
    g_c, p_c = gold_of(cmp_items, yes), np.array([it["pair"] for it in cmp_items])
    g_b, p_b = gold_of(bind, yes), np.array([it["pair"] for it in bind])
    t0 = time.time()
    ms_c, cap_c = P.scan(model, cmp_items, yes, no, layers=DEPTHS)
    ms_b, cap_b = P.scan(model, bind, yes, no, layers=DEPTHS)
    base_c = float(np.mean((np.array(ms_c) > 0) == (g_c > 0)))
    base_b = float(np.mean((np.array(ms_b) > 0) == (g_b > 0)))
    C.log(f"[exit] n_cmp={len(cmp_items)} n_bind={len(bind)} model base "
          f"{base_c:.3f}/{base_b:.3f} in {time.time() - t0:.0f}s")

    rows, heads = [], {}
    for d in DEPTHS:
        Xc, Xb = cap_c[d], cap_b[d]

        def own(X, g, p):
            hit = tot = 0
            for f in (0, 1):
                tr, te = p % 2 == f, p % 2 != f
                mu, sd, w = P.ridge(X[tr], g[tr], 1.0 * int(tr.sum()))
                hit += int(((P.score(X, (mu, sd, w), te) > 0) == (g[te] > 0)).sum())
                tot += int(te.sum())
            return hit / tot

        own_c, own_b = own(Xc, g_c, p_c), own(Xb, g_b, p_b)
        mu, sd, w = P.ridge(Xc, g_c, 1.0 * len(Xc))
        to_b = float(np.mean((P.score(Xb, (mu, sd, w)) > 0) == (g_b > 0)))
        mu_b, sd_b, w_b = P.ridge(Xb, g_b, 1.0 * len(Xb))
        to_c = float(np.mean((P.score(Xc, (mu_b, sd_b, w_b)) > 0) == (g_c > 0)))
        heads[d] = (mu, sd, w)
        rows.append(dict(depth=d, own_cmp=round(own_c, 3), own_bind=round(own_b, 3),
                         cmp_to_bind=round(to_b, 3), bind_to_cmp=round(to_c, 3)))
        C.log(f"[exit] depth {d:02d} own cmp {own_c:.3f} own bind {own_b:.3f} | "
              f"cmp->bind {to_b:.3f} | bind->cmp {to_c:.3f}")

    # ---- wall clock: full forward vs truncated forward on the same batch
    sub = cmp_items[:BATCH]
    ids, mask, last = K.batched(sub)
    ref = torch.from_numpy(cap_c[PATCH_DEPTH][:1]).to("cuda")
    got = truncated(model, ids[:1], mask[:1], PATCH_DEPTH, last[:1])
    match = float((got - ref).abs().max() / ref.abs().max())
    C.log(f"[exit] truncated forward at depth {PATCH_DEPTH} vs full-forward state: "
          f"max rel diff {match:.2e}")
    full_ms = median_ms(lambda: model(input_ids=ids, attention_mask=mask,
                                      use_cache=False))
    clocks = []
    for d in DEPTHS:
        t_ms = median_ms(lambda d=d: truncated(model, ids, mask, d))
        saving = 1.0 - t_ms / full_ms
        clocks.append(dict(depth=d, batch=len(sub), full_ms=round(full_ms, 2),
                           trunc_ms=round(t_ms, 2), saving=round(saving, 3),
                           layer_frac=round(d / C.L, 3)))
        C.log(f"[exit] clock B={len(sub)} depth {d:02d}: full {full_ms:.2f} ms "
              f"truncated {t_ms:.2f} ms saving {saving:.3f} "
              f"(layer fraction {d / C.L:.3f})")

    # ---- the head's own per-step cost, including launch (the wrapper pays it)
    X = cap_c[PATCH_DEPTH]
    mu, sd, w = heads[PATCH_DEPTH]
    x1 = torch.from_numpy(((X[:1] - mu) / sd).astype(np.float32)).to("cuda")
    w1 = torch.from_numpy(w.astype(np.float32)).to("cuda")
    head_ms = median_ms(lambda: x1 @ w1, warmup=5, repeats=50)
    C.log(f"[exit] head read per step {head_ms * 1000:.1f} us (incl. launch)")

    # ---- the vocabulary read an exit head replaces: final norm + lm_head on the
    # same (B, T) shape, so the saving above decomposes into layers and read
    xb = torch.from_numpy(cap_c[PATCH_DEPTH][:len(sub)]).to("cuda")[:, None, :]
    xb = torch.repeat_interleave(xb, ids.shape[1], dim=1).contiguous()
    vocab_ms = median_ms(lambda: model.lm_head(model.model.norm(xb)))
    C.log(f"[exit] final norm + lm_head at B={len(sub)} T={ids.shape[1]}: "
          f"{vocab_ms:.2f} ms ({vocab_ms / full_ms:.3f} of the forward)")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_exitapp (depth INT, n INT, own_cmp REAL, "
                "own_bind REAL, cmp_to_bind REAL, bind_to_cmp REAL, base_cmp REAL, "
                "base_bind REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cmp_clock (depth INT, batch INT, full_ms REAL, "
                "trunc_ms REAL, saving REAL, layer_frac REAL, match REAL, head_us REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cmp_vocab (batch INT, t INT, full_ms REAL, "
                "vocab_ms REAL, frac REAL)")
    con.execute("DELETE FROM cmp_exitapp")
    con.execute("DELETE FROM cmp_clock")
    con.execute("DELETE FROM cmp_vocab")
    con.execute("INSERT INTO cmp_vocab VALUES (?,?,?,?,?)",
                (len(sub), ids.shape[1], round(full_ms, 2), round(vocab_ms, 2),
                 round(vocab_ms / full_ms, 3)))
    for r in rows:
        con.execute("INSERT INTO cmp_exitapp VALUES (?,?,?,?,?,?,?,?)",
                    (r["depth"], len(cmp_items), r["own_cmp"], r["own_bind"],
                     r["cmp_to_bind"], r["bind_to_cmp"], round(base_c, 3), round(base_b, 3)))
    for r in clocks:
        con.execute("INSERT INTO cmp_clock VALUES (?,?,?,?,?,?,?,?)",
                    (r["depth"], r["batch"], r["full_ms"], r["trunc_ms"], r["saving"],
                     r["layer_frac"], match, round(head_ms * 1000, 1)))
    con.commit()
    p = C.ROOT / "logs" / f"cx_apply_exit_s{shots}_n{n}.json"
    p.write_text(json.dumps(dict(n=n, shots=shots, n_cmp=len(cmp_items),
                                 n_bind=len(bind), base_cmp=round(base_c, 3),
                                 base_bind=round(base_b, 3), heads=rows, clock=clocks,
                                 match=round(match, 8),
                                 head_us=round(head_ms * 1000, 1),
                                 vocab_ms=round(vocab_ms, 2), t=ids.shape[1],
                                 batch=len(sub)), indent=1))
    C.log(f"[exit] -> {p.relative_to(C.ROOT)}")


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 0)
    stage = C.next_arg("--stage") or "calib"
    _, yes, no = T.build(tok, 1, shots)
    model.eval()
    C.log(f"[apply] stage={stage} n={n} shots={shots} depths={DEPTHS}")
    if stage == "calib":
        calib_stage(tok, model, n, shots, yes, no)
    elif stage == "exit":
        exit_stage(tok, model, n, shots, yes, no)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
