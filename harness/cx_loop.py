"""Pillar 3 baseline: a zero-training damped latent loop on frozen Qwen3-0.6B.

Parts 18-19 tuned *gains* on the residual stream; this asks the different
question the connectome's band map makes cheap: what happens if a frozen block is
applied twice, with the extra write damped?

The loop, exactly.  Let B be layers [a0, a1) and let

    H0 = hidden state entering B          (output of L(a0-1))
    H1 = B(H0)                            (output of L(a1-1), the frozen forward)
    H2 = B(H1)                            (a second pass over the same weights)

then the arm writes one extra block update and only that update:

    d     = H2 - H1
    h_out = H1 + alpha * d                (alpha = 0 -> the frozen model exactly)

alpha = 1 is the honest "run the block twice" arm; alpha < 1 is the damped form
of PREREGISTRATION_LOOPED.md's Arm 3.  Variants:

  nm    norm-matched step: scale d so ||alpha*d|| = alpha*||H1 - H0||, i.e. the
        extra pass may add no more than the first pass did.
  ren   renormalise h_out back to ||H1|| (Paper 2 §6.3.1's norm control, applied
        at the loop exit).
  rand  control: same per-row norm as d, random direction.
  extrap control: same magnitude, but the *first* pass's direction (H1 - H0),
        i.e. continue the trajectory rather than re-apply the block.

Mechanics: forward hooks only, no weights touched.
  pass 1  frozen        -> logits, H0, H1                     (also the base arm)
  pass 2  inject H1 at the input of L(a0) -> H2 = B(H1)
  pass 3  inject h_out at the input of L(a1) -> logits of the looped model
Injecting H1 at L(a1) is the exactness control: with alpha = 0 the injected state
*is* H1, so pass 3 must reproduce pass 1 bit for bit.  That equality is printed,
because a loop harness that is not identity at alpha = 0 is measuring its bug.

Eval is cx_real.py's protocol, per item: teacher-forced exact match over the gold
answer tokens plus their summed NLL, on rows 200-299 of the same cached splits.
Base must reproduce Part 19's 0.460 (ARC) and 0.062 (GSM8K) or the run is void.

  python harness/cx_loop.py --smoke
  python harness/cx_loop.py --tasks arc,gsm --iters 1,2 --controls
  python harness/cx_loop.py --bands 4:10,10:18,20:28 --bare --alpha 0.25,1
"""

from __future__ import annotations

import json
import sqlite3
import time

import torch

import cx_common as C
import cx_real as R


def _fwd(model, ids, inject=None, cap=(), mask=None):
    """One frozen forward, optionally replacing one layer's input hidden state."""
    layers = model.model.layers
    n = len(layers)
    hs, handles = {}, []
    if inject is not None:
        idx, tensor = inject

        def pre(mod, args, kwargs):
            a = list(args)
            if a:
                a[0] = tensor
            else:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = tensor
            return tuple(a), kwargs

        target = layers[idx] if idx < n else model.model.norm
        handles.append(target.register_forward_pre_hook(pre, with_kwargs=True))
    for i in sorted(set(cap)):
        def hook(mod, args, kwargs, out, i=i):
            hs[i] = out[0] if isinstance(out, tuple) else out
            return None

        handles.append(layers[i].register_forward_hook(hook, with_kwargs=True))
    try:
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits.float(), hs


def _score(logits, it):
    st, ans = len(it["ids"]), it["ans_ids"]
    em, ok, nll = 1, 0, 0.0
    for j, a in enumerate(ans):
        lg = logits[0, st + j - 1]
        lp = torch.log_softmax(lg, -1)
        nll += float(-lp[a])
        pred = int(lg.argmax())
        ok += int(pred == a)
        em &= int(pred == a)
    return em, ok / len(ans), nll


@torch.no_grad()
def run_item(model, it, a0, a1, configs, idx=0):
    """All arms for one item.  Returns per-arm dicts plus the shared ledger."""
    cap = (a0 - 1, a1 - 1, 27)
    ids = torch.tensor([it["ids"] + it["ans_ids"]], device="cuda")
    base_lg, hs = _fwd(model, ids, cap=cap)
    H0, H1 = hs[a0 - 1], hs[a1 - 1]
    nh0 = float(H0.norm(dim=-1).mean())
    nh1 = float(H1.norm(dim=-1).mean())
    em, ta, nll = _score(base_lg, it)
    out = {"base": dict(em=em, ta=ta, nll=nll, nh0=nh0, nh1=nh1, nhout=nh1,
                        nhf=float(hs[27].norm(dim=-1).mean()), g1=0.0, gam=[], dlogit=0.0)}

    lg0, _ = _fwd(model, ids, inject=(a1, H1), cap=cap)
    out["_exact"] = float((lg0 - base_lg).abs().max())

    _, hs2 = _fwd(model, ids, inject=(a0, H1), cap=cap)
    d1 = hs2[a1 - 1] - H1
    refn = float((H1 - H0).norm(dim=-1).mean())
    dn0 = float(d1.norm(dim=-1).mean())
    g1 = dn0 / max(refn, 1e-9)          # ||second pass update|| / ||first pass update||
    prow = (H1 - H0).norm(dim=-1, keepdim=True).clamp_min(1e-12)

    for cfg in configs:
        alpha, iters, nm, ren = cfg["alpha"], cfg["iters"], cfg["nm"], cfg["ren"]
        kind = cfg["kind"]
        h, prev, gam = H1, dn0, []
        if kind == "rand":
            g = torch.Generator(device=H1.device).manual_seed(1234 + idx)
            r = torch.randn(H1.shape, generator=g, device=H1.device, dtype=H1.dtype)
            r = r * (d1.norm(dim=-1, keepdim=True) /
                     r.norm(dim=-1, keepdim=True).clamp_min(1e-12))
            h, gam = H1 + alpha * r, [g1]
        elif kind == "extrap":
            h, gam = H1 + alpha * (H1 - H0), [g1]
        else:
            for t in range(iters):
                if t == 0:
                    d = d1                   # shared by every alpha, computed once
                else:
                    _, hh = _fwd(model, ids, inject=(a0, h), cap=cap)
                    d = hh[a1 - 1] - h
                dn = float(d.norm(dim=-1).mean())
                gam.append(dn / max(prev if t else refn, 1e-9))
                prev = dn
                step = d
                if nm:
                    step = d * (prow / d.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                h = h + alpha * step
        if ren:
            h = h * (H1.norm(dim=-1, keepdim=True).clamp_min(1e-12) /
                     h.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        lg, hs3 = _fwd(model, ids, inject=(a1, h), cap=cap)
        e, t_, n_ = _score(lg, it)
        out[cfg["key"]] = dict(em=e, ta=t_, nll=n_, nh0=nh0, nh1=nh1,
                               nhout=float(h.norm(dim=-1).mean()),
                               nhf=float(hs3[27].norm(dim=-1).mean()),
                               g1=g1, gam=gam,
                               dlogit=float((lg - base_lg).abs().max()))
    return out


def configs_for(alphas, iters_list, controls=False, bare=False):
    cfgs = []
    for k in iters_list:
        for a in alphas:
            cfgs.append(dict(key=f"loop@{a:g}x{k}", alpha=a, iters=k, nm=False, ren=False,
                             kind="loop"))
    if bare:
        return cfgs
    for a in (0.5, 1.0):
        cfgs.append(dict(key=f"nm@{a:g}x1", alpha=a, iters=1, nm=True, ren=False, kind="loop"))
    cfgs.append(dict(key="loop@1x1+ren", alpha=1.0, iters=1, nm=False, ren=True, kind="loop"))
    cfgs.append(dict(key="nm@1x1+ren", alpha=1.0, iters=1, nm=True, ren=True, kind="loop"))
    if controls:
        for a in (0.25, 1.0):
            cfgs.append(dict(key=f"rand@{a:g}", alpha=a, iters=1, nm=False, ren=False,
                             kind="rand"))
            cfgs.append(dict(key=f"extrap@{a:g}", alpha=a, iters=1, nm=False, ren=False,
                             kind="extrap"))
    return cfgs


def _mcnemar(b, c):
    """Exact two-sided McNemar p for discordant counts b, c."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    tok, model = C.load_model()
    tasks = (C.next_arg("--tasks") or "arc,gsm").split(",")
    smoke = C.next_arg("--smoke") is not None
    limit = int(C.next_arg("--limit") or 0)
    alphas = [float(x) for x in (C.next_arg("--alpha") or "0.25,0.5,0.75,1").split(",")]
    iters_list = [int(x) for x in (C.next_arg("--iters") or "1,2").split(",")]
    bands = [tuple(int(y) for y in b.split(":")) for b in
             (C.next_arg("--bands") or "10:18").split(",")]
    cfgs = configs_for(alphas, iters_list, controls=C.next_arg("--controls") is not None,
                       bare=C.next_arg("--bare") is not None)
    d = R.build(tok)
    model.eval()

    rows, exact = [], []
    t0 = time.time()
    for a0, a1 in bands:
        for task in tasks:
            label = task if len(bands) == 1 else f"{task}@{a0}-{a1}"
            ents = d[task][1]
            if smoke:
                ents = ents[:5]
            elif limit:
                ents = ents[:limit]
            C.log(f"[loop] {label} n={len(ents)} configs={len(cfgs)} block L{a0}-L{a1 - 1}")
            res = [run_item(model, it, a0, a1, cfgs, idx=i) for i, it in enumerate(ents)]
            exact.extend(r["_exact"] for r in res)
            for key in ["base"] + [c["key"] for c in cfgs]:
                vals = [r[key] for r in res]
                n = len(vals)
                m = lambda f: sum(f(v) for v in vals) / n
                b = sum(1 for k0, v in enumerate(vals) if not res[k0]["base"]["em"] and v["em"])
                c_ = sum(1 for k0, v in enumerate(vals) if res[k0]["base"]["em"] and not v["em"])
                row = dict(task=label, arm=key, n=n, em=m(lambda v: v["em"]),
                           ta=m(lambda v: v["ta"]), nll=m(lambda v: v["nll"]),
                           nh1=m(lambda v: v["nh1"]), nhout=m(lambda v: v["nhout"]),
                           nhf=m(lambda v: v["nhf"]), g1=m(lambda v: v["g1"]),
                           glast=m(lambda v: v["gam"][-1] if v["gam"] else 0.0),
                           dlogit=max(v["dlogit"] for v in vals), bp=b, bn=c_,
                           p=_mcnemar(b, c_))
                rows.append(row)
                C.log(f"[loop] {label:11s} {key:12s} EM {row['em']:.3f} (+{b} -{c_} "
                      f"p {row['p']:.2f}) tok {row['ta']:.3f} NLL {row['nll']:7.3f} | "
                      f"||h|| in/out/final {row['nh1']:7.2f}/{row['nhout']:7.2f}/"
                      f"{row['nhf']:7.2f} g1 {row['g1']:.3f} glast {row['glast']:.3f} "
                      f"max|dlogit| {row['dlogit']:.2e}")
    C.log(f"[loop] exactness alpha=0 (must be 0): max {max(exact):.3e} over {len(exact)} items "
          f"| {time.time()-t0:.0f}s")

    tag = "-".join(tasks) + ("_" + "_".join(f"{a}-{b}" for a, b in bands)
                             if len(bands) > 1 else "") + ("_smoke" if smoke else "")
    out = C.ROOT / "logs" / f"cx_loop_{tag}.json"
    out.write_text(json.dumps({"tasks": tasks, "bands": bands, "configs": cfgs,
                               "exact_max": max(exact), "rows": rows}, indent=1))
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS loop_base (arm TEXT, task TEXT, n INT, em REAL, "
                "ta REAL, nll REAL, nh1 REAL, nhout REAL, nhf REAL, g1 REAL, dlogit REAL)")
    labels = [r["task"] for r in rows]
    con.execute("DELETE FROM loop_base WHERE task IN (%s)" % ",".join("?" * len(set(labels))),
                sorted(set(labels)))
    for r in rows:
        con.execute("INSERT INTO loop_base VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (r["arm"], r["task"], r["n"], r["em"], r["ta"], r["nll"], r["nh1"],
                     r["nhout"], r["nhf"], r["g1"], r["dlogit"]))
    con.commit()
    C.log(f"[loop] -> {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
