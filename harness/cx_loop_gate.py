"""Pillar 3, trained cell: a zero-initialised per-channel loop gate.

Part 23 measured that scalar damping cannot rescue training-free looping because
the block's second pass moves in a direction the downstream layers reject.  The
object that can express a *direction* is a 1024-vector, one number per residual
channel, applied as UpLoop-style gated residual write:

    d      = B(H1) - H1                      second pass of block [a0, a1)
    h_out  = H1 + alpha (*) d                alpha in R^D, init exactly 0
    logits = layers [a1, 28) applied to h_out

alpha = 0 makes h_out == H1 bit for bit, so step 0 is the frozen model: the same
identity control as Part 23, now differentiable.  Only alpha is trained (1,024
parameters); every model weight stays frozen.

Protocol, and why it is shaped this way:
  fit    rows   0-159 of the train split
  val    rows 160-199 of the train split   (early stopping + reporting)
  eval   rows 200-299                      (never seen, same split as Part 19)

The gate is 1,024 parameters fit on 160 prompts, which is why the val slice
exists and why L2 toward identity is on: an unregularised gate will memorise the
fit slice and the eval number will be noise.  Best alpha is chosen by val NLL.

Task-specificity control: the identical arm trained on ARC prompts, evaluated on
GSM8K.  If a GSM8K gain appears from an ARC-trained gate it was not arithmetic.

  python harness/cx_loop_gate.py --smoke
  python harness/cx_loop_gate.py --band 10:18 --train gsm --steps 300
"""

from __future__ import annotations

import json
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_loop as L
import cx_real as R

D = 1024


def _split(ents, lo, hi):
    return ents[lo:hi]


def _score(logits, lab):
    """Per-row exact match and answer NLL, from a padded batch's logits."""
    ems, nlls, tokok, tokn = [], [], 0, 0
    for k in range(lab.shape[0]):
        pos = (lab[k] != -100).nonzero(as_tuple=False).flatten().tolist()
        ok, nll = True, 0.0
        for p in pos:
            lg = logits[k, p - 1]
            nll += float(-torch.log_softmax(lg, -1)[int(lab[k, p])])
            good = int(lg.argmax()) == int(lab[k, p])
            ok &= good
            tokok += good
            tokn += 1
        ems.append(int(ok))
        nlls.append(nll)
    return ems, nlls, tokok, tokn


@torch.no_grad()
def run_alpha(model, items, a0, a1, alpha, bs=8, mode="delta"):
    """Base and gated scores for `items`; also returns the alpha=0 identity gap."""
    base_em, base_nll, gate_em, gate_nll = [], [], [], []
    tok_b, tok_g, tok_n = 0, 0, 0
    gap = 0.0
    for i in range(0, len(items), bs):
        sub = items[i:i + bs]
        ids, mask, lab = R.padded(sub)
        base_lg, hs = L._fwd(model, ids, cap=(a0 - 1, a1 - 1), mask=mask)
        H1 = hs[a1 - 1]
        e, n, tb, tn = _score(base_lg, lab)
        base_em += e
        base_nll += n
        tok_b += tb
        tok_n += tn
        if mode == "resid":
            d = H1                       # control: no second pass at all
        else:
            _, hs2 = L._fwd(model, ids, inject=(a0, H1), cap=(a1 - 1,), mask=mask)
            d = hs2[a1 - 1] - H1
        h = H1 + alpha * d
        lg, _ = L._fwd(model, ids, inject=(a1, h), cap=(), mask=mask)
        if alpha is None or float(alpha.abs().max()) == 0.0:
            gap = max(gap, float((lg - base_lg).abs().max()))
        e, n, tg, _ = _score(lg, lab)
        gate_em += e
        gate_nll += n
        tok_g += tg
    return dict(base_em=base_em, base_nll=base_nll, gate_em=gate_em, gate_nll=gate_nll,
                tok_b=tok_b, tok_g=tok_g, tok_n=tok_n, gap=gap)


@torch.no_grad()
def greedy(model, tok, it, a0, a1, alpha, mode, n=16):
    """Greedy decode, replaying the whole prefix each step (the loop needs no cache)."""
    cur = torch.tensor([it["ids"]], device="cuda")
    gen = []
    for _ in range(n):
        base_lg, hs = L._fwd(model, cur, cap=(a0 - 1, a1 - 1))
        if alpha is None:
            lg = base_lg
        else:
            H1 = hs[a1 - 1]
            if mode == "resid":
                dv = H1
            else:
                _, hs2 = L._fwd(model, cur, inject=(a0, H1), cap=(a1 - 1,))
                dv = hs2[a1 - 1] - H1
            lg, _ = L._fwd(model, cur, inject=(a1, H1 + alpha * dv), cap=())
        nxt = int(lg[0, -1].argmax())
        gen.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device="cuda")], dim=1)
        if nxt == C.EOS:
            break
    return gen


def decode_block(model, tok, d, a0, a1, alpha, mode, tasks, ndec):
    import cx_live as LV

    for task in tasks:
        items = d[task][1][:ndec]
        for name, al in (("base", None), ("gated", alpha)):
            st = []
            for it in items:
                g = greedy(model, tok, it, a0, a1, al, mode)
                rep, loop, run = LV.collapse(g)
                text = tok.decode(g, skip_special_tokens=True)
                gold = it["ans_ids"]
                pre = len(g) >= len(gold) and g[:len(gold)] == gold
                con = LV.norm(tok.decode(gold, skip_special_tokens=True)) in LV.norm(text)
                st.append((int(pre), int(con), loop, rep, run, len(g)))
            n = len(st)
            agg = [sum(x[k] for x in st) for k in range(6)]
            C.log(f"[gate] decode {task:4s} {name:5s} n={n} prefix {int(agg[0])}/{n} "
                  f"contain {int(agg[1])}/{n} loop {int(agg[2])}/{n} rep4 {agg[3] / n:.3f} "
                  f"maxrun {max(x[4] for x in st):.1f} meanlen {agg[5] / n:.1f}")


def main():
    tok, model = C.load_model()
    smoke = C.next_arg("--smoke") is not None
    a0, a1 = (int(x) for x in (C.next_arg("--band") or "10:18").split(":"))
    train_task = C.next_arg("--train") or "gsm"
    mode = C.next_arg("--mode") or "delta"
    assert mode in ("delta", "resid"), mode
    steps = int(C.next_arg("--steps") or (30 if smoke else 300))
    bs = int(C.next_arg("--bs") or 4)
    lr = float(C.next_arg("--lr") or 1e-3)
    wd = float(C.next_arg("--wd") or 1e-3)
    report_every = int(C.next_arg("--report") or 25)
    seed = int(C.next_arg("--seed") or 0)

    d = R.build(tok)
    fit, val = _split(d[train_task][0], 0, 160), _split(d[train_task][0], 160, 200)
    model.eval()

    if C.next_arg("--decode") is not None:
        ndec = int(C.next_arg("--decode"))
        path = C.next_arg("--alpha-json") or ""
        al = torch.tensor(json.load(open(path))["alpha"], device="cuda") if path else None
        decode_block(model, tok, d, a0, a1, al, mode,
                     (C.next_arg("--eval") or "gsm").split(","), ndec)
        return
    alpha = torch.zeros(D, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([alpha], lr=lr, weight_decay=0.0)
    C.log(f"[gate] band L{a0}-L{a1 - 1} train {train_task} fit {len(fit)} val {len(val)} "
          f"steps {steps} bs {bs} lr {lr} wd {wd}")

    # step-0 identity, before any update
    z = run_alpha(model, val, a0, a1, alpha.detach(), mode=mode)
    C.log(f"[gate] step0 identity: max|dlogit| {z['gap']:.3e} | val base EM "
          f"{sum(z['base_em'])}/{len(val)} NLL {sum(z['base_nll']) / len(val):.3f} | "
          f"gate EM {sum(z['gate_em'])}/{len(val)} NLL {sum(z['gate_nll']) / len(val):.3f}")

    best = dict(nll=float("inf"), alpha=None, step=-1, val=None)
    t0 = time.time()
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(fit), generator=g).tolist()
    ptr = 0
    for step in range(1, steps + 1):
        if ptr + bs > len(order):
            order = torch.randperm(len(fit), generator=g).tolist()
            ptr = 0
        batch = [fit[j] for j in order[ptr:ptr + bs]]
        ptr += bs
        ids, mask, lab = R.padded(batch)
        with torch.no_grad():
            _, hs = L._fwd(model, ids, cap=(a0 - 1, a1 - 1), mask=mask)
            H1 = hs[a1 - 1]
        _, hs2 = L._fwd(model, ids, inject=(a0, H1), cap=(a1 - 1,), mask=mask)
        dv = H1 if mode == "resid" else hs2[a1 - 1] - H1
        h = H1 + alpha * dv
        lg, _ = L._fwd(model, ids, inject=(a1, h), cap=(), mask=mask)
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1),
                             ignore_index=-100)
        loss = ce + wd * (alpha ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([alpha], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % report_every == 0 or step == steps:
            v = run_alpha(model, val, a0, a1, alpha.detach(), mode=mode)
            vn = sum(v["gate_nll"]) / len(val)
            C.log(f"[gate] {step:4d} ce {float(ce):.4f} |alpha| {float(alpha.abs().mean()):.4f} "
                  f"max {float(alpha.abs().max()):.3f} | val EM {sum(v['gate_em'])}/{len(val)} "
                  f"NLL {vn:.3f} (base {sum(v['base_nll']) / len(val):.3f}) | {time.time()-t0:.0f}s")
            if vn < best["nll"]:
                best = dict(nll=vn, alpha=alpha.detach().clone(), step=step, val=v)

    if best["alpha"] is None:
        C.log("[gate] no checkpoint improved val; nothing to evaluate")
        return
    C.log(f"[gate] best step {best['step']} val NLL {best['nll']:.3f}")

    rows = []
    for task in (C.next_arg("--eval") or "gsm,arc").split(","):
        items = d[task][1]
        if smoke:
            items = items[:12]
        out = run_alpha(model, items, a0, a1, best["alpha"], mode=mode)
        n = len(items)
        b = sum(1 for x, y in zip(out["base_em"], out["gate_em"]) if not x and y)
        c = sum(1 for x, y in zip(out["base_em"], out["gate_em"]) if x and not y)
        row = dict(task=task, n=n, band=f"{a0}:{a1}", train_task=train_task, mode=mode,
                   step=best["step"],
                   base_em=sum(out["base_em"]) / n, gate_em=sum(out["gate_em"]) / n,
                   base_nll=sum(out["base_nll"]) / n, gate_nll=sum(out["gate_nll"]) / n,
                   base_tok=out["tok_b"] / out["tok_n"], gate_tok=out["tok_g"] / out["tok_n"],
                   bp=b, bn=c, p=L._mcnemar(b, c),
                   amean=float(best["alpha"].abs().mean()), amax=float(best["alpha"].abs().max()),
                   anonzero=int((best["alpha"].abs() > 1e-3).sum()))
        rows.append(row)
        C.log(f"[gate] {task:4s} base EM {row['base_em']:.3f} NLL {row['base_nll']:7.3f} tok "
              f"{row['base_tok']:.3f} | gate EM {row['gate_em']:.3f} (+{b} -{c} p {row['p']:.2f}) "
              f"NLL {row['gate_nll']:7.3f} tok {row['gate_tok']:.3f} | |a| {row['amean']:.4f} "
              f"max {row['amax']:.3f} nonzero {row['anonzero']}/{D}")

    tag = (f"{a0}-{a1}_{train_task}_{'smoke' if smoke else steps}"
           + (f"_{mode}" if mode != "delta" else "") + (f"_s{seed}" if seed else ""))
    out = C.ROOT / "logs" / f"cx_loop_gate_{tag}.json"
    out.write_text(json.dumps({"band": [a0, a1], "train_task": train_task, "steps": steps,
                               "best_step": best["step"], "rows": rows,
                               "alpha": best["alpha"].tolist()}, indent=1))
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS loop_gate_v2 (band TEXT, train_task TEXT, mode TEXT, "
                "task TEXT, n INT, step INT, base_em REAL, gate_em REAL, base_nll REAL, "
                "gate_nll REAL, base_tok REAL, gate_tok REAL, bp INT, bn INT, p REAL, "
                "amean REAL, amax REAL)")
    for r in rows:
        con.execute("INSERT INTO loop_gate_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r["band"], r["train_task"], r["mode"], r["task"], r["n"], r["step"],
                     r["base_em"], r["gate_em"], r["base_nll"], r["gate_nll"], r["base_tok"],
                     r["gate_tok"], r["bp"], r["bn"], r["p"], r["amean"], r["amax"]))
    con.commit()
    C.log(f"[gate] -> {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
