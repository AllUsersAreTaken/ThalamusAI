"""Levels 2-3 on the wide suite (336 pairs, 50 per task where tokenisation allows).

Same exact machinery as cx_heads.py / cx_neurons.py, but the statistics come from
50 prompts per task instead of 1-2, and the neuron clamps verify the top 50 per
task (350 exact forwards) plus 50 uniform-random controls.

Tables: head_attn_big, head_dla_big, head_ablate_big, neuron_task_big,
neuron_ctrl_big, task_metric_big.

python harness/cx_big.py [--ablate-per-task 10] [--top 50] [--ctrl 50]
"""

from __future__ import annotations

import time

import torch

import cx_common as C
import cx_neurons as N
import cx_suite as S


def signatures(model, batch):
    with torch.no_grad():
        o = C.run(model, batch, output_attentions=True)
        met = batch.metric(o.logits.float())
    ids, mask = batch.ids, batch.mask.bool()
    B, T = ids.shape
    ent = torch.zeros(C.L, C.H)
    sink = torch.zeros(C.L, C.H)
    prev = torch.zeros(C.L, C.H)
    ind = torch.zeros(C.L, C.H)
    cnt = mask[:, 1:].sum().item()
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device), -1)
    eq = ids[:, :, None] == ids[:, None, :]
    icnt = torch.zeros(1)
    for l in range(C.L):
        a = o.attentions[l].float()  # (B,H,T,T)
        v = mask[:, None, :].expand(B, C.H, T)
        e = -(a.clamp_min(1e-12).log() * a).sum(-1)
        ent[l] = (e * v).sum((0, 2)) / v.sum((0, 2))
        sink[l] = (a[..., 0] * v).sum((0, 2)) / v.sum((0, 2))
        pm = torch.zeros(C.H)
        for i in range(1, T):
            ok = mask[:, i] & mask[:, i - 1]
            pm = pm + (a[:, :, i, i - 1] * ok[:, None]).sum(0).cpu()
        prev[l] = pm / max(cnt, 1)
        for i in range(2, T):
            row = eq[:, i, :i] & lower[i, :i]
            ok = row.any(1) & mask[:, i]
            rev = row.flip(1).float().argmax(1)
            j = (i - 1) - rev
            keep = ok & (j + 1 < i)
            if keep.any():
                onehot = torch.zeros(B, i, device=ids.device)
                onehot[torch.arange(B, device=ids.device), (j + 1).clamp(max=i - 1)] = 1.0
                hit = (a[:, :, i, :i] * onehot[:, None, :]).sum(-1)  # (B,H)
                ind[l] += (hit * keep[:, None]).sum(0).cpu()
                icnt += float(keep.sum())
        del a, v, e
        if l % 7 == 0:
            C.log(f"[attn] layer {l}")
    return met, ent, sink, prev, ind / icnt.clamp_min(1)


def main():
    t0 = time.time()
    tok, model = C.load_model()
    suite = S.build_big(tok, 50)
    flat = S.flat(suite)
    b = C.Batch(flat)
    C.log(f"[suite] {len(flat)} prompts, T={b.T}")

    met, ent, sink, prev, ind = signatures(model, b)
    C.log(f"[attn] done {time.time()-t0:.0f}s; metric mean per task:")
    for task in suite:
        v = [met[i] for i, e in enumerate(flat) if e["task"] == task]
        C.log(f"   {task:12s} n={len(v):2d} mean {float(torch.stack(v).mean()):+.3f} frac>0 {sum(float(x)>0 for x in v)/len(v):.2f}")

    # ---------------- exact DLA on all 336 ----------------
    _, dla, dla_n, _u = N.direct(model, b)
    C.log(f"[dla] done {time.time()-t0:.0f}s")

    con = C.db_open()
    C.fresh_table(con, "head_attn_big", "layer INT, head INT, entropy REAL, sink0 REAL, prev REAL, induction REAL")
    C.fresh_table(con, "head_dla_big", "layer INT, head INT, idx INT, task TEXT, dla REAL")
    C.fresh_table(con, "head_ablate_big", "layer INT, head INT, idx INT, task TEXT, delta REAL")
    C.fresh_table(con, "task_metric_big", "idx INT, task TEXT, metric REAL, prompt TEXT")
    con.executemany("INSERT INTO head_attn_big VALUES (?,?,?,?,?,?)",
                    [(l, h, float(ent[l, h]), float(sink[l, h]), float(prev[l, h]), float(ind[l, h]))
                     for l in range(C.L) for h in range(C.H)])
    con.executemany("INSERT INTO head_dla_big VALUES (?,?,?,?,?)",
                    [(l, h, i, flat[i]["task"], float(dla[l, i, h]))
                     for l in range(C.L) for h in range(C.H) for i in range(len(flat))])
    con.executemany("INSERT INTO task_metric_big VALUES (?,?,?,?)",
                    [(i, flat[i]["task"], float(met[i]), flat[i]["prompt"]) for i in range(len(flat))])
    con.commit()

    # ---------------- mean ablation on a stratified subsample ----------------
    per = int(C.next_arg("--ablate-per-task") or 10)
    sub = [i for task in suite for i in [j for j, e in enumerate(flat) if e["task"] == task][:per]]
    bs = C.Batch([flat[i] for i in sub])
    base = C.metrics(model, bs)
    means = {}
    handles = []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            x = inp[0].detach()
            mm = bs.mask[:, :, None].to(x.dtype)
            means[l] = ((x * mm).sum((0, 1)) / mm.sum()).view(C.H, C.DH)
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    with torch.no_grad():
        C.run(model, bs)
    for h in handles:
        h.remove()
    rows = []
    t1 = time.time()
    for l in range(C.L):
        mod = model.model.layers[l].self_attn.o_proj
        for h in range(C.H):
            def patch(m, inp, h=h, l=l):
                x = inp[0].clone()
                x[:, :, h * C.DH : (h + 1) * C.DH] = means[l][h]
                return (x,)
            hd = mod.register_forward_pre_hook(patch)
            m2 = C.metrics(model, bs)
            hd.remove()
            d = (base - m2).tolist()
            rows.extend([(l, h, int(sub[k]), flat[sub[k]]["task"], float(d[k])) for k in range(len(sub))])
        if l % 7 == 0:
            C.log(f"[ablate] layer {l} {time.time()-t1:.0f}s")
    con.executemany("INSERT INTO head_ablate_big VALUES (?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[ablate] done {time.time()-t0:.0f}s over {len(sub)} prompts")

    # ---------------- neuron clamps: top N per task ----------------
    top = int(C.next_arg("--top") or 50)
    nctrl = int(C.next_arg("--ctrl") or 50)
    C.fresh_table(con, "neuron_task_big", "task TEXT, rank INT, layer INT, neuron INT, attr REAL, delta REAL")
    C.fresh_table(con, "neuron_ctrl_big", "task TEXT, kind TEXT, n INT, sum_delta REAL, sum_abs REAL")
    gi = torch.Generator().manual_seed(2026)
    for task in suite:
        idx = [i for i, e in enumerate(flat) if e["task"] == task]
        bt = C.Batch([flat[i] for i in idx])
        _m, _d, dn, _u2 = N.direct(model, bt)
        a = torch.cat([dn[l] for l in range(C.L)], 1).sum(0)
        vals, inds = a.abs().topk(min(top, a.numel()))
        dl = torch.stack([N.clamp_delta(model, bt, _m, *divmod(int(ii), C.I)) for ii in inds]).mean(1)
        rows = [(task, r, int(ii) // C.I, int(ii) % C.I, float(a[ii]), float(d))
                for r, (ii, d) in enumerate(zip(inds, dl))]
        con.executemany("INSERT INTO neuron_task_big VALUES (?,?,?,?,?,?)", rows)
        rand = torch.randint(0, C.L * C.I, (nctrl,), generator=gi)
        rd = torch.stack([N.clamp_delta(model, bt, _m, *divmod(int(ii), C.I)) for ii in rand]).mean(1)
        con.executemany("INSERT INTO neuron_ctrl_big VALUES (?,?,?,?,?)", [
            (task, "top", int(len(dl)), float(dl.sum()), float(dl.abs().sum())),
            (task, "random", int(nctrl), float(rd.sum()), float(rd.abs().sum())),
        ])
        con.commit()
        C.log(f"[neuron] {task:12s} n={len(idx):2d} top{len(dl)} |d| {float(dl.abs().sum()):.2f} "
              f"signed {float(dl.sum()):+.2f} | rand |d| {float(rd.abs().sum()):.2f} | {time.time()-t0:.0f}s")
    C.log(f"[store] done {time.time()-t0:.0f}s -> {C.DB}")


if __name__ == "__main__":
    main()
