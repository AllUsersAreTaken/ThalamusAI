"""Level 3: the 86,016-neuron SwiGLU map with exact causal verification.

Ranking is exact and costs one forward pass per task, not 86,016 ablations:
the final RMSNorm is scale-invariant, so with u = (w . g) / rms(x_final) the
write of neuron n in layer l contributes (u . W_down[:,n]) * a_n exactly.
That is direct logit attribution, not a gradient approximation.

Verification is exact causal: zero one neuron's activation and re-run, for the
top 200 neurons of each task, plus a uniform random 200 for the control.

Dead-capacity map: mean |activation| per neuron over a Wikipedia slice.

python harness/cx_neurons.py [--top 200] [--ctrl 200]
"""

from __future__ import annotations

import time

import torch

import cx_common as C


def direct(model, batch, want_neurons=True):
    """Return (metric, dla_head (B,H), dla_n {l:(B,I)}, u (B,D))."""
    ar, p = batch.ar, batch.last
    E = model.model.embed_tokens.weight
    w = (E[batch.target] - E[batch.foil]).detach()
    gn = model.model.norm.weight.detach()
    caps = {"x": {}, "a": {}, "fin": None}
    handles = [model.model.norm.register_forward_pre_hook(lambda m, i: caps.__setitem__("fin", i[0]))]
    for l, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l=l: caps["x"].__setitem__(l, i[0][ar, p].detach())))
        if want_neurons:
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(
                lambda m, i, l=l: caps["a"].__setitem__(l, i[0][ar, p].detach())))
    with torch.no_grad():
        met = batch.metric(C.run(model, batch).logits.float())
    for h in handles:
        h.remove()
    xp = caps["fin"][ar, p]
    rms = (xp.pow(2).mean(-1) + model.config.rms_norm_eps).sqrt()
    u = (w * gn) / rms[:, None]
    dla = torch.zeros(C.L, batch.B, C.H, device=u.device)
    dla_n = {}
    for l, layer in enumerate(model.model.layers):
        wo = layer.self_attn.o_proj.weight.detach().view(C.D, C.H, C.DH)
        c = torch.einsum("bhe,ohe->bho", caps["x"][l].view(batch.B, C.H, C.DH), wo)
        dla[l] = torch.einsum("bd,bhd->bh", u, c)
        if want_neurons:
            dla_n[l] = (u @ layer.mlp.down_proj.weight.detach()) * caps["a"][l]
    return met, dla, dla_n, u


def clamp_delta(model, batch, base, layer, neuron):
    def kill(mod, inp):
        x = inp[0].clone()
        x[:, :, neuron] = 0
        return (x,)

    hd = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(kill)
    with torch.no_grad():
        m2 = C.metrics(model, batch)
    hd.remove()
    return base - m2


def main():
    t0 = time.time()
    tok, model = C.load_model()
    suite = C.build_suite(tok)
    top = int(C.next_arg("--top") or 200)
    nctrl = int(C.next_arg("--ctrl") or 200)
    tasks = sorted({t for t, *_ in C.PROMPTS})

    ho = C.next_arg("--health-only") is not None
    con = C.db_open()
    C.fresh_table(con, "neuron_health", "layer INT, dead_1e6 INT, dead_1e3 INT, med_abs REAL, p99_abs REAL")
    if not ho:
        C.fresh_table(con, "neuron_task", "task TEXT, rank INT, layer INT, neuron INT, attr REAL, delta REAL")
        C.fresh_table(con, "neuron_ctrl", "task TEXT, kind TEXT, n INT, sum_delta REAL, mean_delta REAL")

    for task in ([] if ho else tasks):
        idx = [i for i, it in enumerate(suite) if it["task"] == task]
        bt = C.Batch(suite, idx)
        met, dla, dla_n, u = direct(model, bt)
        a = torch.cat([dla_n[l] for l in range(C.L)], 1).sum(0)  # (L*I,)
        vals, inds = a.abs().topk(min(top, a.numel()))
        deltas = torch.stack([clamp_delta(model, bt, met, *divmod(int(ii), C.I)) for ii in inds]).mean(1)
        rows = []
        for r, (ii, d) in enumerate(zip(inds, deltas)):
            l, n = divmod(int(ii), C.I)
            rows.append((task, r, l, n, float(a[ii]), float(d)))
        con.executemany("INSERT INTO neuron_task VALUES (?,?,?,?,?,?)", rows)

        g = torch.Generator().manual_seed(7)
        rand = torch.randint(0, C.L * C.I, (nctrl,), generator=g)
        rd = torch.stack([clamp_delta(model, bt, met, *divmod(int(ii), C.I)) for ii in rand]).mean(1)
        con.executemany("INSERT INTO neuron_ctrl VALUES (?,?,?,?,?)", [
            (task, "top", int(len(deltas)), float(deltas.sum()), float(deltas.mean())),
            (task, "random", int(nctrl), float(rd.sum()), float(rd.mean())),
            (task, "random_abs", int(nctrl), float(rd.abs().sum()), float(rd.abs().mean())),
        ])
        con.commit()
        C.log(f"[task] {task:12s} base {[round(float(v),2) for v in met]} | top{len(deltas)} "
              f"sum {deltas.sum():+.3f} mean {deltas.mean():+.3f} | rand mean {rd.mean():+.4f} "
              f"| top with |d|>0.01: {int((deltas.abs()>0.01).sum())} | {time.time()-t0:.0f}s")
        del dla_n, a

    ids = C.text_ids(tok, 2048)
    acc = torch.zeros(C.L, C.I, device="cuda")
    cnt = 0
    handles = []
    for l, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda m, i, l=l: acc[l].add_(i[0].detach().abs().sum((0, 1)))))
    with torch.no_grad():
        for s in range(0, 1536, 512):
            model(input_ids=torch.tensor([ids[s : s + 512]], device="cuda"), use_cache=False)
            cnt += 512
    for h in handles:
        h.remove()
    mean_abs = acc / cnt
    rows = [(l, int((mean_abs[l] < 1e-6).sum()), int((mean_abs[l] < 1e-3).sum()),
             float(mean_abs[l].median()), float(mean_abs[l].quantile(0.99))) for l in range(C.L)]
    con.executemany("INSERT INTO neuron_health VALUES (?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[health] tokens={cnt} dead(|a|<1e-6)={sum(r[1] for r in rows)} near-dead(<1e-3)={sum(r[2] for r in rows)}")
    C.log(f"[store] done {time.time()-t0:.0f}s -> {C.DB}")


if __name__ == "__main__":
    main()
