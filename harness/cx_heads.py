"""Level 2: exhaustive 448-head causal atlas for Qwen3-0.6B.

Per head (28 layers x 16 heads):
  * attention signature on the diagnostic suite: entropy, mass on the first
    token (sink), previous-token mass, induction mass;
  * exact direct logit attribution (DLA) for target-minus-foil at the measured
    position.  DLA is exact and additive here: the final RMSNorm is homogeneous
    of degree 0, so for x = sum_k c_k, logit = (w . g) . x / rms(x) and every
    write c_k contributes (w . g).c_k / rms(x).  Summing embedding + all head
    writes + all MLP writes reproduces the metric to float precision (checked
    and stored as meta);
  * exact mean-ablation delta: one forward per head with that head's o_proj
    input slice replaced by its dataset mean.

python harness/cx_heads.py [--no-ablate]
"""

from __future__ import annotations

import time

import torch

import cx_common as C


def main():
    t0 = time.time()
    tok, model = C.load_model()
    suite = C.build_suite(tok)
    b = C.Batch(suite)
    ar, p = b.ar, b.last

    E = model.model.embed_tokens.weight
    w = (E[b.target] - E[b.foil]).detach()  # (B,D) unembedding difference
    gn = model.model.norm.weight.detach()  # (D,)

    # ---------------- attention signatures ----------------
    with torch.no_grad():
        o = C.run(model, b, output_attentions=True)
        base = b.metric(o.logits.float())
    att = o.attentions  # tuple of (B,H,T,T)
    ids = b.ids
    sig = {}
    for l in range(C.L):
        a = att[l].float()  # (B,H,T,T)
        ent = -(a.clamp_min(1e-12).log() * a).sum(-1)  # (B,H,T)
        valid = b.mask.bool()[:, None, :].expand_as(ent)  # real queries only
        ent = (ent * valid).sum((0, 2)) / valid.sum((0, 2))
        sink = (a[..., 0] * valid).sum((0, 2)) / valid.sum((0, 2))
        # previous-token mass (i-1) and induction mass (previous occurrence + 1)
        pm = torch.zeros(C.H, device=a.device)
        cnt = 0
        for i in range(1, b.T):
            ok = b.mask[:, i].bool() & b.mask[:, i - 1].bool()
            pm += (a[:, :, i, i - 1] * ok[:, None]).sum(0)
            cnt += int(ok.sum())
        pm = pm / max(cnt, 1)
        # induction: previous occurrence j of token i, look at attention to j+1
        ind = torch.zeros((b.B, C.H), device=a.device)
        icnt = torch.zeros(1, device=a.device)
        for bi in range(b.B):
            s = ids[bi].tolist()
            for i in range(2, int(b.len[bi])):
                js = [j for j in range(i - 1) if s[j] == s[i]]
                if not js:
                    continue
                j = js[-1]
                if j + 1 < i:
                    ind[bi] += a[bi, :, i, j + 1]
                    icnt += 1
        ind = ind / icnt.clamp_min(1)
        for h in range(C.H):
            sig[(l, h)] = (float(ent[h]), float(sink[h]), float(pm[h]), float(ind[:, h].mean()))
        del a, ent, pm
    C.log(f"[attn] signatures {time.time()-t0:.0f}s")

    # ---------------- exact DLA ----------------
    caps = {"x": {}, "a": {}, "fin": None}
    handles = []

    def norm_pre(mod, inp):
        caps["fin"] = inp[0]

    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))
    for l, layer in enumerate(model.model.layers):
        def opre(mod, inp, l=l):
            caps["x"][l] = inp[0][ar, p].detach()

        def dpre(mod, inp, l=l):
            caps["a"][l] = inp[0][ar, p].detach()

        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(opre))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(dpre))

    with torch.no_grad():
        logits = C.run(model, b).logits.float()
    met = b.metric(logits)
    xp = caps["fin"][ar, p]
    rms = (xp.pow(2).mean(-1) + model.config.rms_norm_eps).sqrt()
    u = (w * gn) / rms[:, None]  # (B,D): 1/rms and the norm gain folded in

    dla = torch.zeros(C.L, b.B, C.H, device=u.device)
    dla_n = {}
    for l, layer in enumerate(model.model.layers):
        wo = layer.self_attn.o_proj.weight.detach().view(C.D, C.H, C.DH)
        xh = caps["x"][l].view(b.B, C.H, C.DH)
        c = torch.einsum("bhe,ohe->bho", xh, wo)  # (B,H,D) residual write per head
        dla[l] = torch.einsum("bd,bhd->bh", u, c)
        wd = layer.mlp.down_proj.weight.detach()  # (D,I)
        dla_n[l] = (u @ wd) * caps["a"][l]  # (B,I) exact per-neuron writes
    emb = (u * E[b.ids[ar, p]]).sum(-1)
    total = emb + dla.sum((0, 2)) + sum(dla_n[l].sum(1) for l in range(C.L))
    gap = (total - met).abs().max()
    C.log(f"[dla] identity gap max {float(gap):.3e} nats; metric {[round(v,3) for v in met.tolist()][:6]}")
    for h in handles:
        h.remove()

    # ---------------- mean ablation ----------------
    abl = {}
    if C.next_arg("--no-ablate") is None:
        means = {}
        for l, layer in enumerate(model.model.layers):
            def cap(mod, inp, l=l):
                x = inp[0].detach()  # (B,T,H*DH)
                mm = b.mask[:, :, None].to(x.dtype)
                means[l] = ((x * mm).sum((0, 1)) / mm.sum()).view(C.H, C.DH)
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
        with torch.no_grad():
            C.run(model, b)
        for h in handles:
            h.remove()
        handles.clear()
        C.log(f"[ablate] means {time.time()-t0:.0f}s")
        t1 = time.time()
        with torch.no_grad():
            for l in range(C.L):
                hook = model.model.layers[l].self_attn.o_proj

                def patch(mod, inp, l=l, cur=None):
                    x = inp[0].clone()
                    x[:, :, cur[0] * C.DH : (cur[0] + 1) * C.DH] = means[l][cur[0]]
                    return (x,)

                for h in range(C.H):
                    cur = (h,)
                    hd = hook.register_forward_pre_hook(lambda m, i, l=l, c=cur: patch(m, i, l, c))
                    m2 = C.metrics(model, b)
                    hd.remove()
                    abl[(l, h)] = (met - m2)
                C.log(f"[ablate] layer {l} {time.time()-t1:.0f}s")
    C.log(f"[ablate] done {time.time()-t0:.0f}s")

    # ---------------- store ----------------
    con = C.db_open()
    C.fresh_table(con, "head_attn", "layer INT, head INT, entropy REAL, sink0 REAL, prev REAL, induction REAL")
    C.fresh_table(con, "head_dla", "layer INT, head INT, prompt INT, task TEXT, dla REAL")
    C.fresh_table(con, "head_ablate", "layer INT, head INT, prompt INT, task TEXT, delta REAL")
    C.fresh_table(con, "task_metric", "prompt INT, task TEXT, metric REAL, prompt_text TEXT")
    con.executemany(
        "INSERT INTO head_attn VALUES (?,?,?,?,?,?)",
        [(l, h, *sig[(l, h)]) for l in range(C.L) for h in range(C.H)],
    )
    con.executemany(
        "INSERT INTO head_dla VALUES (?,?,?,?,?)",
        [(l, h, i, b.task[i], float(dla[l, i, h])) for l in range(C.L) for h in range(C.H) for i in range(b.B)],
    )
    if abl:
        con.executemany(
            "INSERT INTO head_ablate VALUES (?,?,?,?,?)",
            [(l, h, i, b.task[i], float(abl[(l, h)][i])) for l in range(C.L) for h in range(C.H) for i in range(b.B)],
        )
    con.executemany(
        "INSERT INTO task_metric VALUES (?,?,?,?)",
        [(i, b.task[i], float(met[i]), it["prompt"]) for i, it in enumerate(b.items)],
    )
    C.db_set(con, "dla_identity_gap", float(gap))
    con.commit()
    C.log(f"[store] done {time.time()-t0:.0f}s -> {C.DB}")


if __name__ == "__main__":
    main()
