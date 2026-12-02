"""Level 5: norm-preserving repair and counterfactual patching of fact override.

Part A isolates the RMSNorm temperature confound.  Zeroing heads shrinks ||x||,
which lowers the effective logit temperature and moves any logit-difference
metric.  Two edits remove that cheat:
  * mean ablation: replace the head slice by its per-prompt mean over positions,
    so no write is deleted outright;
  * RMS pinning: after the edit, rescale the pre-norm hidden state to the exact
    per-position RMS of the unedited run, which removes the temperature change.
Every edit is compared with a norm-matched random head set.

Part B patches clean (new fact only) activations into the override prompt at the
last position, one layer at a time, then per head and per neuron at the layer
where the clean answer is most recoverable.  A stale->override patch is the
direction control.

python harness/cx_repair.py
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager

import torch

import cx_common as C
import cx_suite as S


def rms(x):
    return (x.pow(2).mean(-1) + 1e-6).sqrt()


@contextmanager
def edit_heads(model, edits):
    """edits: dict (l,h) -> float scale or (DH,) mean vector."""
    handles = []
    for (l, h), op in edits.items():
        def hook(mod, inp, l=l, h=h, op=op):
            x = inp[0].clone()
            sl = slice(h * C.DH, (h + 1) * C.DH)
            if torch.is_tensor(op):
                # (DH,) dataset mean or (B,DH) per-prompt mean -> all positions
                x[:, :, sl] = op[:, None, :] if op.dim() == 2 else op
            else:
                x[:, :, sl] *= op
            return (x,)
        handles.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


@contextmanager
def pin_rms(model, ref):
    """Scale the pre-norm hidden state to `ref` (B,T) RMS, position by position."""
    def hook(mod, inp):
        x = inp[0]
        cur = rms(x)
        return (x * (ref / cur.clamp_min(1e-9))[:, :, None],)

    hd = model.model.norm.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        hd.remove()


@contextmanager
def patch_layer(model, layer, vec, idx):
    """Replace the hidden state at `idx` (B,) after `layer` with `vec` (B,D)."""
    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs.clone()
        hs[torch.arange(hs.shape[0]), idx] = vec
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    hd = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        hd.remove()


@contextmanager
def patch_heads(model, layer, h, vec, idx):
    """vec: (B,DH) clean head output at the last position."""
    def hook(mod, inp):
        x = inp[0].clone()
        x[torch.arange(x.shape[0]), idx, h * C.DH : (h + 1) * C.DH] = vec
        return (x,)

    hd = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        hd.remove()


@contextmanager
def patch_neurons(model, layer, n, vec, idx):
    def hook(mod, inp):
        x = inp[0].clone()
        x[torch.arange(x.shape[0]), idx, n] = vec
        return (x,)

    hd = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        hd.remove()


def capture_clean(model, batch):
    """Last-position activations of every layer, head and neuron, plus RMS curves."""
    ar, p = batch.ar, batch.last
    cap = {"out": {}, "heads": {}, "neur": {}, "rms": {}, "rms_final": None}
    handles = []

    def norm_pre(mod, inp):
        cap["rms_final"] = rms(inp[0]).detach()

    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))
    for l, layer in enumerate(model.model.layers):
        def post(mod, inp, out, l=l):
            hs = out[0] if isinstance(out, tuple) else out
            cap["out"][l] = hs[ar, p].detach()
            cap["rms"][l] = rms(hs).detach()
        def opre(mod, inp, l=l):
            cap["heads"][l] = inp[0][ar, p].detach().view(batch.B, C.H, C.DH)
        def dpre(mod, inp, l=l):
            cap["neur"][l] = inp[0][ar, p].detach()
        handles.append(layer.register_forward_hook(post))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(opre))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(dpre))
    with torch.no_grad():
        met = batch.metric(C.run(model, batch).logits.float())
    for h in handles:
        h.remove()
    return met, cap


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    suite = S.build_big(tok, 50)
    ov = suite["override"]
    flat = S.flat(suite)
    off = [i for i, e in enumerate(flat) if e["task"] == "override"]
    b = C.Batch(ov)
    clean_b = C.Batch([dict(task="override", ids=e["clean"], target=e["target"], foil=e["foil"], prompt="") for e in ov])
    stale_b = C.Batch([dict(task="override", ids=e["stale"], target=e["target"], foil=e["foil"], prompt="") for e in ov])

    base = C.metrics(model, b)
    clean_m = C.metrics(model, clean_b)
    stale_m = C.metrics(model, stale_b)
    C.log(f"[base] override {base.mean():+.3f} (frac>0 {float((base>0).float().mean()):.2f}), "
          f"clean {clean_m.mean():+.3f} ({float((clean_m>0).float().mean()):.2f}), "
          f"stale {stale_m.mean():+.3f} ({float((stale_m>0).float().mean()):.2f})")

    ids = C.text_ids(tok, 2048)
    base_ppl, _ = C.perplexity(model, ids)

    # reference RMS curves for pinning: override run and wiki run
    _, cap_ov = capture_clean(model, b)
    with torch.no_grad():
        x = torch.tensor([ids[:512]], device="cuda")
        cap_wiki = {"rms_final": None}
        def norm_pre(mod, inp):
            cap_wiki["rms_final"] = rms(inp[0]).detach()
        hd = model.model.norm.register_forward_pre_hook(norm_pre)
        model(input_ids=x, use_cache=False)
        hd.remove()

    con.execute("DROP TABLE IF EXISTS repair")
    con.execute("CREATE TABLE repair (condition TEXT, ppl_delta REAL, metric REAL, frac_pass REAL, note TEXT)")
    con.execute("DROP TABLE IF EXISTS patching")
    con.execute("CREATE TABLE patching (kind TEXT, name TEXT, layer INT, metric REAL, note TEXT)")

    # ---------------- Part A: repair ----------------
    dla = {}
    for l, h in con.execute("select distinct layer, head from head_dla_big"):
        v = con.execute("select avg(dla) from head_dla_big where task='override' and layer=? and head=?", (l, h)).fetchone()[0]
        dla[(l, h)] = v
    neg = [k for k, v in sorted(dla.items(), key=lambda kv: kv[1])[:5]]
    pos = [k for k, v in sorted(dla.items(), key=lambda kv: -kv[1])[:5]]
    C.log(f"[dla] neg {neg} sum {sum(dla[k] for k in neg):+.2f}; pos {pos} sum {sum(dla[k] for k in pos):+.2f}")

    # per-prompt means of each head slice (mean ablation), from the reference run
    means = {}
    handles = []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            x = inp[0].detach()
            mm = b.mask[:, :, None].to(x.dtype)
            means[l] = ((x * mm).sum(1) / mm.sum(1)).view(b.B, C.H, C.DH)
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    with torch.no_grad():
        C.run(model, b)
    for h in handles:
        h.remove()

    # dataset mean per head slice, for the perplexity pass (one long document)
    mean_ds = {(l, h): means[l][:, h].mean(0) for l in range(C.L) for h in range(C.H)}

    # norm-matched control by mean |activation| at the last position
    norms = torch.zeros(C.L, C.H)
    for l in range(C.L):
        norms[l] = cap_ov["heads"][l].abs().mean((0, 2))

    def match(members):
        used = set(members)
        out = []
        for (l, h) in members:
            t = float(norms[l, h])
            best, bd = None, 1e9
            for l2 in range(C.L):
                for h2 in range(C.H):
                    if (l2, h2) in used:
                        continue
                    d = abs(float(norms[l2, h2]) - t)
                    if d < bd:
                        best, bd = (l2, h2), d
            used.add(best)
            out.append(best)
        return out

    ctrl = match(neg)

    def run(name, edits, pin=None, note="", edits_ppl=None):
        with edit_heads(model, edits):
            if pin == "ov":
                with pin_rms(model, cap_ov["rms_final"]):
                    m = C.metrics(model, b)
            else:
                m = C.metrics(model, b)
        with edit_heads(model, edits_ppl if edits_ppl is not None else edits):
            if pin == "wiki":
                with pin_rms(model, cap_wiki["rms_final"]):
                    ppl, _ = C.perplexity(model, ids)
            elif pin == "ov":
                ppl = float("nan")  # bulk ppl undefined under a per-prompt pin
            else:
                ppl, _ = C.perplexity(model, ids)
        d = float((m - base).mean())
        frac = float((m > 0).float().mean())
        con.execute("INSERT INTO repair VALUES (?,?,?,?,?)", (name, float(ppl - base_ppl), d, frac, note))
        con.commit()
        C.log(f"[repair] {name:26s} ppl {ppl-base_ppl:+.4f} metric {d:+.3f} frac>0 {frac:.2f}  {note}")

    run("zero_neg", {k: 0.0 for k in neg}, note="zero 5 foil-DLA heads")
    run("zero_ctrl", {k: 0.0 for k in ctrl}, note="norm-matched 5")
    run("zero_neg_pin", {k: 0.0 for k in neg}, pin="ov", note="+ final RMS pinned")
    run("zero_ctrl_pin", {k: 0.0 for k in ctrl}, pin="ov", note="+ final RMS pinned")
    run("mean_neg", {k: means[k[0]][:, k[1]].detach() for k in neg},
        edits_ppl={k: mean_ds[k] for k in neg}, note="mean-ablate 5 foil-DLA heads")
    run("mean_ctrl", {k: means[k[0]][:, k[1]].detach() for k in ctrl},
        edits_ppl={k: mean_ds[k] for k in ctrl}, note="mean-ablate norm-matched 5")
    run("double_pos", {k: 2.0 for k in pos}, note="2x 5 target-DLA heads")
    run("double_pos_pin", {k: 2.0 for k in pos}, pin="ov", note="+ final RMS pinned")

    # ---------------- Part B: counterfactual patching ----------------
    p_ov = b.last  # clean prompts have their own last index; both are 'the answer position'
    _, cap_cl = capture_clean(model, clean_b)
    _, cap_st = capture_clean(model, stale_b)
    C.log(f"[patch] clean metric {float(clean_m.mean()):+.3f}")

    curve = []
    with torch.no_grad():
        for l in range(C.L):
            with patch_layer(model, l, cap_cl["out"][l], p_ov):
                m = C.metrics(model, b)
            curve.append(float(m.mean()))
            con.execute("INSERT INTO patching VALUES (?,?,?,?,?)", ("layer_clean", f"L{l}", l, float(m.mean()), "clean -> override at last pos"))
        for l in range(C.L):
            with patch_layer(model, l, cap_st["out"][l], p_ov):
                m = C.metrics(model, b)
            con.execute("INSERT INTO patching VALUES (?,?,?,?,?)", ("layer_stale", f"L{l}", l, float(m.mean()), "stale -> override (direction control)"))
    con.commit()
    # The informative site is the layer with the steepest incremental gain, not
    # the curve maximum: patching the last layer is nearly the clean readout itself.
    gain = [curve[0] - float(base.mean())] + [curve[l] - curve[l - 1] for l in range(1, C.L)]
    best = int(max(range(C.L), key=lambda l: gain[l]))
    C.log(f"[patch] steepest gain at L{best} ({gain[best]:+.3f} nats); curve max L{int(max(range(C.L), key=lambda l: curve[l]))} "
          f"{max(curve):+.3f}; L0 {curve[0]:+.3f} L24 {curve[24]:+.3f} L25 {curve[25]:+.3f} L27 {curve[-1]:+.3f}")

    # per-head patching at the best layer and its neighbours
    heads_rows = []
    layers = sorted({max(0, best - 1), best, min(C.L - 1, best + 1)})
    for l in layers:
        for h in range(C.H):
            with patch_heads(model, l, h, cap_cl["heads"][l][:, h, :], p_ov):
                m = float(C.metrics(model, b).mean())
            heads_rows.append(("head_clean", f"L{l}H{h}", l, m, h))
    for h in range(C.H):
        with patch_heads(model, best, h, cap_st["heads"][best][:, h, :], p_ov):
            m = float(C.metrics(model, b).mean())
        con.execute("INSERT INTO patching VALUES (?,?,?,?,?)",
                    ("head_stale", f"L{best}H{h}", best, m, f"head {h} stale->override (direction control)"))
    con.executemany("INSERT INTO patching (kind,name,layer,metric,note) VALUES (?,?,?,?,?)",
                    [(k, n, l, m, f"head {h} clean->override") for k, n, l, m, h in heads_rows])
    con.commit()
    top_heads = sorted(heads_rows, key=lambda r: -r[3])[:5]
    C.log("[patch] top recovering heads: " + " ".join(f"{r[1]}:{r[3]:+.2f}" for r in top_heads))

    # per-neuron patching at the best layer: top-50 by clean-override DLA difference
    from cx_neurons import direct
    _, _dc, dn_c, uc = direct(model, clean_b, want_neurons=True)
    _, _do, dn_o, uo = direct(model, b, want_neurons=True)
    a_c = dn_c[best].sum(0)
    a_o = dn_o[best].sum(0)
    diff = a_c - a_o
    vals, inds = diff.abs().topk(50)
    rows = []
    with torch.no_grad():
        for ii in inds:
            n = int(ii)
            with patch_neurons(model, best, n, cap_cl["neur"][best][:, n], p_ov):
                m = float(C.metrics(model, b).mean())
            rows.append(("neuron_clean", f"L{best}N{n}", best, m, n))
    rand = torch.randint(0, C.I, (50,), generator=torch.Generator().manual_seed(5))
    for ii in rand:
        n = int(ii)
        with patch_neurons(model, best, n, cap_cl["neur"][best][:, n], p_ov):
            m = float(C.metrics(model, b).mean())
        rows.append(("neuron_random", f"L{best}N{n}", best, m, n))
    con.executemany("INSERT INTO patching (kind,name,layer,metric,note) VALUES (?,?,?,?,?)",
                    [(k, n, l, m, f"neuron {h} clean->override") for k, n, l, m, h in rows])
    con.commit()
    top_n = sorted([r for r in rows if r[0] == "neuron_clean"], key=lambda r: -r[3])[:5]
    rnd = [r[3] for r in rows if r[0] == "neuron_random"]
    C.log(f"[patch] neurons L{best}: top5 " + " ".join(f"{r[1]}:{r[3]:+.2f}" for r in top_n)
          + f" | random mean {sum(rnd)/len(rnd):+.3f} max {max(rnd):+.3f}")
    C.log("[repair/patch] done")


if __name__ == "__main__":
    main()
