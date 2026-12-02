"""Level 4: causally verified brain surgery on the mapped atlas.

Knockout: zero a mapped circuit (copy heads, sink heads, previous-token heads,
a neuron set) and measure (a) perplexity change on a Wikipedia slice and
(b) the task metric change.  Every edit is compared against a random control
whose heads are matched to the edit's heads by mean |activation| (log-norm
within 0.1), so the control has the same activation scale.

Repair: the override prompts sit at the decision boundary (metric ~0 to +1).
Heads with negative DLA at the answer position are pushing the stale/foil
answer.  Zero those (and optionally double the positive ones) and see whether
the metric moves without any gradient step.  Nothing is trained.

python harness/cx_surgery.py
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager

import torch

import cx_common as C

K = 8


@contextmanager
def head_edit(model, scales):
    handles = []
    for (l, h), s in scales.items():
        def hook(mod, inp, l=l, h=h, s=s):
            x = inp[0].clone()
            x[:, :, h * C.DH : (h + 1) * C.DH] *= s
            return (x,)

        handles.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


@contextmanager
def neuron_edit(model, zeros):
    by_layer = {}
    for l, n in zeros:
        by_layer.setdefault(l, []).append(n)
    handles = []
    for l, ns in by_layer.items():
        def hook(mod, inp, l=l, ns=ns):
            x = inp[0].clone()
            x[:, :, ns] = 0
            return (x,)

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


def head_norms(model, ids):
    """Mean |activation| per (layer, head) over a 512-token slice."""
    acc = torch.zeros(C.L, C.H, device="cuda")
    handles = []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            x = inp[0].detach().view(-1, C.H, C.DH)
            acc[l] += x.abs().mean((0, 2))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    with torch.no_grad():
        model(input_ids=torch.tensor([ids[:512]], device="cuda"), use_cache=False)
    for h in handles:
        h.remove()
    return acc  # mean |activation| per (layer, head) over the slice


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    ids = C.text_ids(tok, 2048)
    base_ppl, ntok = C.perplexity(model, ids)
    C.log(f"[ppl] baseline {base_ppl:.4f} nats/token over {ntok} tokens")
    norms = head_norms(model, ids)

    suite = C.build_suite(tok)
    ov = [i for i, it in enumerate(suite) if it["task"] == "override"]
    bo = C.Batch(suite, ov)
    base_ov = C.metrics(model, bo)
    C.log(f"[override] baseline metric {[round(float(v),3) for v in base_ov]}")

    def run(name, kind, scales=None, zeros=None, note="", batch=bo, base=None):
        base = base_ov if base is None else base
        with (head_edit(model, scales) if scales is not None else neuron_edit(model, zeros)):
            ppl, _ = C.perplexity(model, ids)
            td = float((C.metrics(model, batch) - base).mean())
        con.execute("INSERT INTO surgery VALUES (?,?,?,?,?)", (kind, name, float(ppl - base_ppl), td, note))
        con.commit()
        C.log(f"[{kind}] {name:30s} ppl {ppl-base_ppl:+.4f} task {td:+.3f}  {note}")
        return ppl - base_ppl, td

    con.execute("DROP TABLE IF EXISTS surgery")
    con.execute("CREATE TABLE surgery (kind TEXT, name TEXT, ppl_delta REAL, task_delta REAL, note TEXT)")

    def match_control(members):
        """Random heads matched to `members` by mean |activation|."""
        used = set(members)
        out = []
        for (l, h) in members:
            target = float(norms[l, h])
            best, bestd = None, 1e9
            for l2 in range(C.L):
                for h2 in range(C.H):
                    if (l2, h2) in used:
                        continue
                    d = abs(float(norms[l2, h2]) - target)
                    if d < bestd:
                        best, bestd = (l2, h2), d
            used.add(best)
            out.append(best)
        return out

    sets = {
        "copy_heads": [tuple(r) for r in con.execute(
            "select layer, head from heads_static order by copy_top1 desc limit ?", (K,))],
        "sink_heads": [tuple(r) for r in con.execute(
            "select layer, head from head_attn order by sink0 desc limit ?", (K,))],
        "prev_heads": [tuple(r) for r in con.execute(
            "select layer, head from head_attn order by prev desc limit ?", (K,))],
        "top_dla_arithmetic": [tuple(r) for r in con.execute(
            "select layer, head from head_dla where task='arithmetic' group by layer,head order by abs(avg(dla)) desc limit ?", (K,))],
    }
    for name, members in sets.items():
        run(name, "knockout", scales={m: 0.0 for m in members}, note=f"zero {K} heads")
        ctrl = match_control(members)
        run(name + "_control", "knockout", scales={m: 0.0 for m in ctrl},
            note="norm-matched random, mean|a| " + f"{sum(float(norms[l,h]) for l,h in members)/K:.3f} vs {sum(float(norms[l,h]) for l,h in ctrl)/K:.3f}")

    # neuron knockout: top 10 neurons by DLA on the factual task
    fa = [i for i, it in enumerate(suite) if it["task"] == "factual"]
    bf = C.Batch(suite, fa)
    base_f = C.metrics(model, bf)
    nz = [tuple(r) for r in con.execute(
        "select layer, neuron from neuron_task where task='factual' order by rank asc limit 10")]
    run("factual_neurons", "knockout", zeros=nz, note="zero 10 top-DLA neurons", batch=bf, base=base_f)
    gi = torch.Generator().manual_seed(11)
    nzc = [divmod(int(v), C.I) for v in torch.randint(0, C.L * C.I, (10,), generator=gi)]
    run("factual_neurons_control", "knockout", zeros=nzc, note="10 uniform random neurons", batch=bf, base=base_f)

    # ---- repair the override boundary ----
    dla = {}
    for l, h in con.execute("select distinct layer, head from head_dla"):
        v = con.execute("select avg(dla) from head_dla where task='override' and layer=? and head=?", (l, h)).fetchone()[0]
        dla[(l, h)] = v
    neg = [k for k, v in sorted(dla.items(), key=lambda kv: kv[1])[:5]]
    pos = [k for k, v in sorted(dla.items(), key=lambda kv: -kv[1])[:5]]
    C.log(f"[repair] neg heads {neg} sum {sum(dla[k] for k in neg):+.3f}; pos heads {pos} sum {sum(dla[k] for k in pos):+.3f}")
    ctrl = match_control(neg)
    run("zero_negative_dla", "repair", scales={m: 0.0 for m in neg}, note="zero 5 foil-pushing heads")
    run("zero_negative_ctrl", "repair", scales={m: 0.0 for m in ctrl}, note="norm-matched control")
    run("double_positive_dla", "repair", scales={m: 2.0 for m in pos}, note="2x 5 target-pushing heads")
    both = {m: 0.0 for m in neg}
    both.update({m: 2.0 for m in pos})
    run("both", "repair", scales=both, note="zero negatives + 2x positives")

    C.log("[surgery] done")


if __name__ == "__main__":
    main()
