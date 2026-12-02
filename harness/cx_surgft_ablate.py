"""Joint ablation of the 8-head sets used by the surgical fine-tuning pilot.

The pilot's avoidance arms asked whether heads that look disposable can be
fine-tuned without damage. That question has a cheaper, training-free form: if a
set of heads is genuinely spare capacity, zeroing all eight at once should cost
nothing. If it does cost something, the atlas column used to pick them was never a
redundancy measurement and the fine-tuning result is not about spare capacity.

No training, no gradients. Zeroing the head's 128 o_proj input channels removes
its write from the residual stream at every position. Perplexity is the functional
measure; the 12 families are compared against the stored untrained rows.

Tables: none written (stdout only); head sets are read from surgft_heads or
recomputed with the same seeds as the pilot.

python harness/cx_surgft_ablate.py
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_surgft as S

DH = C.DH


def ablate(model, heads):
    hs = []
    for l, h in heads:
        mod = model.model.layers[l].self_attn.o_proj
        s = slice(h * DH, (h + 1) * DH)

        def pre(m, inp, s=s):
            x = inp[0].clone()
            x[..., s] = 0.0
            return (x,) + tuple(inp[1:])

        hs.append(mod.register_forward_pre_hook(pre))
    return hs


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    train, held = S.rag_split(tok, n=150, seed=1234)
    na = S.head_norms(model, train[:32])

    circ = [tuple(r) for r in con.execute(
        "select layer, head from surgft_heads where task='override' and arm='circuit_wo'")
        .fetchall()]
    sets = {"circuit": circ}
    for extra, name in ((0, "rand"), (2, "rand2"), (3, "rand3")):
        sets[name] = S.pick_random_heads(
            na, circ, seed=sum(ord(c) for c in "override") + 7919 * extra)
    sets["spare"] = S.pick_spare_heads(con, na, min_layer=0)
    sets["spare_late"] = S.pick_spare_heads(con, na, min_layer=20)
    sets["spare_abl"] = S.pick_ablate_spare(con)

    bfam = dict(con.execute(
        "select family, metric from surgft_base_fam where task='override'").fetchall())
    p0 = S.ppl_eval(model, tok)
    C.log(f"\n[base] ppl {p0:.4f}")
    C.log(f"{'set':12s} {'ppl':>8s} {'dppl%':>7s} {'maxColl':>8s} {'meanColl':>9s}  heads")
    for name, heads in sets.items():
        hs = ablate(model, heads)
        ppl = S.ppl_eval(model, tok)
        fam = S.family_eval(model, con, tok)
        for h in hs:
            h.remove()
        coll = [abs(m - bfam[f]) for f, (m, _) in fam.items() if f in bfam and f != "override"]
        C.log(f"{name:12s} {ppl:8.4f} {100*(ppl-p0)/p0:+7.2f} {max(coll):8.2f} "
              f"{sum(coll)/len(coll):9.2f}  " + " ".join(f"L{l}H{h}" for l, h in heads))


if __name__ == "__main__":
    main()
