"""Level 8b: if not through the value token, where does the L0 cue go?

Same corruption as cx_pathpatch.py (cue position after L0 replaced by "Also"), but
the restore site is the ANSWER position: put back all 16 heads at the last
position from the base run, layer by layer.  Where the metric recovers is where
the cue's influence enters the answer position.  Plus the correlational column:
attention from the answer position to the cue token, base vs counterfactual.

python harness/cx_bridge2.py
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_suite as S
from cx_switch import capture_pos, patch_at, patch_head_at


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    ov = S.build_big(tok, 50)["override"]
    cue_id = tok.encode(" Correction", add_special_tokens=False)[0]
    alt_id = tok.encode(" Also", add_special_tokens=False)[0]
    keep = [i for i, e in enumerate(ov) if cue_id in e["ids"]]
    bo = C.Batch([ov[i] for i in keep])
    p_cue = torch.tensor([ov[i]["ids"].index(cue_id) for i in keep])
    p_ans = bo.last
    cf = []
    for i in keep:
        ids = list(ov[i]["ids"])
        ids[ids.index(cue_id)] = alt_id
        cf.append(dict(task="mp", ids=ids, target=ov[i]["target"], foil=ov[i]["foil"], prompt=""))
    cb = C.Batch(cf)
    base = C.metrics(model, bo)
    cap_cue = capture_pos(model, cb, p_cue)

    with torch.no_grad():
        oa = C.run(model, bo, output_attentions=True)
        ob = C.run(model, cb, output_attentions=True)
    ar = torch.arange(bo.B)
    con.execute("DROP TABLE IF EXISTS path_patch2")
    con.execute("CREATE TABLE path_patch2 (kind TEXT, layer INT, head INT, metric REAL, att_base REAL, att_cf REAL)")

    C.log(f"[b2] base {float(base.mean()):+.3f}")
    rows = []
    # correlational: answer position -> cue token
    for l in range(C.L):
        a = oa.attentions[l][ar, :, p_ans, p_cue].mean(0)
        b = ob.attentions[l][ar, :, p_ans, p_cue].mean(0)
        for h in range(C.H):
            rows.append(("attn_ans_to_cue", l, h, float("nan"), float(a[h]), float(b[h])))

    # causal: restore all heads at the answer position, then per head at the best layer
    hcap = {}
    handles = [layer.self_attn.o_proj.register_forward_pre_hook(
        lambda m, i, l=l: hcap.__setitem__(l, i[0].detach()[ar, p_ans].view(bo.B, C.H, C.DH)))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, bo)
    for h in handles:
        h.remove()

    curve = []
    with torch.no_grad():
        for l in range(C.L):
            def hook(mod, inp, l=l):
                x = inp[0].clone()
                x[ar, p_ans] = hcap[l].reshape(bo.B, -1)
                return (x,)
            with patch_at(model, 0, cap_cue[0], p_cue):
                hd = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook)
                m = float(C.metrics(model, bo).mean())
                hd.remove()
            curve.append(m)
            C.log(f"[b2] L{l:2d} all-heads restore at answer {m:+.2f}")
    con.executemany("INSERT INTO path_patch2 VALUES (?,?,?,?,NULL,NULL)",
                    [("ans_all_heads", l, -1, curve[l]) for l in range(C.L)])

    best = max(range(C.L), key=lambda l: curve[l])
    if curve[best] > -1.0:  # only meaningful if the restore actually recovers
        heads = []
        with torch.no_grad():
            for h in range(C.H):
                with patch_at(model, 0, cap_cue[0], p_cue):
                    with patch_head_at(model, best, h, hcap[best][:, h, :], p_ans):
                        heads.append((h, float(C.metrics(model, bo).mean())))
        con.executemany("INSERT INTO path_patch2 VALUES (?,?,?,?,NULL,NULL)",
                        [("ans_head", best, h, v) for h, v in heads])
        C.log(f"[b2] L{best} head-level: " + " ".join(f"H{h}:{v:+.2f}" for h, v in sorted(heads, key=lambda kv: -kv[1])[:6]))
    else:
        C.log(f"[b2] best recovery only {curve[best]:+.2f} at L{best}: answer-position restore does not recover the cue either")

    # where is answer->cue attention largest, and does it collapse in the counterfactual?
    top = sorted([r for r in rows if r[0] == "attn_ans_to_cue"], key=lambda r: -r[4])[:6]
    C.log("[b2] largest answer->cue attention (base -> counterfactual):")
    for r in top:
        C.log(f"   L{r[1]:2d}H{r[2]:2d} {r[4]:.3f} -> {r[5]:.3f}")
    con.commit()
    C.log("[b2] done")


if __name__ == "__main__":
    main()
