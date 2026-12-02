"""Level 8a: the L0 -> value-token bridge, by path patching.

Setup (43 override prompts that contain the literal cue token):
  base        "… Monday. Correction: … Friday."   metric +2.58
  corrupt     cue position after L0 replaced by the "Also" version (metric -1.55)
  restore     in the corrupted run, put back one head's output at the VALUE token
              position from the base run.  If the metric recovers, that head is a
              channel through which the L0 tag reaches the value token.

Also computed: attention from the value token to the cue token per (layer, head) in
the base vs "Also" prompt (correlational support), and the per-layer ceiling of
restoring all 16 heads at the value position.

python harness/cx_pathpatch.py
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_suite as S
from cx_switch import capture_heads_pos, capture_pos, patch_at, patch_head_at


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    ov = S.build_big(tok, 50)["override"]
    cue_id = tok.encode(" Correction", add_special_tokens=False)[0]
    alt_id = tok.encode(" Also", add_special_tokens=False)[0]
    keep = [i for i, e in enumerate(ov) if cue_id in e["ids"]]
    C.log(f"[pp] {len(keep)}/{len(ov)} prompts carry the cue token")

    bo = C.Batch([ov[i] for i in keep])
    p_cue = torch.tensor([ov[i]["ids"].index(cue_id) for i in keep])
    p_val = torch.tensor([ov[i]["ids"].index(ov[i]["target"]) for i in keep])
    cf = []
    for i in keep:
        ids = list(ov[i]["ids"])
        ids[ids.index(cue_id)] = alt_id
        cf.append(dict(task="mp", ids=ids, target=ov[i]["target"], foil=ov[i]["foil"], prompt=""))
    cb = C.Batch(cf)
    base = C.metrics(model, bo)
    C.log(f"[pp] base metric {float(base.mean()):+.3f} frac {float((base>0).float().mean()):.2f}")

    # attention from the value token to the cue token, base vs counterfactual
    with torch.no_grad():
        oa = C.run(model, bo, output_attentions=True)
        ob = C.run(model, cb, output_attentions=True)
    att = {}
    ar = torch.arange(bo.B)
    for l in range(1, 12):
        a = oa.attentions[l][ar, :, p_val, p_cue]  # (B,H): value row -> cue key
        b = ob.attentions[l][ar, :, p_val, p_cue]
        att[l] = (a.mean(0), b.mean(0))

    # corrupt the cue after L0
    cap_cue = capture_pos(model, cb, p_cue)
    with torch.no_grad():
        with patch_at(model, 0, cap_cue[0], p_cue):
            corrupted = float(C.metrics(model, bo).mean())
    C.log(f"[pp] corrupted (cue replaced at L0) {corrupted:+.3f}")

    hcap = capture_heads_pos(model, bo, p_val)
    con.execute("DROP TABLE IF EXISTS path_patch")
    con.execute("CREATE TABLE path_patch (kind TEXT, layer INT, head INT, metric REAL, att_base REAL, att_cf REAL)")
    rows = []
    with torch.no_grad():
        for l in range(1, 12):
            for h in range(C.H):
                with patch_at(model, 0, cap_cue[0], p_cue):
                    with patch_head_at(model, l, h, hcap[l][:, h, :], p_val):
                        m = float(C.metrics(model, bo).mean())
                rows.append(("head", l, h, m, float(att[l][0][h]), float(att[l][1][h])))
            with patch_at(model, 0, cap_cue[0], p_cue):
                with patch_head_at(model, l, 0, hcap[l][:, 0, :], p_val):
                    pass
            # ceiling: restore all heads at this layer (needs one hook for the row)
            def allhook(mod, inp, l=l):
                x = inp[0].clone()
                x[torch.arange(x.shape[0]), p_val] = hcap[l].reshape(x.shape[0], -1)
                return (x,)
            with patch_at(model, 0, cap_cue[0], p_cue):
                hd = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(allhook)
                m = float(C.metrics(model, bo).mean())
                hd.remove()
            rows.append(("layer_all", l, -1, m, float("nan"), float("nan")))
            C.log(f"[pp] L{l:2d} ceiling {m:+.2f} | best head {max((r for r in rows if r[0]=='head' and r[1]==l), key=lambda r: r[3])[2]}")
    con.executemany("INSERT INTO path_patch VALUES (?,?,?,?,?,?)", rows)
    con.commit()

    best = sorted([r for r in rows if r[0] == "head"], key=lambda r: -r[3])[:8]
    C.log("[pp] best channels (metric in the corrupted run, base "
          f"{float(base.mean()):+.2f}, corrupt {corrupted:+.2f}):")
    for r in best:
        C.log(f"   L{r[1]}H{r[2]:2d} {r[3]:+.3f}  attn val->cue {r[4]:.3f} -> {r[5]:.3f}")

    # restored together: top-5 heads
    top5 = [r for r in best[:5]]
    def multi_hook(mod, inp):
        x = inp[0].clone()
        for r in top5:
            if r[1] != cur_layer[0]:
                continue
            x[torch.arange(x.shape[0]), p_val, r[2] * C.DH : (r[2] + 1) * C.DH] = hcap[r[1]][:, r[2], :]
        return (x,)
    cur_layer = [-1]
    handles = []
    for l in sorted({r[1] for r in top5}):
        def mk(l=l):
            def hook(mod, inp):
                x = inp[0].clone()
                for r in top5:
                    if r[1] == l:
                        x[torch.arange(x.shape[0]), p_val, r[2] * C.DH : (r[2] + 1) * C.DH] = hcap[l][:, r[2], :]
                return (x,)
            return hook
        handles.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(mk()))
    with torch.no_grad():
        with patch_at(model, 0, cap_cue[0], p_cue):
            m5 = float(C.metrics(model, bo).mean())
    for hd in handles:
        hd.remove()
    C.log(f"[pp] top-5 heads restored together: {m5:+.3f} (corrupt {corrupted:+.2f}, base {float(base.mean()):+.2f})")
    con.execute("INSERT INTO path_patch VALUES ('top5', -1, -1, ?, NULL, NULL)", (m5,))
    con.commit()
    C.log("[pp] done")


if __name__ == "__main__":
    main()
