"""Level 8c: the proper restore test at the answer position.

The head-level restores in 8a/8b are structurally capped: x_{l+1} = x_l + attn + mlp,
so overwriting one block cannot undo what is already in x_l.  Here the whole
answer-position residual after layer l is replaced with the base run's, inside the
cue-corrupted run.  Recovery at layer l means the cue's effect is already inside
the answer-position residual by then; no recovery means it is still being read
from elsewhere at later layers.

Then per-head restore at the earliest layer that reaches half recovery.

python harness/cx_bridge3.py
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
    cap_ans = capture_pos(model, bo, p_ans)
    with torch.no_grad():
        with patch_at(model, 0, cap_cue[0], p_cue):
            corrupt = float(C.metrics(model, bo).mean())
    C.log(f"[b3] base {float(base.mean()):+.3f}, corrupt {corrupt:+.3f}")

    con.execute("DROP TABLE IF EXISTS path_patch3")
    con.execute("CREATE TABLE path_patch3 (kind TEXT, layer INT, head INT, metric REAL)")
    curve = []
    with torch.no_grad():
        for l in range(C.L):
            with patch_at(model, 0, cap_cue[0], p_cue):
                with patch_at(model, l, cap_ans[l], p_ans):
                    m = float(C.metrics(model, bo).mean())
            curve.append(m)
            C.log(f"[b3] L{l:2d} full answer-residual restore {m:+.2f}")
    con.executemany("INSERT INTO path_patch3 VALUES ('ans_resid', ?, -1, ?)", [(l, curve[l]) for l in range(C.L)])

    half = corrupt + 0.5 * (float(base.mean()) - corrupt)
    l_half = next(l for l in range(C.L) if curve[l] >= half)
    C.log(f"[b3] half recovery reached at L{l_half} ({curve[l_half]:+.2f} >= {half:+.2f})")

    # per-head restore at that layer
    ar = torch.arange(bo.B)
    hcap = {}
    handles = [layer.self_attn.o_proj.register_forward_pre_hook(
        lambda m, i, l=l: hcap.__setitem__(l, i[0].detach()[ar, p_ans].view(bo.B, C.H, C.DH)))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, bo)
    for h in handles:
        h.remove()
    heads = []
    with torch.no_grad():
        for h in range(C.H):
            with patch_at(model, 0, cap_cue[0], p_cue):
                with patch_head_at(model, l_half, h, hcap[l_half][:, h, :], p_ans):
                    heads.append((h, float(C.metrics(model, bo).mean())))
    con.executemany("INSERT INTO path_patch3 VALUES ('ans_head', ?, ?, ?)",
                    [(l_half, h, v) for h, v in heads])
    con.commit()
    C.log(f"[b3] L{l_half} head restores: " + " ".join(f"H{h}:{v:+.2f}" for h, v in sorted(heads, key=lambda kv: -kv[1])[:6]))
    C.log("[b3] done")


if __name__ == "__main__":
    main()
