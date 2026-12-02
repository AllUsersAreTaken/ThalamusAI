"""Level 8e: where does the cue go?  Compare per-position residuals, base vs swap.

Both prompts have identical length and differ only at the cue token.  For every
layer, compute the mean L2 distance between the two runs at each position and
report the biggest divergences.  Positions that diverge early are where the
supersession signal has been copied; the cue token itself will always diverge.

python harness/cx_copysite.py
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_suite as S


def capture_all(model, batch):
    cap = {}
    handles = [layer.register_forward_hook(
        lambda m, i, o, l=l: cap.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, batch)
    for h in handles:
        h.remove()
    return cap


def main():
    tok, model = C.load_model()
    ov = S.build_big(tok, 50)["override"]
    cue_id = tok.encode(" Correction", add_special_tokens=False)[0]
    alt_id = tok.encode(" Also", add_special_tokens=False)[0]
    keep = [i for i, e in enumerate(ov) if cue_id in e["ids"]]
    bo = C.Batch([ov[i] for i in keep])
    cf = []
    for i in keep:
        ids = list(ov[i]["ids"])
        ids[ids.index(cue_id)] = alt_id
        cf.append(dict(task="mp", ids=ids, target=ov[i]["target"], foil=ov[i]["foil"], prompt=""))
    cb = C.Batch(cf)
    p_cue = [ov[i]["ids"].index(cue_id) for i in keep]
    p_val = [ov[i]["ids"].index(ov[i]["target"]) for i in keep]
    p_st = [ov[i]["ids"].index(ov[i]["foil"]) for i in keep]

    a = capture_all(model, bo)
    b = capture_all(model, cb)
    T = bo.T
    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS copysite")
    con.execute("CREATE TABLE copysite (layer INT, pos INT, dist REAL, role TEXT)")
    rows = []
    for l in range(C.L):
        d = (a[l] - b[l]).pow(2).sum(-1).sqrt()  # (B,T)
        m = d.mean(0)  # (T,)
        for p in range(T):
            role = ""
            if p in p_cue:
                role = "cue"
            elif p in p_val:
                role = "value"
            elif p in p_st:
                role = "stale"
            rows.append((l, p, float(m[p]), role))
        top = m.topk(4).indices.tolist()
        C.log(f"[copy] L{l:2d} top positions {top} dist {[round(float(m[p]),2) for p in top]} "
              f"cue {float(m[p_cue[0]]):.2f} value {float(m[p_val[0]]):.2f}")
    con.executemany("INSERT INTO copysite VALUES (?,?,?,?)", rows)
    con.commit()

    # which positions are non-cue and still large at L8 / L12 / L16?
    for l in (4, 8, 12, 16, 20):
        q = con.execute("select pos, round(dist,2), role from copysite where layer=? order by dist desc limit 5", (l,)).fetchall()
        C.log(f"[copy] L{l} top: " + ", ".join(f"p{p}({r or '?'}) {d}" for p, d, r in q))
    C.log("[copy] done")


if __name__ == "__main__":
    main()
