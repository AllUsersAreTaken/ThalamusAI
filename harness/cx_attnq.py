"""Part 20c: where does the 9-item residue live? Late attention under query-only gating.

Part 20b: `ladder3q` (trained with the mask on) scores 139/150 on held-out conflict
memos when only the last 16 prompt tokens are gated, and 148/150 when every prompt
token is gated.  Under query-only gating every document position runs at g = 1, so its
K/V in L10-L17 is bit-identical to the frozen model: the 139 solved items can only be
steered from the question side.  The 9-item residue is where something else is needed.

This re-runs Part 13's readout on that router, split by outcome:

  attn   at the answer position, mean over heads, summed over every position holding
         the updated value (target) and the stale value (foil), layers 19-26, for
         three forwards of the same items: base, query-only (last 16 gated), full
         gating.  `up - st` is the stale-vs-updated readout: positive means attention
         prefers the correction.

  split  A = solved by query-only (139), B = solved only by full gating (the residue),
         C = solved only by query-only (if any).  Between-group differences are
         descriptive (the group is defined by the outcome); the paired full-vs-query
         delta on the same item is the cleaner cell.

python harness/cx_attnq.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import torch
from scipy.stats import mannwhitneyu

import cx_common as C
import cx_thal2 as T2

MASK = 16
ARM = "ladder3q"
BS = 6
LAYERS = tuple(range(19, 27))


def configure():
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16


def set_mask(obj, b, n):
    if n is None:
        obj.mask = None
        return
    m = torch.zeros((b.B, b.T), device=b.ids.device)
    for i in range(b.B):
        end = int(b.last[i]) + 1
        m[i, max(0, end - n):end] = 1.0
    obj.mask = m


@torch.no_grad()
def readout(model, obj, ents):
    """Per item: three logit diffs and three (up, st) attention pairs per layer."""
    rows = []
    for i in range(0, len(ents), BS):
        b = C.Batch(ents[i:i + BS])
        outs = {}
        for cfg in ("base", "q", "full"):
            if cfg == "base":
                obj.enabled = False
                set_mask(obj, b, None)
            else:
                obj.enabled = True
                set_mask(obj, b, MASK if cfg == "q" else None)
            o = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False,
                      output_attentions=True)
            lg = o.logits.float()
            lp = lg[b.ar, b.last]
            outs[cfg] = (lp[b.ar, b.target] - lp[b.ar, b.foil]).cpu().numpy(), o.attentions
        obj.mask = None
        for j, it in enumerate(b.items):
            last = int(b.last[j])
            up = [k for k, x in enumerate(it["ids"]) if x == it["target"]]
            st = [k for k, x in enumerate(it["ids"]) if x == it["foil"]]
            rec = {"d_base": float(outs["base"][0][j]), "d_q": float(outs["q"][0][j]),
                   "d_full": float(outs["full"][0][j]), "n_up": len(up), "n_st": len(st)}
            for l in LAYERS:
                for cfg in ("base", "q", "full"):
                    a = outs[cfg][1][l][j, :, last, :].float().mean(0)
                    rec[f"{cfg}_{l}"] = (float(a[up].sum()) if up else float("nan"),
                                         float(a[st].sum()) if st else float("nan"))
            rows.append(rec)
        del outs
    return rows


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    configure()
    obj, params, teardown = T2.build_arm(model, ARM, 0)
    obj.eval()
    T2.LENGTH_MATCH = False
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]
    m = len(ents)

    rows = readout(model, obj, ents)
    teardown()
    q = np.array([r["d_q"] > 0 for r in rows])
    f = np.array([r["d_full"] > 0 for r in rows])
    C.log(f"[attnq] {ARM} query-only {q.sum()}/{m} full {f.sum()}/{m} "
          f"| both {int((q & f).sum())} only-query {int((q & ~f).sum())} "
          f"only-full {int((~q & f).sum())} neither {int((~q & ~f).sum())}")

    con.execute("CREATE TABLE IF NOT EXISTS attnq (arm TEXT, grp TEXT, layer INT, n INT, "
                "up_q REAL, st_q REAL, up_f REAL, st_f REAL, up_b REAL, st_b REAL, "
                "d_qf REAL, mw_p REAL)")
    con.execute("DELETE FROM attnq")
    con.commit()

    grp = {"A_solved_q": q, "B_only_full": f & ~q}
    for l in LAYERS:
        stats = {}
        for name, sel in grp.items():
            idx = [i for i in range(m) if sel[i]]
            if not idx:
                continue
            uq = np.array([rows[i][f"q_{l}"][0] for i in idx])
            sq = np.array([rows[i][f"q_{l}"][1] for i in idx])
            uf = np.array([rows[i][f"full_{l}"][0] for i in idx])
            sf = np.array([rows[i][f"full_{l}"][1] for i in idx])
            ub = np.array([rows[i][f"base_{l}"][0] for i in idx])
            sb = np.array([rows[i][f"base_{l}"][1] for i in idx])
            stats[name] = dict(n=len(idx), uq=uq, sq=sq, uf=uf, sf=sf, ub=ub, sb=sb)
        if "A_solved_q" not in stats:
            continue
        a, b_ = stats["A_solved_q"], stats.get("B_only_full")
        dq = (a["uq"] - a["sq"]) - (a["ub"] - a["sb"])          # query-only vs base
        line = (f"[attnq] L{l} A n={a['n']} up-st base {np.nanmean(a['ub']-a['sb']):+.4f} "
                f"q {np.nanmean(a['uq']-a['sq']):+.4f} full {np.nanmean(a['uf']-a['sf']):+.4f} "
                f"| d(base->q) {np.nanmean(dq):+.4f}")
        if b_ is not None:
            dqf_b = (b_["uf"] - b_["sf"]) - (b_["uq"] - b_["sq"])
            dqf_a = (a["uf"] - a["sf"]) - (a["uq"] - a["sq"])
            try:
                p = float(mannwhitneyu(dqf_a, dqf_b, alternative="two-sided").pvalue)
            except ValueError:
                p = float("nan")
            line += (f" || B n={b_['n']} base {np.nanmean(b_['ub']-b_['sb']):+.4f} "
                     f"q {np.nanmean(b_['uq']-b_['sq']):+.4f} "
                     f"full {np.nanmean(b_['uf']-b_['sf']):+.4f} "
                     f"| full-q {np.nanmean(dqf_b):+.4f} +{int((dqf_b>0).sum())}/"
                     f"{int(np.isfinite(dqf_b).sum())} | MW p {p:.1e}")
            con.execute("INSERT INTO attnq VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ARM, "A_solved_q", l, a["n"], float(np.nanmean(a["uq"])),
                         float(np.nanmean(a["sq"])), float(np.nanmean(a["uf"])),
                         float(np.nanmean(a["sf"])), float(np.nanmean(a["ub"])),
                         float(np.nanmean(a["sb"])), float(np.nanmean(dqf_a)), p))
            con.execute("INSERT INTO attnq VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ARM, "B_only_full", l, b_["n"], float(np.nanmean(b_["uq"])),
                         float(np.nanmean(b_["sq"])), float(np.nanmean(b_["uf"])),
                         float(np.nanmean(b_["sf"])), float(np.nanmean(b_["ub"])),
                         float(np.nanmean(b_["sb"])), float(np.nanmean(dqf_b)), p))
        else:
            con.execute("INSERT INTO attnq VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ARM, "A_solved_q", l, a["n"], float(np.nanmean(a["uq"])),
                         float(np.nanmean(a["sq"])), float(np.nanmean(a["uf"])),
                         float(np.nanmean(a["sf"])), float(np.nanmean(a["ub"])),
                         float(np.nanmean(a["sb"])), float(np.nanmean(dqf_a)), float("nan")))
        con.commit()
        C.log(line)

    resid = [i for i in range(m) if f[i] and not q[i]]
    C.log(f"[attnq] residue items: {resid}")
    for i in resid:
        C.log(f"[attnq]   memo {ents[i]['memo']} trap={ents[i]['trap']} "
              f"d_base {rows[i]['d_base']:+.2f} d_q {rows[i]['d_q']:+.2f} "
              f"d_full {rows[i]['d_full']:+.2f} up/st {rows[i]['n_up']}/{rows[i]['n_st']}")
    C.log("[attnq] done")


if __name__ == "__main__":
    main()
