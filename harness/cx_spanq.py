"""Part 20d: which document positions carry the repair -- stale-key suppression or updated-key promotion?

Part 20c left the 10 residue items needing a document-token K/V rewrite but did not
say which tokens.  The mask is already per position, so this is a span ablation on the
same 150 memos and the same routers:

  q        last 16 prompt tokens only (the Part 20b deployment cell)
  q+U      + every position holding the updated value (the target token)
  q+S      + every position holding the stale value (the foil token)
  q+U+S    + both value tokens
  q+D      + every other document position (all prompt tokens except the value tokens)
  full     every prompt token

If the repair is updated-key promotion, q+U should recover most of the full-gating
accuracy on the residue.  If it is stale-key suppression, q+S should.  If neither,
the repair is distributed over the document and neither value token is special.

python harness/cx_spanq.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import torch
from scipy.stats import binomtest

import cx_common as C
import cx_thal2 as T2

MASK = 16
CONFIGS = (("q", None), ("q+U", "up"), ("q+S", "st"), ("q+U+S", "both"),
           ("q+D", "doc"), ("full", "all"),
           ("q+R20", "rand:20"), ("q+R60", "rand:60"), ("q+R140", "rand:140"))


def configure():
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16


def mask_for(b, extra, nq=MASK):
    m = torch.zeros((b.B, b.T), device=b.ids.device)
    for j, it in enumerate(b.items):
        end = len(it["ids"])
        m[j, max(0, end - nq):end] = 1.0
        if extra is None:
            continue
        up = [k for k, x in enumerate(it["ids"]) if x == it["target"]]
        st = [k for k, x in enumerate(it["ids"]) if x == it["foil"]]
        if extra == "up":
            idx = up
        elif extra == "st":
            idx = st
        elif extra == "both":
            idx = up + st
        elif extra == "all":
            idx = list(range(end))
        elif extra.startswith("rand:"):
            # dose control: same number of document positions, chosen at random
            k = int(extra.split(":")[1])
            pool = [p for p in range(max(0, end - nq))]
            rng = np.random.RandomState(int(it["memo"]) * 7919 + k)
            idx = list(rng.choice(pool, size=min(k, len(pool)), replace=False))
        else:                                     # every doc token except the values
            skip = set(up) | set(st)
            idx = [k for k in range(end) if k not in skip]
        m[j, idx] = 1.0
    return m


@torch.no_grad()
def run(model, obj, ents, extra, chunk=12):
    vals = []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        obj.enabled = True
        obj.mask = mask_for(b, extra)
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append((lp[b.ar, b.target] - lp[b.ar, b.foil]).cpu().numpy())
    obj.mask = None
    return np.concatenate(vals)


@torch.no_grad()
def base_run(model, obj, ents, chunk=12):
    obj.enabled = False
    obj.mask = None
    vals = []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append((lp[b.ar, b.target] - lp[b.ar, b.foil]).cpu().numpy())
    obj.enabled = True
    return np.concatenate(vals)


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    configure()
    T2.LENGTH_MATCH = False
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]
    n = len(ents)

    con.execute("CREATE TABLE IF NOT EXISTS spanq (arm TEXT, cfg TEXT, n INT, acc REAL, "
                "res_acc REAL, res_n INT, mcnemar_p REAL)")
    con.execute("DELETE FROM spanq")
    con.commit()

    for arm in ("ladder3q", "ladder3"):
        obj, params, teardown = T2.build_arm(model, arm, 0)
        obj.eval()
        d = {"base": base_run(model, obj, ents)}
        for name, extra in CONFIGS:
            d[name] = run(model, obj, ents, extra)
        teardown()

        q = d["q"] > 0
        f = d["full"] > 0
        res = np.where(f & ~q)[0]
        C.log(f"[spanq] {arm}: q {q.sum()}/{n} full {f.sum()}/{n} residue {len(res)} "
              f"base {(d['base'] > 0).sum()}/{n}")
        for name, _ in CONFIGS:
            ok = d[name] > 0
            gain = int((~q & ok).sum())
            loss = int((q & ~ok).sum())
            p = float(binomtest(gain, gain + loss, 0.5).pvalue) if gain + loss else 1.0
            r = int(ok[res].sum()) if len(res) else 0
            C.log(f"[spanq] {arm:9s} {name:6s} acc {ok.sum():3d}/{n} "
                  f"| residue {r:2d}/{len(res)} | vs q +{gain} -{loss} p {p:.2e}")
            con.execute("INSERT INTO spanq VALUES (?,?,?,?,?,?,?)",
                        (arm, name, n, float(ok.mean()), float(r / max(len(res), 1)),
                         len(res), p))
        if len(res):
            for i in res:
                C.log(f"[spanq] {arm} memo {ents[i]['memo']:3d} " +
                      " ".join(f"{name} {d[name][i]:+.2f}" for name, _ in CONFIGS))
        con.commit()

    C.log("[spanq] done")


if __name__ == "__main__":
    main()
