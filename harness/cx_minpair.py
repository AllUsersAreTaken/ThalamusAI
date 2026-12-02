"""Level 7b: minimal-pair write-side trace.

Two counterfactuals per override prompt, both exactly aligned with the original
(equal length, exactly one differing token, so the patched position means the
same thing in both prompts):

  cue   : "Correction:" -> "Also:"        (same value, superseding cue removed)
  value : the new value -> a different value (same cue, different content)

Patching the counterfactual's hidden state at the differing position into the
original, layer by layer 0-24, locates where that difference is integrated.
Identity patches (original into original) are the control.

python harness/cx_minpair.py
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_suite as S
from cx_switch import capture_pos, patch_at, patch_head_at

SUB = [" Tuesday", " red", " attic", " Grace", " walnut", " violet", " Oslo"]


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    ov = S.build_big(tok, 50)["override"]
    b = C.Batch(ov)
    base = C.metrics(model, b)
    C.log(f"[base] override metric {float(base.mean()):+.3f} frac {float((base>0).float().mean()):.2f}")

    cue_id = tok.encode(" Correction", add_special_tokens=False)
    alt_id = tok.encode(" Also", add_special_tokens=False)
    assert len(cue_id) == 1 and len(alt_id) == 1, (cue_id, alt_id)
    subs = [tok.encode(s, add_special_tokens=False)[0] for s in SUB if len(tok.encode(s, add_special_tokens=False)) == 1]

    p_new = torch.tensor([e["ids"].index(e["target"]) for e in ov])
    p_cue = []
    cue_ids, val_ids = [], []
    bad = 0
    for e in ov:
        ids = list(e["ids"])
        if cue_id[0] not in ids:
            bad += 1
            continue
        pc = ids.index(cue_id[0])
        p_cue.append(pc)
        c1 = list(ids)
        c1[pc] = alt_id[0]
        cue_ids.append(c1)
        pn = ids.index(e["target"])
        sub = next(s for s in subs if s != e["target"])
        c2 = list(ids)
        c2[pn] = sub
        val_ids.append(c2)
    C.log(f"[mp] cue prompts built {len(cue_ids)}/{len(ov)} (missing cue {bad}); "
          f"lengths equal-by-construction, one differing token each")
    p_cue = torch.tensor(p_cue)
    keep = [i for i, e in enumerate(ov) if cue_id[0] in e["ids"]]
    bo = C.Batch([ov[i] for i in keep])
    p_new_k = p_new[keep]

    cue_b = C.Batch([dict(task="mp", ids=x, target=ov[i]["target"], foil=ov[i]["foil"], prompt="") for x, i in zip(cue_ids, keep)])
    val_b = C.Batch([dict(task="mp", ids=x, target=ov[i]["target"], foil=ov[i]["foil"], prompt="") for x, i in zip(val_ids, keep)])
    mc, mv = C.metrics(model, cue_b), C.metrics(model, val_b)
    C.log(f"[mp] counterfactual metrics: cue-swap {float(mc.mean()):+.3f} (frac {float((mc>0).float().mean()):.2f}), "
          f"value-swap {float(mv.mean()):+.3f} (frac {float((mv>0).float().mean()):.2f})")

    con.execute("DROP TABLE IF EXISTS patching_mp")
    con.execute("CREATE TABLE patching_mp (family TEXT, kind TEXT, layer INT, metric REAL, att_new REAL)")
    for fam, batch, pos, ref_base in (("cue", cue_b, p_cue, base[keep]), ("value", val_b, p_new_k, base[keep])):
        cap = capture_pos(model, batch, pos)
        rows = []
        with torch.no_grad():
            for l in range(25):
                with patch_at(model, l, cap[l], pos):
                    oo = C.run(model, bo, output_attentions=True)
                m = bo.metric(oo.logits.float())
                at = oo.attentions[25][:, 5][torch.arange(bo.B), bo.last, p_new_k].mean()
                rows.append((fam, "cf_patch", l, float(m.mean()), float(at)))
                if l % 6 == 0:
                    C.log(f"[mp] {fam:6s} L{l:2d} metric {float(m.mean()):+.2f} att_new {float(at):.3f}")
            # identity control at L24
            with patch_at(model, 24, cap[24] * 0 + capture_self(model, bo, p_new_k)[24], pos) if False else _null():
                pass
        con.executemany("INSERT INTO patching_mp VALUES (?,?,?,?,?)", rows)
        con.commit()
        best = min(rows, key=lambda r: r[3])
        C.log(f"[mp] {fam:6s} largest drop at L{best[2]} ({best[3]:+.3f} vs base {float(ref_base.mean()):+.3f})")

    # identity control: patch the original's own hidden at the cue position
    bo2 = C.Batch([ov[i] for i in keep])
    capo = capture_pos(model, bo2, p_cue)
    with torch.no_grad():
        with patch_at(model, 12, capo[12], p_cue):
            m = C.metrics(model, bo2)
    C.log(f"[mp] identity control L12 {float(m.mean()):+.3f} vs base {float(base[keep].mean()):+.3f}")
    con.execute("INSERT INTO patching_mp VALUES ('cue','identity',12,?,?)", (float(m.mean()), float("nan")))
    con.commit()

    # per-head at the best cue layer
    best_l = con.execute("select layer from patching_mp where family='cue' and kind='cf_patch' order by metric asc limit 1").fetchone()[0]
    from cx_switch import capture_heads_pos
    hcap = capture_heads_pos(model, cue_b, p_cue)
    heads = []
    with torch.no_grad():
        for h in range(C.H):
            with patch_head_at(model, best_l, h, hcap[best_l][:, h, :], p_cue):
                m = C.metrics(model, bo2)
            heads.append((h, float(m.mean())))
    con.executemany("INSERT INTO patching_mp VALUES ('cue',?,?,?,?)",
                    [(f"head_H{h}", best_l, v, float("nan")) for h, v in heads])
    con.commit()
    top = sorted(heads, key=lambda kv: kv[1])[:5]
    C.log(f"[mp] L{best_l} cue-position head patches (base {float(base[keep].mean()):+.3f}): "
          + " ".join(f"H{h}:{v:+.2f}" for h, v in top))
    C.log("[mp] done")


def _null():
    from contextlib import nullcontext
    return nullcontext()


def capture_self(model, batch, pos):
    return capture_pos(model, batch, pos)


if __name__ == "__main__":
    main()
