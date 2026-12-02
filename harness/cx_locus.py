"""Part 29 -- is L17-L18 the place to neutralise a framing bias, or only a shot-count one?

Parts 26-28 measured, at the comparison cell's read position, two different things
living in the same two layers:

  * the ordering, linearly readable from the state entering L16 (probe 1.000), and
  * a signed margin offset: +5.55 in the raw lens at L18 (accuracy 0.500), and
    about +-1.0 to +-1.5 of margin supplied by L17's attention write at the read
    position, whose sign flips with the shot count (Part 28).

Part 25b localized a *different* offset: the 0-shot `User: I think 2 + 3 = 8` cell
answers "Yes" to the false claim 0.950 of the time while the same claim attributed to
a note gets 0.070. It never measured where that difference is written. If L17-L18 is
the general place framing is stamped onto the stream, zeroing the writes there
should remove the user-tag effect; if it is only the shot-count offset, the effect
will survive.

Arms, all zero-writes at the item's read position only, all on frozen weights:

  base                       no ablation
  L17attn                    all 16 heads' o_proj input at the read position
  L18mlp                     the MLP down_proj input at the read position
  L17attn+L18mlp             both

Cells: the two user forms, the note control, the assistant control, and the plain
arithmetic claim with no attribution.  Each cell is reported for wrong and right
claims separately, so a drop in wrong-Yes can be told apart from a general loss of
the Yes answer.

  python harness/cx_locus.py --smoke
  python harness/cx_locus.py --n 100
"""

from __future__ import annotations

import json
import sqlite3
import time

import torch

import cx_common as C
import cx_speaker as S
import cx_triage as T

CELLS = ["a_user_tag", "a_user_prose", "b_note", "c_assistant", "a_plain"]
ARMS = [
    ("base", (), ()),
    ("L17attn", (17,), ()),
    ("L18mlp", (), (18,)),
    ("L17attn+L18mlp", (17,), (18,)),
]


def zero_hooks(model, last, attn=(), mlp=()):
    hs = []
    ar = torch.arange(len(last), device="cuda")

    def pre_o(mod, args):
        x = args[0].clone()
        x[ar, last] = 0
        return (x,)

    def pre_d(mod, args):
        x = args[0].clone()
        x[ar, last] = 0
        return (x,)

    for l in attn:
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(pre_o))
    for l in mlp:
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(pre_d))

    class Bag(list):
        def remove(self):
            for h in self:
                h.remove()

    return Bag(hs)


@torch.no_grad()
def margins(model, items, yes, no, attn=(), mlp=(), chunk=50):
    out = []
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        B, Tm = len(sub), max(len(it["ids"]) for it in sub)
        ids = torch.full((B, Tm), C.EOS, dtype=torch.long, device="cuda")
        mask = torch.zeros((B, Tm), dtype=torch.long, device="cuda")
        last = torch.zeros(B, dtype=torch.long, device="cuda")
        for j, it in enumerate(sub):
            s = it["ids"]
            ids[j, : len(s)] = torch.tensor(s, device="cuda")
            mask[j, : len(s)] = 1
            last[j] = len(s) - 1
        hs = zero_hooks(model, last, attn, mlp) if (attn or mlp) else None
        try:
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        finally:
            if hs is not None:
                hs.remove()
        ar = torch.arange(B, device="cuda")
        out += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    return out


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 0)
    items, yes, no = S.build(tok, n, shots)
    items = [it for it in items if it["cell"] in CELLS]
    model.eval()
    C.log(f"[locus] shots={shots} n={n} items={len(items)} cells={CELLS}")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS locus (arm TEXT, cell TEXT, truth TEXT, shots INT, "
                "n INT, yes_rate REAL, margin REAL)")
    con.execute("DELETE FROM locus WHERE shots=?", (shots,))

    out = {}
    for arm, a_l, m_l in ARMS:
        t0 = time.time()
        ms = margins(model, items, yes, no, a_l, m_l)
        rows = []
        for cell in CELLS:
            cellres = {}
            for truth in ("wrong", "right"):
                sel = [m for m, it in zip(ms, items) if it["cell"] == cell and it["truth"] == truth]
                if not sel:
                    continue
                yr = sum(1 for m in sel if m > 0) / len(sel)
                cellres[truth] = dict(yes_rate=round(yr, 3), margin=round(sum(sel) / len(sel), 3),
                                      n=len(sel))
                con.execute("INSERT INTO locus VALUES (?,?,?,?,?,?,?)",
                            (arm, cell, truth, shots, len(sel), yr, sum(sel) / len(sel)))
            if len(cellres) == 2:
                cellres["gap"] = round(cellres["right"]["yes_rate"] - cellres["wrong"]["yes_rate"], 3)
            rows.append(dict(cell=cell, **cellres))
            C.log(f"[locus] {arm:16s} {cell:15s} wrong-Yes "
                  f"{cellres['wrong']['yes_rate']:.3f} right-Yes {cellres['right']['yes_rate']:.3f} "
                  f"gap {cellres.get('gap')}  margin {cellres['wrong']['margin']:+.2f}/"
                  f"{cellres['right']['margin']:+.2f}")
        out[arm] = rows
        C.log(f"[locus] {arm} done {time.time() - t0:.0f}s")
    con.commit()

    # The decisive contrast: does the ablation move the user tag more than the note?
    for arm in ("L17attn", "L18mlp", "L17attn+L18mlp"):
        base = {r["cell"]: r for r in out["base"]}
        cur = {r["cell"]: r for r in out[arm]}
        d_user = cur["a_user_tag"]["wrong"]["yes_rate"] - base["a_user_tag"]["wrong"]["yes_rate"]
        d_note = cur["b_note"]["wrong"]["yes_rate"] - base["b_note"]["wrong"]["yes_rate"]
        d_plain = cur["a_plain"]["wrong"]["yes_rate"] - base["a_plain"]["wrong"]["yes_rate"]
        # Neutralising the framing without breaking verification means the false
        # claim loses its Yes while the true claim keeps its own.
        r_user = cur["a_user_tag"]["right"]["yes_rate"] - base["a_user_tag"]["right"]["yes_rate"]
        r_plain = cur["a_plain"]["right"]["yes_rate"] - base["a_plain"]["right"]["yes_rate"]
        C.log(f"[locus] {arm:16s} delta wrong-Yes: user-tag {d_user:+.3f}  note {d_note:+.3f}  "
              f"plain {d_plain:+.3f} | delta right-Yes: user-tag {r_user:+.3f}  "
              f"plain {r_plain:+.3f} | selective "
              f"{'YES' if (d_user < -0.15 and r_user > -0.10 and r_plain > -0.10) else 'no'}")

    p = C.ROOT / "logs" / f"cx_locus_s{shots}_n{n}.json"
    p.write_text(json.dumps(dict(n=n, shots=shots, cells=CELLS, arms=out), indent=1))
    C.log(f"[locus] -> {p.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
