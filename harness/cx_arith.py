"""Level 8d: a second circuit map -- single-digit arithmetic.

Minimal pairs: same prompt, one operand token changed ("3 + 4 =" vs "3 + 5 ="),
so the two prompts have equal length and differ at exactly one position.

  metric = logit(answer(P1)) - logit(answer(P2)) at the last position.
  Patch P2's hidden state at the operand position into P1, layer by layer: while
  the metric stays negative the operand is still live; when it returns to base the
  operand has been consumed.
  Patch at the answer position: where the answer becomes readable.
  Then per-head restore at the layer where the operand effect dies.

python harness/cx_arith.py
"""

from __future__ import annotations

import operator
import sqlite3

import torch

import cx_common as C
import cx_suite as S
from cx_switch import capture_pos, patch_at, patch_head_at


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    suite = S.build_big(tok, 50)
    ents = suite["arithmetic"]
    digits = {d: tok.encode(str(d), add_special_tokens=False) for d in range(10)}
    assert all(len(v) == 1 for v in digits.values()), {d: v for d, v in digits.items() if len(v) != 1}
    digit_ids = {v[0] for v in digits.values()}

    p1, p2, pos_b, ans1, ans2 = [], [], [], [], []
    for e in ents:
        a, op, b, _eq = e["prompt"].split()
        b2 = (int(b) % 8) + 1
        if b2 == int(b):
            b2 = (int(b) % 8) + 2
        fn = {"+": operator.add, "-": operator.sub, "*": operator.mul}[op]
        v1 = fn(int(a), int(b))
        v2 = fn(int(a), int(b2))
        if not (0 <= v1 <= 9 and 0 <= v2 <= 9) or v1 == v2:
            continue
        ids = list(e["ids"])
        idx = max(i for i, t in enumerate(ids) if t in digit_ids)  # second operand
        ids2 = list(ids)
        ids2[idx] = digits[v2][0]
        if sum(x != y for x, y in zip(ids, ids2)) != 1:
            continue
        p1.append(ids)
        p2.append(ids2)
        pos_b.append(idx)
        ans1.append(digits[v1][0])
        ans2.append(digits[v2][0])
    C.log(f"[ar] {len(p1)} minimal pairs (one differing token), mean length {sum(len(x) for x in p1)/len(p1):.1f}")
    b1 = C.Batch([dict(task="arith", ids=x, target=t, foil=f, prompt="") for x, t, f in zip(p1, ans1, ans2)])
    b2 = C.Batch([dict(task="arith", ids=x, target=t, foil=f, prompt="") for x, t, f in zip(p2, ans1, ans2)])
    pos_b = torch.tensor(pos_b)
    base = C.metrics(model, b1)
    swapped = C.metrics(model, b2)
    C.log(f"[ar] metric P1 {float(base.mean()):+.3f} (frac>0 {float((base>0).float().mean()):.2f}), "
          f"P2 {float(swapped.mean()):+.3f} (frac>0 {float((swapped>0).float().mean()):.2f})")

    cap_b = capture_pos(model, b2, pos_b)
    cap_a = capture_pos(model, b2, b2.last)
    con.execute("DROP TABLE IF EXISTS arith_trace")
    con.execute("CREATE TABLE arith_trace (kind TEXT, layer INT, head INT, metric REAL)")
    op_curve, ans_curve = [], []
    with torch.no_grad():
        for l in range(C.L):
            with patch_at(model, l, cap_b[l], pos_b):
                op_curve.append(float(C.metrics(model, b1).mean()))
            with patch_at(model, l, cap_a[l], b1.last):
                ans_curve.append(float(C.metrics(model, b1).mean()))
            if l % 7 == 0:
                C.log(f"[ar] L{l:2d} operand patch {op_curve[-1]:+.2f} | answer patch {ans_curve[-1]:+.2f}")
    con.executemany("INSERT INTO arith_trace VALUES ('operand', ?, -1, ?)", [(l, op_curve[l]) for l in range(C.L)])
    con.executemany("INSERT INTO arith_trace VALUES ('answer', ?, -1, ?)", [(l, ans_curve[l]) for l in range(C.L)])
    con.commit()

    # where does the operand stop being live?
    l_dead = next((l for l in range(C.L) if op_curve[l] > 0.5 * float(base.mean())), C.L - 1)
    C.log(f"[ar] operand effect dies at L{l_dead} ({op_curve[l_dead]:+.2f} vs base {float(base.mean()):+.2f}); "
          f"answer-position patch at L27 {ans_curve[-1]:+.2f}")

    ar = torch.arange(b1.B)
    hcap = {}
    handles = [layer.self_attn.o_proj.register_forward_pre_hook(
        lambda m, i, l=l: hcap.__setitem__(l, i[0].detach()[ar, pos_b].view(b1.B, C.H, C.DH)))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, b2)
    for h in handles:
        h.remove()
    # patch heads where the operand is still live, not where it has already died
    for lay in sorted({max(0, l_dead - 6), max(0, l_dead - 1)}):
        heads = []
        with torch.no_grad():
            for h in range(C.H):
                with patch_head_at(model, lay, h, hcap[lay][:, h, :], pos_b):
                    heads.append((h, float(C.metrics(model, b1).mean())))
        con.executemany("INSERT INTO arith_trace VALUES ('operand_head', ?, ?, ?)",
                        [(lay, h, v) for h, v in heads])
        con.commit()
        C.log(f"[ar] L{lay} operand-position head patches (base {float(base.mean()):+.2f}, all-head {op_curve[lay]:+.2f}): "
              + " ".join(f"H{h}:{v:+.2f}" for h, v in sorted(heads, key=lambda kv: kv[1])[:5]))

    # neuron labels for this task from the atlas
    rows = con.execute(
        """select nt.rank, nt.layer, nt.neuron, round(nt.attr,2), round(nt.delta,2), n.promote
           from neuron_task nt join neurons n on n.layer=nt.layer and n.neuron=nt.neuron
           where nt.task='arithmetic' order by nt.rank limit 3""").fetchall()
    import json
    for r in rows:
        C.log(f"[ar] neuron r{r[0]} L{r[1]}N{r[2]} attr {r[3]} clamp {r[4]} promotes "
              + str([x[1] for x in json.loads(r[5])]))
    C.log("[ar] done")


if __name__ == "__main__":
    main()
