"""Part 27 -- what L17 reads, and why removing its heads leaves 0.620, not 0.500.

Part 26 localized the numerical-comparison verdict to the attention write at the
read position: zeroing all 16 heads of L17 costs 0.375 accuracy (0.995 -> 0.620),
while L18's is complete (mirror patch 0.990) and no single head matters.  Two
things were left open:

  * does L17's attention *read* the two operands, or does it only commit a
    verdict computed earlier?
  * why does the whole-layer ablation stop at 0.620 for a balanced 200-item pool?
    0.500 is chance, so something still computes the answer after L17's write at
    the read position is gone.

Both are measured here, in one script.

A. Operand attention.  For every layer and head, the attention mass from the read
   position to the token spans of the two numbers ("83", "47"), against the mass
   chance would give (operand tokens / attended tokens).  A reading head should sit
   far above chance at L17 and be flat at L18+ if L18 commits rather than reads.
   Then the order statistic: delta = mass(first) - mass(second) predicts the gold
   answer (first number larger <=> "Yes") at a balanced 0.500 baseline.

B. The residual path.  L17's attention write is at the read position only, so
   later layers can still attend to the operand token states and recompute.  If
   that is what the 0.620 means, then ablating L17 attention *and* L18 attention
   should approach chance, and L18's operand mass should rise when L17's is
   removed.  Both predictions are tested, with MLP ablation at L17/L18 as the
   other candidate route (the connectome's MLP half was never measured).

  python harness/cx_operand.py --stage attn
  python harness/cx_operand.py --stage cut
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from math import comb

import torch

import cx_common as C
import cx_cmp as K
import cx_triage as T

YE, NO = " Yes", " No"
YS = [15, 16, 17, 18, 19]          # layers whose operand attention is reported
PAT = re.compile(r"Is (\d+) larger than (\d+)\?")


def span(tok, enc, text, sub, after=0):
    """Token indices of the digits in the first occurrence of `sub` after `after`.

    Whitespace tokens overlap both operand spans, so only tokens whose own text
    carries a digit count as part of an operand.
    """
    start = text.index(sub, after)
    end = start + len(sub)
    out = []
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if e > start and s < end and any(ch.isdigit() for ch in tok.decode([enc["input_ids"][i]])):
            out.append(i)
    return out


def operands(tok, items, shots):
    """Per item, the read-position token indices of the two operands and chance mass.

    The item's ids are the demonstration prefix followed by the prompt text, so the
    within-text token indices are shifted by the prefix length.  Both facts are
    asserted rather than assumed.
    """
    pre = tok.encode("\n\n".join(T.SHOTS["cmp"][:shots]) + "\n\n" if shots else "",
                     add_special_tokens=False)
    out = []
    for it in items:
        enc = tok(it["text"], add_special_tokens=False, return_offsets_mapping=True)
        if pre + enc["input_ids"] != it["ids"]:
            raise SystemExit("prefix + text tokenization disagrees with the item ids")
        m = PAT.search(it["text"])
        a, b = int(m.group(1)), int(m.group(2))
        n = len(it["ids"])
        q = it["text"].rindex("Question:")
        p1 = [len(pre) + i for i in span(tok, enc, it["text"], f"Is {a} ", q)]
        p2 = [len(pre) + i for i in span(tok, enc, it["text"], f"larger than {b}", q)]
        if not p1 or not p2 or max(p1) >= n or max(p2) >= n:
            raise SystemExit(f"bad operand span: {a} {p1} {b} {p2} n={n}")
        out.append(dict(p1=p1, p2=p2, n=n,
                        chance=(len(p1) + len(p2)) / n if n else 0.0))
    return out


def binom_p(k, n):
    if n == 0:
        return 1.0
    pmf = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    obs = pmf[k] * (1 + 1e-9)
    return min(1.0, sum(x for x in pmf if x <= obs))


@torch.no_grad()
def mass(model, items, ops, yes, layers, chunk=16):
    """Per layer/head mean mass on each operand span, and the sign accuracy of the difference."""
    per = {(l, h): [] for l in layers for h in range(C.H)}
    ch = []
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, last = K.batched(sub)
        att = model(input_ids=ids, attention_mask=mask, use_cache=False,
                    output_attentions=True).attentions
        for j, it in enumerate(sub):
            ch.append(ops[i + j]["chance"])
        for l in layers:
            al = att[l].float()
            for j in range(len(sub)):
                o = ops[i + j]
                li = int(last[j])
                for h in range(C.H):
                    r = al[j, h, li]                 # (T,): the read row
                    per[(l, h)].append((float(r[o["p1"]].sum()),
                                         float(r[o["p2"]].sum()), sub[j]["gold"]))

    res = {}
    for l in layers:
        res[l] = {}
        for h in range(C.H):
            v = per[(l, h)]
            a1 = sum(x for x, _, _ in v) / len(v)
            a2 = sum(y for _, y, _ in v) / len(v)
            k = sum(1 for x, y, g in v if (x > y) == (g == yes))
            res[l][h] = dict(m1=a1, m2=a2, both=a1 + a2,
                             sign_acc=k / len(v), sign_p=binom_p(k, len(v)))
    return res, sum(ch) / len(ch)


# ---------------------------------------------------------------- ablation


def make_hooks(model, attn_layers, mlp_layers, last):
    hs = []

    def pre_o(mod, args, l):
        x = args[0].clone()
        x[torch.arange(x.shape[0], device=x.device), last] = 0
        return (x,)

    def pre_d(mod, args, l):
        x = args[0].clone()
        x[torch.arange(x.shape[0], device=x.device), last] = 0
        return (x,)

    for l in attn_layers:
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda mod, args, l=l: pre_o(mod, args, l)))
    for l in mlp_layers:
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
            lambda mod, args, l=l: pre_d(mod, args, l)))

    class Bag(list):
        def remove(self):
            for h in self:
                h.remove()

    return Bag(hs)


@torch.no_grad()
def run(model, items, yes, no, attn=(), mlp=(), chunk=50):
    out = []
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, last = K.batched(sub)
        hs = make_hooks(model, attn, mlp, last) if (attn or mlp) else None
        try:
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        finally:
            if hs is not None:
                hs.remove()
        ar = torch.arange(len(sub), device="cuda")
        out += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    return out


def truth_drop(ms, base, items, yes):
    return sum((1.0 if it["gold"] == yes else -1.0) * (m - b)
               for m, b, it in zip(ms, base, items)) / len(items)


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 4)
    stage = C.next_arg("--stage") or "attn"
    items, yes, no = K.pool(tok, n, shots)
    model.eval()
    C.log(f"[operand] stage={stage} shots={shots} n={len(items)} yes={yes} no={no}")

    if stage == "attn":
        t0 = time.time()
        ops = operands(tok, items, shots)
        res, chance = mass(model, items, ops, yes, YS)
        C.log(f"[operand] chance mass per head {chance:.3f}; captured "
              f"{len(items)} items x {len(YS)} layers in {time.time() - t0:.0f}s")
        for l in YS:
            for h in range(C.H):
                v = res[l][h]
                C.log(f"[operand] L{l:02d}.{h:02d} mass first {v['m1']:.3f} second "
                      f"{v['m2']:.3f} both {v['both']:.3f} "
                      f"enrich {v['both'] / max(chance, 1e-9):.1f}x "
                      f"sign-acc {v['sign_acc']:.3f} p {v['sign_p']:.2g}")
        con = sqlite3.connect(str(C.DB))
        con.execute("CREATE TABLE IF NOT EXISTS cmp_operand (layer INT, head INT, shots INT, n INT, "
                    "mass_first REAL, mass_second REAL, mass_both REAL, chance REAL, "
                    "enrich REAL, sign_acc REAL, sign_p REAL)")
        con.execute("DELETE FROM cmp_operand WHERE shots=? AND layer BETWEEN ? AND ?",
                    (shots, min(YS), max(YS)))
        for l in YS:
            for h in range(C.H):
                v = res[l][h]
                con.execute("INSERT INTO cmp_operand VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (l, h, shots, len(items), v["m1"], v["m2"], v["both"], chance,
                             v["both"] / max(chance, 1e-9), v["sign_acc"], v["sign_p"]))
        con.commit()
        p = C.ROOT / "logs" / f"cx_operand_attn_s{shots}_n{len(items)}.json"
        p.write_text(json.dumps(dict(n=len(items), shots=shots, chance=chance,
                                     heads={f"{l}.{h}": res[l][h] for l in YS for h in range(C.H)}),
                               indent=1))
        C.log(f"[operand] -> {p.relative_to(C.ROOT)}")
        return

    if stage == "cut":
        base = run(model, items, yes, no)
        bacc = sum(1 for m, it in zip(base, items) if (m > 0) == (it["gold"] == yes)) / len(items)
        C.log(f"[operand] baseline acc {bacc:.3f} mean margin {sum(base) / len(base):+.3f}")
        arms = [
            ("L17attn", (17,), ()),
            ("L17mlp", (), (17,)),
            ("L18mlp", (), (18,)),
            ("L17attn+L17mlp", (17,), (17,)),
            ("L17attn+L18mlp", (17,), (18,)),
            ("L17attn+L18attn", (17, 18), ()),
            ("L17attn+L18attn+L18mlp", (17, 18), (18,)),
            ("L17attn+17mlp+18attn+18mlp", (17, 18), (17, 18)),
            ("L18attn", (18,), ()),
            ("L16attn/L19attn", (16, 19), ()),
            # Where the 0.620 floor comes from.  The whole early stack, not the
            # late one, is what carries the operands into the read position.
            ("L00-16attn", tuple(range(0, 17)), ()),
            ("L00-16attn+L17attn", tuple(range(0, 18)), ()),
            ("L18-27attn", tuple(range(18, 28)), ()),
            ("L17attn+L18-27attn", tuple(range(17, 28)), ()),
        ]
        con = sqlite3.connect(str(C.DB))
        con.execute("CREATE TABLE IF NOT EXISTS cmp_cut (arm TEXT, shots INT, n INT, acc REAL, "
                    "margin REAL, dacc REAL, truth_drop REAL)")
        con.execute("DELETE FROM cmp_cut WHERE shots=?", (shots,))
        rows = []
        for arm, a_l, m_l in arms:
            ms = run(model, items, yes, no, attn=a_l, mlp=m_l)
            acc = sum(1 for m, it in zip(ms, items) if (m > 0) == (it["gold"] == yes)) / len(items)
            mu = sum(ms) / len(ms)
            td = truth_drop(ms, base, items, yes)
            rows.append((arm, acc, mu, acc - bacc, td))
            con.execute("INSERT INTO cmp_cut VALUES (?,?,?,?,?,?,?)",
                        (arm, shots, len(items), acc, mu, acc - bacc, td))
            C.log(f"[operand] {arm:32s} acc {acc:.3f} ({acc - bacc:+.3f}) "
                  f"margin {mu:+.3f} truth-drop {td:+.3f}")
        con.commit()
        p = C.ROOT / "logs" / f"cx_operand_cut_s{shots}_n{len(items)}.json"
        p.write_text(json.dumps(dict(n=len(items), shots=shots, base=bacc,
                                     rows=[dict(arm=a, acc=b, margin=c, dacc=d, truth_drop=e)
                                           for a, b, c, d, e in rows]), indent=1))
        C.log(f"[operand] -> {p.relative_to(C.ROOT)}")
        return

    raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
