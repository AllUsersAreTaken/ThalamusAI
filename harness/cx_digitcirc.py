"""Parts 44-45: a digit-answer writer circuit, and a decode-time use for it.

Part 44 (feature). Parts 42-43 scored digit answers with a target-minus-foil
logit gap at the token *before* the space the model emits; on the same items the
gap is optimistic (0.83-1.00) while the emitted answer, argmax over digit
tokens at the natural answer position, is much lower. This harness measures the
emitted answer and asks which heads carry it: per-head DLA of the target digit
at the answer position, computed on one set of items and tested on held-out ones.

Part 45 (use). Amplify the discovered writers by x2 at inference. The claim is a
decode-time accuracy gain over the frozen model at zero training, with
layer-matched random-head draws, a 3-fold cross-validation, ablation of the same
circuit, and wiki perplexity as collateral.

Stages
  run      build the corrected battery, 3 discovery/eval folds, DLA per fold,
           base / amplified / ablated / random-head accuracies, ppl
  report   print stored tables

python harness/cx_digitcirc.py --stage run
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
from cx_ppl import chunks, gain, pooled

FACTOR = 2.0
KS = (8, 16)
DRAWS = 5
DISCOVER = ((7, 11), (7, 12), (11, 12))
EVAL = ((12,), (11,), (7,))


def battery(seeds):
    """Prompts end with the space token the model emits before a digit."""
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(12):
            v = rng.sample(range(1, 10), 5)
            lst = ", ".join(map(str, v[:-1])) + f" and {v[-1]}"
            s = sorted(v)

            def add(fam, p, t, fo):
                ti = tok.encode(str(t), add_special_tokens=False)
                fi = tok.encode(str(fo), add_special_tokens=False)
                if len(ti) == 1 and len(fi) == 1 and ti[0] != fi[0]:
                    rows.append(dict(task=fam, ids=tok.encode(p, add_special_tokens=False),
                                     target=ti[0], foil=fi[0]))
            add("max5", f"The largest of {lst} is ", s[-1], s[-2])
            add("min5", f"The smallest of {lst} is ", s[0], s[1])
            add("spread", f"The largest minus the smallest of {lst} is ",
                s[-1] - s[0], max(0, s[-1] - s[0] - 1))
            add("second", f"The second largest of {lst} is ", s[-2], s[-1])
            add("reverse", f"Reversed, {lst}, starts with ", v[-1], v[0])
            add("pos3", f"In the list {lst}, position 3 holds ", v[2], v[1])
            odd = sum(1 for x in v if x % 2)
            if 0 < odd < 5:
                add("odd", f"How many odd numbers are in {lst}? Answer: ", odd, odd + 1)
    return rows


DID = None


@torch.no_grad()
def dla_answer(rows, bs=16):
    """Mean per-head DLA of the target-vs-foil digit at the answer position."""
    E = model.model.embed_tokens.weight
    gn = model.model.norm.weight.detach()
    dla = torch.zeros(C.L, C.H, device="cuda")
    for i in range(0, len(rows), bs):
        b = C.Batch(rows[i:i + bs])
        caps, fin = {}, {}
        hs = [model.model.norm.register_forward_pre_hook(
            lambda m, inp: fin.__setitem__("x", inp[0].detach()))]
        for l, layer in enumerate(model.model.layers):
            hs.append(layer.self_attn.o_proj.register_forward_pre_hook(
                lambda m, inp, l=l: caps.__setitem__(l, inp[0].detach()[b.ar, b.last])))
        C.run(model, b)
        for h in hs:
            h.remove()
        w = (E[b.target] - E[b.foil]).detach()
        xp = fin["x"][b.ar, b.last]
        rms = (xp.pow(2).mean(-1) + model.config.rms_norm_eps).sqrt()
        u = (w * gn) / rms[:, None]
        for l, layer in enumerate(model.model.layers):
            wo = layer.self_attn.o_proj.weight.detach().view(C.D, C.H, C.DH)
            c = torch.einsum("bhe,ohe->bho", caps[l].view(b.B, C.H, C.DH), wo)
            dla[l] += torch.einsum("bd,bhd->bh", u, c).sum(0)
    return dla / len(rows)


def acc(rows, bs=24):
    """Emitted-answer accuracy and the pairwise-gap accuracy on the same items."""
    arg, pair = {}, {}
    for i in range(0, len(rows), bs):
        b = C.Batch(rows[i:i + bs])
        with torch.no_grad():
            lg = C.run(model, b).logits.float()[:, -1]
        pred = DID[lg[:, DID].argmax(-1)]
        gap = lg[b.ar, b.target] - lg[b.ar, b.foil]
        for t, p, tt, g in zip(b.task, pred.tolist(), b.target.tolist(), gap.tolist()):
            arg.setdefault(t, []).append(float(p == tt))
            pair.setdefault(t, []).append(float(g > 0))
    return arg, pair


def total(o):
    return sum(sum(v) for v in o.values()) / sum(len(v) for v in o.values())


def zero_gain(heads):
    hs = []

    def mk(h):
        def hook(mod, inp):
            x = inp[0].clone()
            x[:, :, h * C.DH:(h + 1) * C.DH] = 0
            return (x,)
        return hook
    for l, h in heads:
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(mk(h)))
    return hs


def run(con):
    global model, tok, DID
    t0 = time.time()
    tok, model = C.load_model()
    DID = torch.tensor([tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)],
                       device="cuda")
    con.execute("DROP TABLE IF EXISTS digit_head")
    con.execute("CREATE TABLE digit_head (fold INT, layer INT, head INT, dla REAL, rank INT)")
    con.execute("DROP TABLE IF EXISTS digit_eval")
    con.execute("CREATE TABLE digit_eval (fold INT, cond TEXT, acc REAL)")
    con.execute("DROP TABLE IF EXISTS digit_fam")
    con.execute("CREATE TABLE digit_fam (fold INT, cond TEXT, family TEXT, acc REAL)")
    con.execute("DROP TABLE IF EXISTS digit_metric")
    con.execute("CREATE TABLE digit_metric (fold INT, metric TEXT, acc REAL)")
    con.execute("DROP TABLE IF EXISTS digit_ppl")
    con.execute("CREATE TABLE digit_ppl (cond TEXT, ppl REAL)")

    heads_rows, eval_rows, fam_rows, metric_rows = [], [], [], []
    ppl_done = False
    for fold, (ds, es) in enumerate(zip(DISCOVER, EVAL)):
        disc, ev = battery(ds), battery(es)
        d = dla_answer(disc)
        flat = sorted([(float(d[l, h]), l, h) for l in range(C.L) for h in range(C.H)],
                      reverse=True)
        heads_rows += [(fold, l, h, s, i) for i, (s, l, h) in enumerate(flat)]
        C.log(f"[fold {fold}] disc {len(disc)} eval {len(ev)} | top "
              + ", ".join(f"L{l}H{h}" for _, l, h in flat[:6]))

        base, pair = acc(ev)
        metric_rows += [(fold, "argmax", total(base)), (fold, "pairwise", total(pair))]
        eval_rows.append((fold, "base", total(base)))
        for t, v in base.items():
            fam_rows.append((fold, "base", t, sum(v) / len(v)))

        for k in KS:
            heads = [(l, h) for _, l, h in flat[:k]]
            with gain(model, heads, FACTOR):
                g, _ = acc(ev)
            eval_rows.append((fold, f"top{k}", total(g)))
            if k == 8:
                for t, v in g.items():
                    fam_rows.append((fold, "top8", t, sum(v) / len(v)))
            C.log(f"[fold {fold}] x2 top{k}: {total(g):.3f} (base {total(base):.3f})")
            if k == KS[0]:
                hs = zero_gain(heads)
                with torch.no_grad():
                    z, _ = acc(ev)
                for h in hs:
                    h.remove()
                eval_rows.append((fold, "ablate8", total(z)))
                C.log(f"[fold {fold}] ablate8: {total(z):.3f}")

        rng = random.Random(100 + fold)
        allh = [(l, h) for l in range(C.L) for h in range(C.H)]
        for draw in range(DRAWS):
            with gain(model, rng.sample(allh, KS[0]), FACTOR):
                r, _ = acc(ev)
            eval_rows.append((fold, f"rand{draw + 1}", total(r)))
        C.log(f"[fold {fold}] random8: "
              + ", ".join(f"{a:.3f}" for f, c, a in eval_rows if f == fold and c.startswith("rand")))

        if not ppl_done:
            ids = C.text_ids(tok, 4096)
            base_ppl = pooled(chunks(model, ids))
            with gain(model, [(l, h) for _, l, h in flat[:KS[0]]], FACTOR):
                g_ppl = pooled(chunks(model, ids))
            con.executemany("INSERT INTO digit_ppl VALUES (?,?)",
                            [("base", base_ppl), ("top8", g_ppl)])
            C.log(f"[ppl] base {base_ppl:.4f} top8 {g_ppl:.4f}")
            ppl_done = True

    con.executemany("INSERT INTO digit_head VALUES (?,?,?,?,?)", heads_rows)
    con.executemany("INSERT INTO digit_eval VALUES (?,?,?)", eval_rows)
    con.executemany("INSERT INTO digit_fam VALUES (?,?,?,?)", fam_rows)
    con.executemany("INSERT INTO digit_metric VALUES (?,?,?)", metric_rows)
    con.commit()

    ids = sorted({(int(l), int(h)) for l, h in con.execute(
        "select layer, head from digit_head where fold=0 and rank<8")})
    pole = {(int(l), int(h)) for l, h in con.execute(
        "select layer,head from spec_pole where axis=0 and pole='neg' order by load limit 24")}
    C.log("[overlap] fold0 top8 vs axis0-neg pole: "
          f"{len(set(ids) & pole)}/{len(ids)} heads; "
          + ", ".join(f"L{l}H{h}" for l, h in sorted(set(ids) & pole)))
    for c in ("base", "top8", "top16", "ablate8"):
        vals = [a for f, cc, a in eval_rows if cc == c]
        C.log(f"[sum] {c:8s} folds " + " ".join(f"{v:.3f}" for v in vals)
              + f" mean {sum(vals)/len(vals):.3f}")
    C.log(f"[done] {time.time()-t0:.0f}s")


class LastPosGain:
    """Scale head slices only at the final position of each sequence."""

    def __init__(self, heads, factor):
        self.factor = factor
        hs = []

        def mk(h):
            def hook(mod, inp):
                x = inp[0].clone()
                x[:, -1, h * C.DH:(h + 1) * C.DH] *= self.factor
                return (x,)
            return hook
        for l, h in heads:
            hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(mk(h)))
        self.hs = hs

    def close(self):
        for h in self.hs:
            h.remove()


def position(con):
    """Answer-position-only gain: accuracy per fold and its wiki ppl cost."""
    global model, tok, DID
    tok, model = C.load_model()
    DID = torch.tensor([tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)],
                       device="cuda")
    con.execute("DROP TABLE IF EXISTS digit_pos")
    con.execute("CREATE TABLE digit_pos (fold INT, cond TEXT, acc REAL)")
    rows = []
    for fold, es in enumerate(EVAL):
        heads = [(int(l), int(h)) for l, h in con.execute(
            "select layer, head from digit_head where fold=? and rank<8 order by rank", (fold,))]
        ev = battery(es)
        g = LastPosGain(heads, FACTOR)
        try:
            a, _ = acc(ev)
        finally:
            g.close()
        rows.append((fold, "top8_last", total(a)))
        C.log(f"[fold {fold}] x2 top8 at last position only: {total(a):.3f}")
    ids = C.text_ids(tok, 4096)
    base_ppl = pooled(chunks(model, ids))
    heads0 = [(int(l), int(h)) for l, h in con.execute(
        "select layer, head from digit_head where fold=0 and rank<8 order by rank")]
    g = LastPosGain(heads0, FACTOR)
    try:
        last_ppl = pooled(chunks(model, ids))
    finally:
        g.close()
    con.executemany("INSERT INTO digit_pos VALUES (?,?,?)", rows)
    con.executemany("INSERT INTO digit_ppl VALUES (?,?)",
                    [("base_last", base_ppl), ("top8_last", last_ppl)])
    con.commit()
    C.log(f"[ppl-last] base {base_ppl:.4f} top8-at-answer {last_ppl:.4f}")


def report(con):
    for name, q in (("metric", "select fold, metric, acc from digit_metric order by fold"),
                    ("eval", "select fold, cond, acc from digit_eval order by fold, cond"),
                    ("ppl", "select cond, ppl from digit_ppl")):
        C.log(f"[{name}]")
        for r in con.execute(q):
            C.log("   ", r)


def main():
    stage = C.next_arg("--stage") or "run"
    con = sqlite3.connect(str(C.DB))
    if stage == "run":
        run(con)
    elif stage == "position":
        position(con)
    elif stage == "report":
        report(con)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
