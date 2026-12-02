"""Part 37: does steering a pole stay in-distribution on natural text?

Part 36 showed mean-ablation and amplification are the mirror operations of one
object, and that the axis-0 series pole's x2 gain is behaviourally selective in
both directions. Selective in behaviour says nothing about the language model:
an intervention can dissociate the probe battery and still wreck next-token
prediction on text that was never in any probe.

So measure the thing that was not measured before: perplexity on held-out
natural text (data/_corpus_wiki_eval.txt) under x2 gain on

  * axis 0's negative pole  (series continuation, the Part 36 selective pole)
  * axis 2's negative pole  (irregular lexical retrieval, the adaptive
    dominant pin, the cleanest lesion margin in Part 35)

with controls: a pure f=1.0 hook (must reproduce base exactly, otherwise the
hook path is wrong), and three random 24-head x2 sets, the same size as the
poles, to say whether a pole's damage is specific or just generic gain damage.

Perplexity is a pooled NLL / token count; per-chunk NLLs are stored so the doc
can quote a spread instead of pretending a single number has no error bar.

Part 38 extends the pole list to axis 1's negative pole and axis 2's positive
pole, so "cheap to amplify" can be attributed to irregular retrieval rather than
to axis 2 as a whole. Each pole gets its own f = 1.0 gate so the hook path is
checked per pole and not assumed from another pole's run.

python harness/cx_ppl.py --stage run|report
"""

from __future__ import annotations

import math
import random
import sqlite3
import time
from contextlib import contextmanager, nullcontext

import torch

import cx_common as C

NTOK = 4096        # two windows of ~4 chunks each
SEQ = 512
FACTOR = 2.0
DRAWS = 3
POLES = ((0, "neg"), (1, "neg"), (2, "neg"), (2, "pos"))


def pole_name(axis, pole, factor):
    return f"axis{axis}_{pole}_f{int(round(factor))}"


@contextmanager
def gain(model, heads, factor):
    """Multiply the o_proj input slice of each listed head by `factor`."""
    byl = {}
    for l, h in heads:
        byl.setdefault(l, []).append(h)
    hs = []
    for l, hh in byl.items():
        def patch(mod, inp, l=l, hh=tuple(hh), f=factor):
            x = inp[0].clone()
            for h in hh:
                x[:, :, h * C.DH:(h + 1) * C.DH] *= f
            return (x,)
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(patch))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def chunks(model, ids, seq=SEQ):
    """NLL (natural log) of each non-overlapping chunk, and its token count."""
    out = []
    for s in range(0, len(ids) - seq, seq):
        x = torch.tensor([ids[s:s + seq]], device="cuda")
        logits = model(input_ids=x, use_cache=False).logits.float()
        lp = logits[0, :-1]
        tgt = x[0, 1:]
        nll = -torch.log_softmax(lp, dim=-1)[torch.arange(len(tgt)), tgt].sum()
        out.append((float(nll), len(tgt)))
    return out


def pooled(rows):
    return math.exp(sum(n for n, _ in rows) / sum(t for _, t in rows))


def pole_heads(con, axis, pole):
    return con.execute("select layer,head from spec_pole where axis=? and pole=? "
                       "order by load limit 24", (axis, pole)).fetchall()


def stage_run(con):
    t0 = time.time()
    tok, model = C.load_model()
    ids = C.text_ids(tok, NTOK)
    C.log(f"[ppl] {len(ids)} tokens, {len(list(range(0, len(ids)-SEQ, SEQ)))} chunks")
    allh = [(l, h) for l in range(C.L) for h in range(C.H)]
    rng = random.Random(31)
    conds = [("base", "base", 1.0, -1, "")]
    conds += [(pole_name(a, p, 1.0), "pole", 1.0, a, p) for a, p in POLES]
    conds += [(pole_name(a, p, FACTOR), "pole", FACTOR, a, p) for a, p in POLES]
    conds += [(f"random_f2_{i}", "random", FACTOR, -1, "") for i in range(1, DRAWS + 1)]
    con.execute("DROP TABLE IF EXISTS ppl_wiki")
    con.execute("CREATE TABLE ppl_wiki (cond TEXT, kind TEXT, axis INT, pole TEXT, "
                "factor REAL, chunk INT, nll REAL, ntok INT)")
    rows = []
    for name, kind, factor, ax, pl in conds:
        if kind == "base":
            hs = nullcontext()
        elif kind == "pole":
            hs = gain(model, pole_heads(con, ax, pl), factor)
        else:
            hs = gain(model, rng.sample(allh, 24), factor)
        with hs:
            part = chunks(model, ids)
        p = pooled(part)
        C.log(f"[ppl] {name:13s} ppl {p:8.4f}  chunks "
              f"{' '.join(f'{pooled([r]):.2f}' for r in part)}  ({time.time()-t0:.0f}s)")
        for ci, (nll, ntok) in enumerate(part):
            rows.append((name, kind, ax, pl, factor, ci, nll, ntok))
    con.executemany("INSERT INTO ppl_wiki VALUES (?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[ppl] {len(rows)} rows, {time.time()-t0:.0f}s")


def stage_report(con):
    def ppl(cond, extra=""):
        return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki where cond=? " + extra,
                                   (cond,)).fetchone()[0])

    b = ppl("base")
    bs = [math.exp(n / t) for n, t in con.execute(
        "select nll,ntok from ppl_wiki where cond='base'")]
    m = sum(bs) / len(bs)
    sd = (sum((x - m) ** 2 for x in bs) / len(bs)) ** 0.5
    C.log(f"[rep] base ppl {b:.4f}  chunk min {min(bs):.2f} max {max(bs):.2f} "
          f"mean {m:.4f} sd {sd:.4f} (n{len(bs)})")

    # draw-level random control: one pooled ppl per draw, spread across draws
    names = [r[0] for r in con.execute(
        "select distinct cond from ppl_wiki where cond like 'random%' order by cond")]
    rp = [ppl(n) for n in names]
    rm = sum(rp) / len(rp)
    rsd = (sum((x - rm) ** 2 for x in rp) / len(rp)) ** 0.5
    C.log(f"[rep] random x2 draw ppls {' '.join(f'{x:.4f}' for x in rp)} "
          f"mean {rm:.4f} sd {rsd:.4f} (n{len(rp)})")

    for name in [r[0] for r in con.execute(
            "select distinct cond from ppl_wiki where kind='pole' order by cond")]:
        p = ppl(name)
        z = (p - rm) / (rsd + 1e-12)
        C.log(f"[rep] {name:13s} ppl {p:.4f}  delta {p-b:+.4f} ({100*(p/b-1):+.2f}%) "
              f"| z vs random {z:+.2f}")

    C.log("[rep] per-condition chunk spread (min / max / sd of the 7 chunk ppls)")
    for name in [r[0] for r in con.execute("select distinct cond from ppl_wiki order by cond")]:
        cs = [math.exp(n / t) for n, t in con.execute(
            "select nll,ntok from ppl_wiki where cond=? order by chunk", (name,))]
        cm = sum(cs) / len(cs)
        csd = (sum((x - cm) ** 2 for x in cs) / len(cs)) ** 0.5
        C.log(f"[rep] {name:13s} {min(cs):6.2f} {max(cs):6.2f} {csd:6.3f}")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage == "report":
        stage_report(con)
        return
    stage_run(con)
    stage_report(con)


if __name__ == "__main__":
    main()
