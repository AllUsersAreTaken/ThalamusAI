"""Part 39: is axis 2 cheap, or do its heads just live in quiet layers?

Part 38 found both poles of axis 2 cost 10-12 % held-out perplexity at x2 gain,
versus 20-27 % for axis 1's negative pole and axis 0's negative pole, and 24 %
for random 24-head sets. That is a 2.6x spread and the first usable ordering,
but it has two confounds that a 24-head pole cannot separate from its axis:

  1. LAYER. Axis 2's heads sit in layers 19-27. If those layers are quieter or
     cheaper on this text, the poles look cheap for a reason that has nothing to
     do with what axis 2 computes. Control: draw 24 heads with the pole's EXACT
     per-layer counts but outside its loading order, 3 sets per pole, x2.

  2. DIRECTION vs head identity. x2 doubles each head's signed contribution.
     If the pole's cheapness is a property of the head subset (low write
     energy), then flipping the sign on the SAME 24 heads (f = -2) should be
     similarly cheap; if direction matters, -2 and +2 must differ.

Plus a direct measurement of the confound itself: the mean L2 norm of each
head's output slice on the same text, so "axis 2 sits in quieter layers" is
measured rather than inferred. That is one extra forward pass, not an ablation.

python harness/cx_ppl3.py --stage all|energy|report
"""

from __future__ import annotations

import math
import random
import sqlite3
import time
from contextlib import nullcontext

import torch

import cx_common as C
from cx_ppl import NTOK, chunks, gain, pole_heads, pooled

# Axis 2 is the pair of interest; axes 0 and 1 are included so "it is just the
# layers" can fail or survive on the poles that are NOT cheap. All four sit in
# the L19-L27 band, so a layer-matched control is the right control for each.
AXES = ((0, "neg"), (1, "neg"), (2, "neg"), (2, "pos"))
DRAWS = 10       # layer-matched off-axis sets per pole: draw sd ~1.2 ppl, so
                  # 3 draws gave a standard error near 0.8 and the first two
                  # runs' means differed by 2.0. 10 draws give ~0.4.
ALT = -2.0        # sign flip on the identical heads


def band_heads(con, axis, pole, rng):
    """24 heads with the pole's exact per-layer counts, none of its own heads."""
    heads = pole_heads(con, axis, pole)
    own = set(heads)
    layers = [l for l, _ in heads]          # multiset keeps the exact counts
    avail = {l: [(l, h) for h in range(C.H) if (l, h) not in own] for l in set(layers)}
    return [avail[l].pop(rng.randrange(len(avail[l]))) for l in layers]


def stage_run(con):
    t0 = time.time()
    tok, model = C.load_model()
    ids = C.text_ids(tok, NTOK)
    rng = random.Random(41)
    con.execute("DROP TABLE IF EXISTS ppl_wiki2")
    con.execute("CREATE TABLE ppl_wiki2 (cond TEXT, kind TEXT, axis INT, pole TEXT, "
                "factor REAL, draw INT, chunk INT, nll REAL, ntok INT)")
    conds = [("base", "base", -1, "", 1.0, 0, None)]
    for axis, pole in AXES:
        conds.append((f"axis{axis}_{pole}_f2", "pole", axis, pole, 2.0, 0, None))
    for axis, pole in AXES:
        for i in range(1, DRAWS + 1):
            conds.append((f"offband_{axis}{pole}", "offband", axis, pole, 2.0, i, None))
    for axis, pole in AXES:
        conds.append((f"signflip_{axis}{pole}", "signflip", axis, pole, ALT, 0, None))
    rows = []
    for name, kind, axis, pole, factor, draw, _ in conds:
        if kind == "base":
            hs = nullcontext()
        elif kind == "pole":
            hs = gain(model, pole_heads(con, axis, pole), factor)
        elif kind == "offband":
            hs = gain(model, band_heads(con, axis, pole, rng), factor)
        else:
            hs = gain(model, pole_heads(con, axis, pole), factor)
        with hs:
            part = chunks(model, ids)
        p = pooled(part)
        C.log(f"[p39] {name:15s} draw{draw} f{factor:+.1f} ppl {p:8.4f} ({time.time()-t0:.0f}s)")
        for ci, (nll, ntok) in enumerate(part):
            rows.append((name, kind, axis, pole, factor, draw, ci, nll, ntok))
    con.executemany("INSERT INTO ppl_wiki2 VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[p39] {len(rows)} rows, {time.time()-t0:.0f}s")


@torch.no_grad()
def stage_energy(model, con, ids):
    """Mean L2 norm of each head's o_proj input slice on the same text."""
    t0 = time.time()
    acc = torch.zeros(C.L, C.H)
    n = 0
    hs = []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            v = inp[0].detach()
            v = v.view(v.shape[0], v.shape[1], C.H, C.DH)
            acc[l] += v.pow(2).sum(-1).sqrt().mean((0, 1)).cpu()
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    for s in range(0, len(ids) - 512, 512):
        x = torch.tensor([ids[s:s + 512]], device="cuda")
        model(input_ids=x, use_cache=False)
        n += 1
    for h in hs:
        h.remove()
    acc /= max(n, 1)
    con.execute("DROP TABLE IF EXISTS head_energy")
    con.execute("CREATE TABLE head_energy (layer INT, head INT, norm REAL)")
    rows = [(l, h, float(acc[l, h])) for l in range(C.L) for h in range(C.H)]
    con.executemany("INSERT INTO head_energy VALUES (?,?,?)", rows)
    con.commit()
    C.log(f"[p39] energy {len(rows)} heads over {n} chunks, {time.time()-t0:.0f}s")


def random_controls(con):
    """Part 37/38's three random x2 sets, from the same text and chunking."""
    r = [math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki where cond=?",
                               (c,)).fetchone()[0])
         for c in ("random_f2_1", "random_f2_2", "random_f2_3")]
    m = sum(r) / len(r)
    return m, (sum((x - m) ** 2 for x in r) / len(r)) ** 0.5


def stage_report(con):
    b = math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki2 where cond='base'")
                 .fetchone()[0])
    rm, rsd = random_controls(con)
    C.log(f"[rep] base {b:.4f}  random x2 {rm:.4f} +- {rsd:.4f} (Part 37/38, same text)")

    def ppl(cond, extra=""):
        return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki2 where cond=? " + extra,
                                     (cond,)).fetchone()[0])

    for axis, pole in AXES:
        p = ppl(f"axis{axis}_{pole}_f2")
        C.log(f"[rep] axis{axis}_{pole}_f2  ppl {p:.4f}  delta {p-b:+.4f} "
              f"({100*(p/b-1):+.2f}%)  z {(p-rm)/(rsd+1e-12):+.2f}")
    for axis, pole in AXES:
        ps = [ppl(f"offband_{axis}{pole}", f"and draw={i}") for i in range(1, DRAWS + 1)]
        m = sum(ps) / len(ps)
        sd = (sum((x - m) ** 2 for x in ps) / len(ps)) ** 0.5
        q = ppl(f"axis{axis}_{pole}_f2")
        C.log(f"[rep] offband_{axis}{pole:3s} mean {m:.4f} sd {sd:.4f}  "
              f"delta {m-b:+.4f} ({100*(m/b-1):+.2f}%)  z {(m-rm)/(rsd+1e-12):+.2f}  "
              f"pole - same-layer = {q-m:+.4f}  draws {' '.join(f'{x:.2f}' for x in ps)}")
    for axis, pole in AXES:
        p = ppl(f"signflip_{axis}{pole}")
        q = ppl(f"axis{axis}_{pole}_f2")
        C.log(f"[rep] signflip_{axis}{pole:3s} ppl {p:.4f}  delta {p-b:+.4f} "
              f"({100*(p/b-1):+.2f}%)  z {(p-rm)/(rsd+1e-12):+.2f}  | +2 was {q:.4f} "
              f"({100*(q/b-1):+.2f}%), -2 minus +2 = {p-q:+.4f}")
    for axis, pole in AXES:
        al = con.execute("select layer,head from spec_pole where axis=? and pole=? "
                          "order by load limit 24", (axis, pole)).fetchall()
        own = set(al)
        layers = sorted({l for l, _ in al})
        pn = sum(n for l, h, n in con.execute(
            "select layer,head,norm from head_energy where layer in (%s)" %
            ",".join(map(str, layers))) if (l, h) in own)
        alln = [n for l, h, n in con.execute(
            "select layer,head,norm from head_energy where layer in (%s)" %
            ",".join(map(str, layers))) if (l, h) not in own]
        q = sum(alln) / len(alln)
        C.log(f"[rep] energy axis{axis} {pole:3s}: pole heads {pn/24:.4f}  layer-matched off-axis "
              f"{q:.4f}  ratio {(pn/24)/q:.3f} (n{len(alln)})")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage == "report":
        stage_report(con)
        return
    tok, model = C.load_model()
    ids = C.text_ids(tok, NTOK)
    if stage in ("run", "all"):
        stage_run(con)
    if stage in ("energy", "all"):
        stage_energy(model, con, ids)
    stage_report(con)


if __name__ == "__main__":
    main()
