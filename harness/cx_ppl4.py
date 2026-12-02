"""Part 40: does loading predict within-band impact on the remaining axes?

Part 39 measured, for four poles, whether a pole costs more perplexity than 24
heads drawn with the pole's own layer counts but none of its loading. Axes 0 and
1 negative did (+4.5 and +2.5 nats, 9.4 and 6.2 SE); axis 2's two poles did not.
That leaves "loading identifies the impactful heads" resting on two poles, both
negative.

This part closes the two remaining holes: axis 1's POSITIVE pole (the other side
of an axis whose negative pole survived) and axis 3, both poles, which is above
the permutation null at z = +16.7 and was never lesion-tested at all.

Axis 3 has no rows in spec_axis/spec_pole because Part 35 stored only its top
three axes, so this harness recomputes the same SVD deterministically and writes
spec_axis3/spec_pole3 before measuring. Its own table (ppl_wiki3) keeps Part 39's
random draws and checked tables from drifting.

python harness/cx_ppl4.py --stage poles|run|report|all
"""

from __future__ import annotations

import math
import random
import sqlite3
import time
from contextlib import nullcontext

import torch

import cx_common as C
from cx_connect import profiles
from cx_ppl import NTOK, chunks, gain, pooled
from cx_spectrum import centred, svd

AXES = ((1, "pos"), (3, "neg"), (3, "pos"))
DRAWS = 10
ALT = -2.0
POLE_ORDER = ("axis1_pos", "axis3_neg", "axis3_pos")
POLE = 24


def heads_of(con, axis, pole):
    """Axis 3 lives in its own tables here; axes 0-2 use Part 35's."""
    tab = "spec_pole3" if axis == 3 else "spec_pole"
    return con.execute(f"select layer,head from {tab} where axis=? and pole=? "
                       f"order by load limit {POLE}", (axis, pole)).fetchall()


def axis3(con):
    fams, P = profiles(con)
    U, S, Vh = svd(centred(P))
    con.execute("DROP TABLE IF EXISTS spec_axis3")
    con.execute("CREATE TABLE spec_axis3 (axis INT, family TEXT, u REAL)")
    con.execute("DROP TABLE IF EXISTS spec_pole3")
    con.execute("CREATE TABLE spec_pole3 (axis INT, pole TEXT, layer INT, head INT, load REAL)")
    con.executemany("INSERT INTO spec_axis3 VALUES (?,?,?)",
                    [(3, f, float(U[i, 3])) for i, f in enumerate(fams)])
    rows = []
    for tag, idx in (("pos", Vh[3].topk(POLE).indices), ("neg", (-Vh[3]).topk(POLE).indices)):
        for h in idx.tolist():
            rows.append((3, tag, h // C.H, h % C.H, float(Vh[3, h])))
    con.executemany("INSERT INTO spec_pole3 VALUES (?,?,?,?,?)", rows)
    con.commit()
    tot = float(S.pow(2).sum())
    C.log(f"[p40] axis 3 s {float(S[3]):.1f} var {float(S[3].pow(2))/tot*100:.1f}%")
    up = sorted([(float(U[i, 3]), f) for i, f in enumerate(fams)], reverse=True)
    C.log("[p40] axis3 pro " + ", ".join(f"{f} {v:+.2f}" for v, f in up[:4]))
    C.log("[p40] axis3 anti " + ", ".join(f"{f} {v:+.2f}" for v, f in up[-4:][::-1]))


def band_from(heads, rng):
    """24 heads with the pole's exact per-layer counts, none of its own heads."""
    own = set(heads)
    layers = [l for l, _ in heads]
    avail = {l: [(l, h) for h in range(C.H) if (l, h) not in own] for l in set(layers)}
    return [avail[l].pop(rng.randrange(len(avail[l]))) for l in layers]


def stage_run(con):
    t0 = time.time()
    tok, model = C.load_model()
    ids = C.text_ids(tok, NTOK)
    rng = random.Random(47)
    con.execute("DROP TABLE IF EXISTS ppl_wiki3")
    con.execute("CREATE TABLE ppl_wiki3 (cond TEXT, kind TEXT, axis INT, pole TEXT, "
                "factor REAL, draw INT, chunk INT, nll REAL, ntok INT)")
    conds = [("base", "base", -1, "", 1.0, 0)]
    conds += [(f"axis{a}_{p}_f2", "pole", a, p, 2.0, 0) for a, p in AXES]
    for a, p in AXES:
        conds += [(f"offband_{a}{p}", "offband", a, p, 2.0, i) for i in range(1, DRAWS + 1)]
    conds += [(f"signflip_{a}{p}", "signflip", a, p, ALT, 0) for a, p in AXES]
    rows = []
    for name, kind, axis, pole, factor, draw in conds:
        if kind == "base":
            hs = nullcontext()
        elif kind == "offband":
            hs = gain(model, band_from(heads_of(con, axis, pole), rng), factor)
        else:
            hs = gain(model, heads_of(con, axis, pole), factor)
        with hs:
            part = chunks(model, ids)
        C.log(f"[p40] {name:15s} draw{draw:2d} f{factor:+.1f} ppl {pooled(part):8.4f} "
              f"({time.time()-t0:.0f}s)")
        for ci, (nll, ntok) in enumerate(part):
            rows.append((name, kind, axis, pole, factor, draw, ci, nll, ntok))
    con.executemany("INSERT INTO ppl_wiki3 VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[p40] {len(rows)} rows, {time.time()-t0:.0f}s")


def stage_report(con):
    b = math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki3 where cond='base'")
                 .fetchone()[0])
    rnd = [math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki where cond=?",
                                (c,)).fetchone()[0])
           for c in ("random_f2_1", "random_f2_2", "random_f2_3")]
    rm = sum(rnd) / len(rnd)
    C.log(f"[rep] base {b:.4f}  random x2 {rm:.4f}")

    def ppl(cond, extra=""):
        return math.exp(con.execute("select sum(nll)/sum(ntok) from ppl_wiki3 where cond=? " + extra,
                                     (cond,)).fetchone()[0])

    for pole in POLE_ORDER:
        axis, side = pole.split("_")[0][4:], pole.split("_")[1]
        p = ppl(f"{pole}_f2")
        ps = [ppl(f"offband_{axis}{side}", f"and draw={i}") for i in range(1, DRAWS + 1)]
        m = sum(ps) / len(ps)
        sd = (sum((x - m) ** 2 for x in ps) / len(ps)) ** 0.5
        se = sd / len(ps) ** 0.5
        lay = sorted({l for l, _ in heads_of(con, int(axis), side)})
        C.log(f"[rep] {pole:10s} ppl {p:.4f} ({100*(p/b-1):+.2f}%)  same-layer {m:.4f} "
              f"+-{sd:.4f} ({100*(m/b-1):+.2f}%)  pole - same-layer {p-m:+.4f} "
              f"({(p-m)/se:+.1f} SE, se {se:.3f})  layers {lay[0]}-{lay[-1]}")
    for pole in POLE_ORDER:
        axis, side = pole.split("_")[0][4:], pole.split("_")[1]
        q = ppl(f"{pole}_f2")
        p = ppl(f"signflip_{axis}{side}")
        C.log(f"[rep] signflip {pole:10s} {p:.1f}  ({100*(p/b-1):+.0f}%)  | +2 {q:.3f}")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage in ("poles", "all"):
        axis3(con)
    if stage == "report":
        stage_report(con)
        return
    if stage in ("run", "all"):
        stage_run(con)
        stage_report(con)


if __name__ == "__main__":
    main()
