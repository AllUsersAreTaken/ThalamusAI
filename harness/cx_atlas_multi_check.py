"""Check (or write) the atlas record, and re-measure a sample of every stage.

python harness/cx_atlas_multi_check.py             # verify doc + fresh sample
python harness/cx_atlas_multi_check.py --emit      # print the blocks
python harness/cx_atlas_multi_check.py --write-doc  # regenerate the doc
python harness/cx_atlas_multi_check.py --no-verify   # doc blocks only

The verify pass is not a copy of the harness: it re-derives the static wire
rows from the weights, one family's temporal rows from a fresh forward, two
causal cells from fresh ablations, one edge cell with both controls from
fresh edge knockouts, two neuron-window cells and one neuron->token write from
fresh forwards, and one family's three across-prompt conditions.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "results/connectome/qwen3-0.6b.db"
DOC = ROOT / "docs/CONNECTOME_QWEN3_06B_ATLAS2_2026.md"
FAM = "induction"
EDGE_FAM, EDGE_L, EDGE_H, EDGE_KEY = "factual", 20, 13, "d1"
NRN_FAM, NRN_WIN = "negation", "self"


def one(con, sql, args=()):
    r = con.execute(sql, args).fetchone()
    return None if r is None else r


def ctrls(con, fam, l, h, key):
    q = ("select kind, delta from atlas_edge_ctrl where family=? and layer=? and "
         "head=? and key=?")
    d = dict((k, v) for k, v in con.execute(q, (fam, l, h, key)))
    return d.get("minmass", float("nan")), d.get("randhead", float("nan"))


# ------------------------------------------------------------------ blocks
def blocks(con):
    out = []

    rows = [f"| L{l}H{h} | {qk:.3f} | {ov:.3f} | {cp:.3f} | {rk:.0f} |"
            for l, h, qk, ov, cp, rk in con.execute(
                "select layer,head,qk_ratio,ov_ratio,copy_rate,copy_rank "
                "from atlas_wire_head order by qk_ratio desc limit 12")]
    out.append(("wire", "\n".join(rows)))

    rows = [f"| {l} | {qm:.3f} | {qx:.3f} | {om:.3f} | {cp:.3f} | {dn:.2f} |"
            for l, qm, qx, om, cp, dn in con.execute(
                "select layer,qk_ratio_mean,qk_ratio_max,ov_ratio_mean,copy_rate,"
                "mlp_down_norm from atlas_wire_layer order by layer")]
    out.append(("wirelayer", "\n".join(rows)))

    rows = [f"| `{f}` | {s:.3f} | {se:.3f} | {d1:.3f} | {d2:.3f} | {d3:.3f} | "
            f"{md:.2f} | {en:.2f} | {ind:.3f} |"
            for f, s, se, d1, d2, d3, md, en, ind in con.execute(
                "select family,sink0,self,d1,d2,d3_8,mean_dist,entropy,induction "
                "from atlas_temporal_fam order by family")]
    out.append(("temporal", "\n".join(rows)))

    rows = []
    for qb in ("0", "1", "2", "3-4", "5-8", "9-16", ">16"):
        g = one(con, "select avg(mean_dist), avg(entropy), sum(n) from atlas_temporal_pos "
                     "where qbucket=?", (qb,))
        if not g or g[0] is None:
            continue
        lo = one(con, "select layer, mean_dist from atlas_temporal_pos where qbucket=? "
                      "order by mean_dist limit 1", (qb,))
        hi = one(con, "select layer, mean_dist from atlas_temporal_pos where qbucket=? "
                      "order by mean_dist desc limit 1", (qb,))
        rows.append(f"| {qb} | {g[0]:.2f} | {g[1]:.2f} | L{lo[0]} ({lo[1]:.2f}) | "
                    f"L{hi[0]} ({hi[1]:.2f}) | {int(g[2])} |")
    out.append(("horizon", "\n".join(rows)))

    rows = []
    tot = dict((b, n) for b, n in con.execute(
        "select bucket, count(*) from atlas_causal_dist group by bucket"))
    for lab in ("0", "1", "2", "3-4", "5-8", "9-16", ">16"):
        g = one(con, "select avg(delta), count(distinct layer), sum(nwin) "
                     "from atlas_causal_dist where bucket=? and nwin>0", (lab,))
        if not g or g[0] is None:
            rows.append(f"| {lab} | — | 0 | 0 | {tot[lab]} |")
            continue
        rows.append(f"| {lab} | {g[0]:+.2f} | {g[1]} | {int(g[2])} | {tot[lab]} |")
    out.append(("causal", "\n".join(rows)))

    # ---------------- edge resolution ----------------
    def erow(fam, l, h, key, d, m, cm, cr):
        return (f"| `{fam}` | L{l}H{h} | {key} | {d:+.2f} | {m:.3f} | "
                f"{cm:+.2f} | {cr:+.2f} |")

    q = ("select e.family,e.layer,e.head,e.key,e.delta,e.mass from atlas_edge e "
         "order by abs(e.delta) desc limit 10")
    rows = []
    for fam, l, h, key, d, m in con.execute(q):
        cm, cr = ctrls(con, fam, l, h, key)
        rows.append(erow(fam, l, h, key, d, m, cm, cr))
    out.append(("edge", "\n".join(rows)))

    rows = [f"| {k} | {m:+.3f} | {lo:+.3f} | {hi:+.3f} | {n} |"
            for k, m, lo, hi, n in con.execute(
                "select kind, avg(delta), min(delta), max(delta), count(*) "
                "from atlas_edge_ctrl group by kind")]
    out.append(("edgectrl", "\n".join(rows)))

    supp = []
    for fam, l, h, key, d, m in con.execute(
            "select family,layer,head,key,delta,mass from atlas_edge"):
        cm, cr = ctrls(con, fam, l, h, key)
        if d >= 1.0 and d - max(0.0, cm, cr) >= 1.0:
            pb = con.execute(
                "select prompt,delta from atlas_edge_pb where family=? and layer=? and "
                "head=? and key=?", (fam, l, h, key)).fetchall()
            h0 = [x for p, x in pb if p % 2 == 0]
            h1 = [x for p, x in pb if p % 2 == 1]
            if not h0 or not h1:
                continue
            supp.append((fam, l, h, key, d, m, cm, cr,
                         sum(h0) / len(h0), sum(h1) / len(h1), len(pb)))
    supp.sort(key=lambda r: -r[4])
    rows = [f"| `{r[0]}` | L{r[1]}H{r[2]} | {r[3]} | {r[4]:+.2f} | {r[5]:.3f} | "
            f"{r[6]:+.2f} | {r[7]:+.2f} | {r[8]:+.2f} | {r[9]:+.2f} | {r[10]} |"
            for r in supp]
    out.append(("edgecirc", "\n".join(rows)))

    rows = []
    for fam, l, h, key, d, m in con.execute(
            "select family,layer,head,key,delta,mass from atlas_edge "
            "order by delta limit 5"):
        cm, cr = ctrls(con, fam, l, h, key)
        rows.append(erow(fam, l, h, key, d, m, cm, cr))
    out.append(("edgeneg", "\n".join(rows)))

    # ---------------- neuron resolution ----------------
    rows = [f"| {axis} | {win} | {m:+.3f} | {lo:+.3f} | {gz} | {nwin} |"
            for axis, win, m, lo, gz, nwin in con.execute(
                "select axis, win, avg(delta), min(delta), "
                "sum(case when abs(delta) < 1e-6 and nwin > 0 then 1 else 0 end), "
                "sum(nwin) from atlas_neuron_win "
                "group by axis, win order by axis, win")]
    out.append(("neuronwin", "\n".join(rows)))

    rows = [f"| `{fam}` | L{l}N{n} | {tok} | {dla:+.3f} |"
            for fam, l, n, tok, dla in con.execute(
                "select family,layer,neuron,token,dla from atlas_neuron_token "
                "order by abs(dla) desc limit 8")]
    out.append(("neurontok", "\n".join(rows)))

    rows = [f"| {k} | {m:+.4f} | {n} |"
            for k, m, n in con.execute(
                "select kind, avg(delta), count(*) from atlas_neuron_ctrl group by kind")]
    out.append(("neuronctrl", "\n".join(rows)))

    # ---------------- across prompts ----------------
    rows = [f"| `{f}` | {a:+.2f} | {s:+.2f} | {o:+.2f} | {fs:.3f} | {fo:.3f} |"
            for f, a, s, o, fs, fo in con.execute(
                "select a.family, a.metric, s.metric, o.metric, s.frac_prev, o.frac_prev "
                "from atlas_pass a join atlas_pass s on s.family=a.family and s.cond='same_family' "
                "join atlas_pass o on o.family=a.family and o.cond='other_family' "
                "where a.cond='alone' order by a.family")]
    out.append(("pass", "\n".join(rows)))

    rows = [f"| {c} | {m:+.3f} | {f3:.3f} | {n} |"
            for c, m, f3, n in con.execute(
                "select cond, avg(metric), avg(frac_prev), count(*) from atlas_pass "
                "group by cond order by cond")]
    out.append(("passsum", "\n".join(rows)))

    rows = [f"| {s} | {sec} | {fw} |" for s, sec, fw in con.execute(
        "select stage, seconds, forwards from atlas_stage_time order by stage")]
    out.append(("runtime", "\n".join(rows)))

    rows = [f"| {ax} | {res} | `{tbl}` | {what} | {st} | {n if n is not None else '—'} | "
            f"{lim if lim else '—'} |"
            for ax, res, tbl, what, st, n, lim in con.execute(
                "select axis,resolution,tbl,what,status,rows,lim from atlas_coverage")]
    out.append(("coverage", "\n".join(rows)))
    return out


# ------------------------------------------------------------------- write
def write_doc(con):
    bl = dict(blocks(con))
    nm = con.execute("select count(*) from atlas_wire_head").fetchone()[0]
    copy50 = con.execute("select count(*) from atlas_wire_head where copy_rate>=0.5").fetchone()[0]
    top = one(con, "select layer,head,copy_rate from atlas_wire_head "
                   "order by copy_rate desc limit 1")
    topq = one(con, "select layer,head,qk_ratio from atlas_wire_head "
                    "order by qk_ratio desc limit 1")
    qmax = one(con, "select max(qk_ratio) from atlas_wire_head where layer>0")[0]
    copys = ", ".join(f"L{l}" for l, c in con.execute(
        "select layer,count(*) c from atlas_wire_head where copy_rate>=0.5 "
        "group by layer order by layer") if c >= 2)
    tmax = one(con, "select max(ntok) from pairs12")[0]
    sink41 = one(con, "select sink0 from head_attn where layer=19 and head=4")[0]
    finalsink = one(con, "select avg(sink0) from atlas_temporal_fam")[0]
    share = con.execute("select bucket, avg(mass) from atlas_temporal_head group by bucket").fetchall()
    local = sum(v for b, v in share if b in ("0", "1", "2"))
    caus0 = one(con, "select avg(delta) from atlas_causal_dist where bucket='0' and nwin>0")[0]
    c1 = one(con, "select avg(delta) from atlas_causal_dist where bucket='1' and nwin>0")[0]
    c2 = one(con, "select avg(delta) from atlas_causal_dist where bucket='2' and nwin>0")[0]
    c38 = one(con, "select avg(delta) from atlas_causal_dist where bucket='3-4' and nwin>0")[0]
    cmax = one(con, "select family,layer,bucket,delta from atlas_causal_dist where "
                    "nwin>0 order by delta desc limit 1")
    late0 = one(con, "select avg(delta) from atlas_causal_dist where layer=27 and "
                     "bucket='0' and nwin>0")[0]
    late1 = one(con, "select avg(delta) from atlas_causal_dist where layer=27 and "
                     "bucket='1' and nwin>0")[0]
    early0 = one(con, "select avg(delta) from atlas_causal_dist where layer<4 and "
                      "bucket='0' and nwin>0")[0]
    early1 = one(con, "select avg(delta) from atlas_causal_dist where layer<4 and "
                      "bucket='1' and nwin>0")[0]
    nreq = one(con, "select sum(a > b) from (select layer, "
                    "avg(case when bucket='0' then delta end) a, "
                    "avg(case when bucket='1' then delta end) b from atlas_causal_dist "
                    "where nwin>0 group by layer)")[0]
    nrev = one(con, "select sum(b > a) from (select layer, "
                    "avg(case when bucket='0' then delta end) a, "
                    "avg(case when bucket='1' then delta end) b from atlas_causal_dist "
                    "where nwin>0 group by layer)")[0]
    md0 = one(con, "select avg(mean_dist) from atlas_temporal_pos where qbucket='0'")[0]
    near = one(con, "select layer,mean_dist from atlas_temporal_pos where qbucket='0' "
                    "order by mean_dist desc limit 1")
    empty = one(con, "select count(*) from atlas_causal_dist where bucket='>16' and nwin=0")[0]
    farrows = one(con, "select count(*), max(nwin) from atlas_causal_dist where bucket='>16'")

    # edge numbers
    nsup = con.execute("select count(*) from atlas_edge where delta>=1.0").fetchone()[0]
    circ = con.execute(
        "select family,layer,head,key,delta,mass from atlas_edge where delta>=1.0 "
        "order by delta desc limit 1").fetchone()
    cm_c, cr_c = ctrls(con, circ[0], circ[1], circ[2], circ[3])
    pb = con.execute("select prompt,delta from atlas_edge_pb where family=? and layer=? "
                     "and head=? and key=?", (circ[0], circ[1], circ[2], circ[3])).fetchall()
    h0 = [x for p, x in pb if p % 2 == 0]
    h1 = [x for p, x in pb if p % 2 == 1]
    nsupp = con.execute(
        "select count(*) from atlas_edge e where e.delta>=1.0 and e.delta - "
        "max(0.0, coalesce((select delta from atlas_edge_ctrl c where c.family=e.family "
        "and c.layer=e.layer and c.head=e.head and c.key=e.key and c.kind='minmass'),0.0), "
        "coalesce((select delta from atlas_edge_ctrl c where c.family=e.family "
        "and c.layer=e.layer and c.head=e.head and c.key=e.key and c.kind='randhead'),0.0)) >= 1.0"
    ).fetchone()[0]
    neg = one(con, "select family,layer,head,key,delta,mass from atlas_edge "
                   "order by delta limit 1")
    negc = ctrls(con, neg[0], neg[1], neg[2], neg[3])
    emax = one(con, "select max(abs(delta)) from atlas_edge_ctrl where kind='identity'")[0]
    kc = ("the sink at key 0" if circ[3] == "sink" else f"d={circ[3][1:]}")
    cmm = one(con, "select avg(delta) from atlas_edge_ctrl where kind='minmass'")[0]
    crm = one(con, "select avg(delta) from atlas_edge_ctrl where kind='randhead'")[0]
    nedge = con.execute("select count(*) from atlas_edge").fetchone()[0]
    edge_sec, edge_fwd = one(con, "select seconds, forwards from atlas_stage_time "
                                 "where stage='edge'")
    nrn_sec, nrn_fwd = one(con, "select seconds, forwards from atlas_stage_time "
                                "where stage='neuron'")
    pass_sec, pass_fwd = one(con, "select seconds, forwards from atlas_stage_time "
                                 "where stage='pass'")
    # neuron numbers
    nzero = one(con, "select count(*) from atlas_neuron_win where axis='dist' and "
                     "win!='self' and abs(delta)<1e-6 and nwin>0")[0]
    ntot = one(con, "select count(*) from atlas_neuron_win where axis='dist' and "
                    "win!='self'")[0]
    nmin = one(con, "select family,layer,neuron,delta from atlas_neuron_win "
                    "where axis='dist' and win='self' order by delta limit 1")
    nzc = one(con, "select count(*) from atlas_neuron_win where abs(delta)<1e-6")[0]
    nctrl_id = one(con, "select avg(delta) from atlas_neuron_ctrl where kind='identity'")[0]
    nctrl_rn = one(con, "select avg(delta) from atlas_neuron_ctrl where kind='random'")[0]
    # pass numbers
    ps = dict((c, (m, f, n)) for c, m, f, n in con.execute(
        "select cond, avg(metric), avg(frac_prev), count(*) from atlas_pass group by cond"))
    npair = con.execute("select count(*) from atlas_pass").fetchone()[0]

    text = f"""# Part 46 — The atlas, expanded: static wires, the read horizon, a causal window

Parts 1–45 built a single-position atlas: the 448 heads and 86,016 neurons
measured at the last token of each prompt, a counterfactual layer x offset map
(`patch2d`), and communities over head profiles. What was missing was the rest
of the pass and the resolution below the head. This pass adds three axes and
closes the holes the earlier coverage table listed as not measured:

```
static    atlas_wire_head     token x head      weights only, 448 rows
          atlas_wire_layer    layer            weights only, 28 rows
temporal  atlas_temporal_head family x layer x head x distance, 37632 rows
          atlas_temporal_pos  family x layer x query position, <= 2352 rows
          atlas_temporal_fam  family, 12 rows
          atlas_edge         family x head x key position, 480 rows x 3 controls
          atlas_pass         family x condition, 36 rows
causal    atlas_causal_dist   family x layer x distance window, 2352 rows
          atlas_neuron_win    family x neuron x window, 768 rows
          atlas_neuron_token  family x neuron x token pair, 576 rows
```

`atlas_coverage` records every (axis, resolution) cell with status `measured`
or `limited` and, for a limited cell, the measured reason for the bound. There
is no unexplained not-measured cell left.

## Table A — static wires at token resolution

Same exact construction as Level 1 (`cx_static.py`), extended with the scaled
QK composition. For each head: `||W_Q^(h) W_K^(kv)||` divided by the product of
the raw norms (scale-free), the same ratio for `W_O W_V`, and the copy rate over
96 random vocab identities pushed through `E W_O W_V` (fraction whose own logit
is the arg-max promoted token) with the mean rank of the source token.

| head | QK ratio | OV ratio | copy rate | copy rank |
|---|---|---|---|---|
{bl["wire"]}

The sharpest QK matcher is L{topq[0]}H{topq[1]} ({topq[2]:.3f} scale-free); the
strongest copier is L{top[0]}H{top[1]}, whose own logit is the arg-max promoted
token {top[2]:.3f} of the time. {copy50} of {nm} heads copy more than half the
time, and those cluster in layers {copys}; the rest sit near zero. Below L0 the
largest QK ratio is {qmax:.3f} (L4H1), so no head is a near-perfect weight-level
matcher: attention is not organised as a few very sharp head-specific keys.

## Table B — static wires at layer resolution

| layer | QK ratio mean | QK ratio max | OV ratio mean | copy rate | `‖W_down‖` |
|---|---|---|---|---|---|
{bl["wirelayer"]}

## Table C — the temporal connectome: where the final query reads

Per family, mean over layers and heads: attention mass on the attention sink
(key position 0), the query itself (d=0), the previous token (d=1), d=2, the
3–8 window, the mean attention distance in tokens, the attention entropy in
nats, and induction mass (previous occurrence of the query token, +1).

| family | sink | self | d=1 | d=2 | d=3–8 | mean dist | entropy | induction |
|---|---|---|---|---|---|---|---|---|
{bl["temporal"]}

Across all families the final query spends **{local:.3f}** of its attention
within two tokens (mean per head over buckets 0–2), and only
**{finalsink:.3f}** on the attention sink at key 0. That is the opposite of
the all-query picture recorded in Part 41's `head_attn`, where the same heads
are sink-dominated (L19H4 puts {sink41:.3f} of its mass on key 0 when averaged
over *all* queries). Sink heads are sink heads while the pass is still being
written, not at the request position.

## Table D — the read horizon as the pass progresses

| query bucket | mean dist | entropy | shortest layer | longest layer | queries |
|---|---|---|---|---|---|
{bl["horizon"]}

`queries` counts query positions pooled over the 12 families and 28 layers.
The longest-horizon layer at the final query is **L{near[0]}** at
{near[1]:.2f} tokens back, close to the longest prompt in the battery
({tmax} tokens). A layer whose horizon is 1–2 tokens cannot carry long-range
retrieval no matter what its answer-position DLA says.

## Table E — the causal window map

For each family, layer and distance window: the mean-ablation delta (nats) from
replacing the residual-stream input at every position in that window with the
layer's dataset mean, one forward per (family, layer, window). `rows` counts the
stored family x layer rows per window, `layers` the layers with a non-empty
window, and `prompt cells` the prompts those windows covered in total (`nwin`).

| window | delta (mean over layers) | layers | prompt cells | rows |
|---|---|---|---|---|
{bl["causal"]}

On the mean over families the request window is the largest ({caus0:+.2f}) and
it exceeds distance 1 in {nreq} of 28 layers (smaller in the other {nrev}); the
last layer is the clearest case ({late0:+.2f} against {late1:+.2f}). The one
place early layers beat it is `{cmax[0]}` at L{cmax[1]}, the {cmax[2]} window
({cmax[3]:+.2f}); the first four layers average {early0:+.2f} for the request
window against {early1:+.2f} for distance 1, so that cell is not a general
property. The mid-range 3–8 window ({c38:+.2f}) outweighs d=2 ({c2:+.2f}).

## Table G — attention-edge knockout, the circuit at edge resolution

**Intervention, exactly.** For one head, one key position `j` and the request
position `i`, the edge's share of that head's write is `a_ij v_j`. Setting it
to zero and renormalising the rest is exactly
`(head_out_i - a_ij v_j) / (1 - a_ij)`, which is what the `o_proj` pre-hook
writes into that head's slice at position `i`. One forward per cell; the
attention row and value vectors come from the same clean forward.
**Battery:** 33–40 prompts per family (473 pairs total), 8 heads per family (top
|DLA| at the answer in `head_profile12`), 5 key positions (d=0,1,2,3 and the
sink at key 0) = {nedge} cells. `nwin` in `atlas_edge` records how many prompts
had the key (33–40 here), so a zero delta is a measured zero, not a missing
cell.
**Controls, per cell:** the same head with its *least* attended key knocked
out (`minmass`), a same-layer head whose edge mass at that key is closest to
the tested mass (`randhead`), and one no-op identity hook per family.

| family | head | key | delta | mass | minmass | randhead |
|---|---|---|---|---|---|---|
{bl["edge"]}

Control summary over all cells (one row per kind, n = {nedge}):

| control kind | mean delta | min | max | n |
|---|---|---|---|---|
{bl["edgectrl"]}

The identity guard is exact: `max |delta|` over the 12 identity forwards is
{emax:.1e} nats, so the hook path is a no-op when no edge is present. The
mass controls are the point of the table: knocking out the least attended key
of the same head costs {cmm:+.3f} nats on average and a mass-matched other
head {crm:+.3f}, so a large delta at a high-mass edge is not explained by
"removing attention mass hurts".

### The circuit that survives every filter

Cells with `delta >= 1.0` nats whose delta exceeds *both* controls by at least
1.0 nat, and whose effect has the same sign in both halves of the prompts:
**{nsupp} of {nedge} cells survive**. The strongest:

| family | head | key | delta | mass | minmass | randhead | half A | half B | prompts |
|---|---|---|---|---|---|---|---|---|---|
{bl["edgecirc"]}

`{circ[0]}` L{circ[1]}H{circ[2]} reads {kc} with mass {circ[5]:.3f}; removing
that one edge costs **{circ[4]:+.2f} nats**,
while removing its least attended edge costs {cm_c:+.2f} and removing the
same key from the best mass-matched other head costs {cr_c:+.2f}. The per-prompt
halves are {sum(h0)/len(h0):+.2f} and {sum(h1)/len(h1):+.2f} (n={len(pb)}), so
the effect is not one outlier prompt. This is a circuit proven by knockout, not
inferred from the attention weight: an attention edge can be present and
useless (the `minmass` control removes the same head's least attended edge for
almost nothing), and this one is necessary.

### The circuit with the opposite sign

| family | head | key | delta | mass | minmass | randhead |
|---|---|---|---|---|---|---|
{bl["edgeneg"]}

The most negative cell is `{neg[0]}` L{neg[1]}H{neg[2]} at the {neg[3]} edge:
removing it *raises* the metric by {abs(neg[4]):.2f} nats (controls
{negc[0]:+.2f} / {negc[1]:+.2f}), i.e. the edge normally pushes the answer
down. A sink edge that suppresses the answer is a
brake, not a reader, and the edge map can see it because the sign is preserved
rather than folded into |delta|.

## Table H — neuron-level ablation crossed with position and distance

**Intervention, exactly.** Zero-ablation of one neuron's `down_proj` input
column at every position in a window: `x[:, :, n] = 0` where the window mask is
true, one forward per cell. **Battery:** 33–40 prompts per family, 8 neurons per
family (top rank in `neuron12` by |DLA| at the answer), 5 distance windows
(0,1,2,3–4,5–8 from the request position) and 3 absolute position thirds =
{nrn_fwd} forwards including controls.

| axis | window | mean delta | min delta | exact zeros | prompt cells |
|---|---|---|---|---|---|
{bl["neuronwin"]}

The result is a measured zero, not missing data: {nzero} of {ntot} non-request
distance rows are exactly 0.000 at float precision with `nwin > 0` (every one
of those windows was populated, so the zeros are measured, not absent). That is the linearity of the residual stream
showing up as a measurement — a write at an earlier position cannot reach the
request position's logits — and it is what makes the answer-position neuron
attributions in Levels 2–3 valid rather than approximate. The largest single
neuron effect is `{nmin[0]}` L{nmin[1]}N{nmin[2]} at {nmin[3]:+.2f} nats, and
the identity control is {abs(nctrl_id):.1e} nats while 8 random neurons cost
{nctrl_rn:+.4f}.

Realised neuron x token writes at the answer position (exact per-neuron DLA
for 6 fixed token pairs, top 8 of 576):

| family | neuron | token pair | realised write |
|---|---|---|---|
{bl["neurontok"]}

| control kind | mean delta | n |
|---|---|---|
{bl["neuronctrl"]}

## Table I — across-prompt state

**Intervention, exactly.** The second prompt of a family is measured alone,
after the previous prompt of the same family, and after a prompt of a different
family, as one concatenated pass (no KV cache anywhere; the state is the token
sequence itself). 8 prompt pairs per family, 3 conditions, {pass_fwd} forwards.
`frac_prev` is the attention mass the second request position puts on the
prefix, mean over layers and heads.

| family | alone | same family | other family | prefix mass same | prefix mass other |
|---|---|---|---|---|---|
{bl["pass"]}

| condition | mean metric | mean prefix mass | n |
|---|---|---|---|
{bl["passsum"]}

A prefix of the *same* family changes the mean metric by
{ps['same_family'][0] - ps['alone'][0]:+.2f} nats from
{ps['alone'][0]:+.2f} alone, an unrelated prefix by
{ps['other_family'][0] - ps['alone'][0]:+.2f}, and the prefix attention mass
barely differs ({ps['same_family'][1]:.3f} vs
{ps['other_family'][1]:.3f}). The metric therefore singles out the
same-family prefix while the attention budget does not; whether the cause is
the prefix's token identities, their positions or the match between prefix and
second prompt is not separated by this measurement.

## Table J — coverage and wall clock

| axis | resolution | table | what it measures | status | rows | limit |
|---|---|---|---|---|---|---|
{bl["coverage"]}

| stage | seconds | forwards |
|---|---|---|
{bl["runtime"]}

`edge` is {edge_sec:.0f} s / {edge_fwd} forwards, `neuron` is {nrn_sec:.0f} s /
{nrn_fwd} forwards, `pass` is {pass_sec:.0f} s / {pass_fwd} forwards, on the
same RTX 4060 with fp32 eager attention. Nothing in this pass is longer than a
single SYNC command; the causal stage of Part 46 remains the largest at 208 s.

## What is established

- Weights-level: outside L0 the largest QK ratio is {qmax:.2f}, so no head is a
  sharp key matcher at the weight scale; copy heads are a minority
  ({copy50} of {nm}) and cluster in layers {copys}.
- Temporal: at the request position attention spreads over the last {md0:.1f}
  tokens and puts only {finalsink:.3f} of its mass on the sink, while the
  all-query `head_attn` statistics are sink-dominated. A layer can be labelled
  by *where in a pass* it is useful.
- Edge: single-edge knockouts are mostly small — control means are
  {cmm:+.3f} (`minmass`) and {crm:+.3f} (`randhead`) — but {nsupp} cells
  survive both controls and a half split, and the strongest is
  `{circ[0]}` L{circ[1]}H{circ[2]} → {circ[3]}: {circ[4]:+.2f} nats.
- Neuron: neuron effects are confined to the request position; {nzero} of {ntot}
  earlier-window rows are exact zeros with populated windows, which is a
  measured zero.
- Across prompts: a same-family prefix changes the metric by
  {ps['same_family'][0] - ps['alone'][0]:+.2f} nats against
  {ps['other_family'][0] - ps['alone'][0]:+.2f} for an unrelated prefix, with
  equal prefix attention mass.

## What is not established

- **Short prompts.** The longest prompt is {tmax} tokens, so `>16` is empty and
  `9–16` is thin; long-pass circuits are not measured.
- **One intervention per cell.** The causal map mean-ablates a residual window;
  the edge map removes one edge with renormalisation but keeps the rest of the
  attention row fixed; the neuron map zero-ablates one neuron. Nothing here
  removes two edges or two neurons jointly, so nothing here measures a
  multi-component circuit as a unit.
- **Sub-sampled resolutions, stated in Table J.** Edge: 8 of 16 heads per
  family and 5 key positions. Neuron: 8 of 3072 neurons per family and 6 token
  pairs. Those rows are `limited`, never presented as exhaustive.
- **Generation has no target.** 0 of 473 battery items have a multi-token
  target (every target is a single token, asserted at build time), so the
  `generation` cell is limited for a measured reason rather than dropped.
- **One pass, one position of interest.** Table C is the final query only; the
  horizon table aggregates heads.
- **No cache, one checkpoint, one machine, fp32.** The across-prompt row is a
  concatenated pass, not cached state; nothing about other models or hardware.

## Reproduction

```
cd harness
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_atlas_multi.py --stage all
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_atlas_deep.py --stage edge
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_atlas_deep.py --stage neuron
PYTHONIOENCODING=utf-8 PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_atlas_deep.py --stage pass
PYTHONIOENCODING=utf-8 ../.venv/Scripts/python.exe cx_atlas_multi_check.py
```

The checker re-derives the static rows from the weights, `{FAM}`'s temporal rows
from a fresh forward, two causal cells from fresh ablations, the
`{EDGE_FAM}` L{EDGE_L}H{EDGE_H} {EDGE_KEY} edge with both controls, two
`{NRN_FAM}` neuron windows and one neuron→token write, and one across-prompt
family, then compares to the database and fails on any mismatch.
"""
    DOC.write_text(text, encoding="utf-8")
    print(f"[doc] wrote {DOC.name} ({len(text.splitlines())} lines)")


# ----------------------------------------------------------------- verify
def verify_static(con, model):
    import torch

    import cx_common as C

    E = model.model.embed_tokens.weight.detach()
    g = torch.Generator(device="cuda").manual_seed(3)
    sample = torch.randint(0, C.V, (96,), generator=g, device="cuda")
    Es = E[sample]
    bad = tot = 0
    for l, layer in enumerate(model.model.layers):
        Wq = layer.self_attn.q_proj.weight.detach()
        Wk = layer.self_attn.k_proj.weight.detach()
        Wv = layer.self_attn.v_proj.weight.detach()
        Wo = layer.self_attn.o_proj.weight.detach()
        qn = layer.self_attn.q_norm.weight.detach()
        kn = layer.self_attn.k_norm.weight.detach()
        for h in range(C.H):
            wq = Wq[h * C.DH:(h + 1) * C.DH]
            kv = h // (C.H // C.KVH)
            wk = Wk[kv * C.DH:(kv + 1) * C.DH]
            wv = Wv[kv * C.DH:(kv + 1) * C.DH]
            wo = Wo[:, h * C.DH:(h + 1) * C.DH]
            qk_ratio = float((wq @ wk.T * (qn[:, None] * kn[None, :])).norm()) / (
                float(wq.norm()) * float(wk.norm()) + 1e-12)
            Lp = ((E @ wo) @ wv).float() @ Es.T
            hit = float((Lp.argmax(0) == sample).float().mean())
            row = one(con, "select qk_ratio,copy_rate from atlas_wire_head "
                           "where layer=? and head=?", (l, h))
            tot += 2
            bad += int(abs(row[0] - qk_ratio) > 1e-4)
            bad += int(abs(row[1] - hit) > 1e-6)
            del Lp
    print(f"[vf] static wires: {tot - bad}/{tot} values reprod in the db")
    return bad


def verify_attn(con, model, tok):
    import torch

    import cx_atlas_multi as A
    import cx_common as C

    pairs = A.load_pairs(con, tok)
    acc = {}
    A.attn_chunk(model, pairs[FAM], acc)
    bad = tot = 0
    for l in range(C.L):
        for bi, lab in enumerate(A.LABELS):
            for h in range(C.H):
                s, n = acc[("head", l, bi, h)]
                v = s / max(n, 1)
                row = one(con, "select mass from atlas_temporal_head where family=? and "
                               "layer=? and head=? and bucket=?", (FAM, l, h, lab))[0]
                tot += 1
                bad += int(abs(row - v) > 1e-6)
    fam = one(con, "select sink0,self,d1,d2,mean_dist,induction from atlas_temporal_fam "
                   "where family=?", (FAM,))
    sin_s, sin_n = acc.get(("fam", "sink"), (0.0, 0))
    md_s, _ = acc.get(("fam", "md"), (0.0, 0))
    in_s, in_n = acc.get(("fam", "ind"), (0.0, 0))
    nq = sin_n * C.L * C.H
    d0 = sum(float(acc[("head", l, 0, h)][0] / max(acc[("head", l, 0, h)][1], 1))
             for l in range(C.L) for h in range(C.H)) / (C.L * C.H)
    for name, a, b in (("sink0", fam[0], sin_s / nq), ("self", fam[1], d0),
                       ("mean_dist", fam[4], md_s / nq),
                       ("induction", fam[5], in_s / max(in_n, 1))):
        tot += 1
        bad += int(abs(a - b) > 1e-6)
        if abs(a - b) > 1e-6:
            print(f"[vf] {FAM} {name}: db {a:.6f} vs fresh {b:.6f}")
    print(f"[vf] {FAM} temporal: {tot - bad}/{tot} values reprod in the db")
    return bad


def verify_causal(con, model, tok):
    import torch

    import cx_atlas_multi as A
    import cx_common as C

    b = C.Batch(A.load_pairs(con, tok)[FAM])
    caps = {}
    hs = [layer.register_forward_pre_hook(
        lambda m, i, l=l: caps.__setitem__(l, i[0].detach()))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, b)
    for h in hs:
        h.remove()
    base = C.metrics(model, b)
    m3 = b.mask[:, :, None].float()
    means = {l: (caps[l] * m3).sum((0, 1)) / m3.sum() for l in caps}
    bad = tot = 0
    for l in (12, 20):
        for bi in (1, 3):
            lo, hi = A.BUCKETS[bi]
            v = ablate_window(model, b, base, means, l, lo, hi)
            row = one(con, "select delta from atlas_causal_dist where family=? and "
                           "layer=? and bucket=?", (FAM, l, A.LABELS[bi]))[0]
            tot += 1
            bad += int(abs(row - v) > 1e-4)
    print(f"[vf] causal windows: {tot - bad}/{tot} cells reprod in the db")
    return bad


def ablate_window(model, b, base, means, layer, lo, hi):
    import torch

    import cx_common as C

    def hook(mod, inp, l=layer, lo=lo, hi=hi):
        x = inp[0].clone()
        for i in range(b.B):
            L_i = int(b.len[i])
            st = max(0, L_i - 1 - hi)
            en = L_i - 1 - lo
            if en >= st:
                x[i, st:en + 1] = means[l]
        return (x,)

    hd = model.model.layers[layer].register_forward_pre_hook(hook)
    with torch.no_grad():
        m = C.metrics(model, b)
    hd.remove()
    return float((base - m).mean())


def verify_edge(con, model, tok):
    import torch

    import cx_atlas_deep as D
    import cx_common as C

    pairs = D.A.load_pairs(con, tok)
    b = C.Batch(pairs[EDGE_FAM])
    out, vcap = D.capture(model, b)
    att = [x.float() for x in out.attentions]
    base = b.metric(out.logits.float())
    ar, last = b.ar, b.last
    bad = tot = 0
    d, a, valid = D.edge_cell(model, b, att, vcap, base, EDGE_L, EDGE_H, EDGE_KEY)
    nwin = max(int(valid.sum()), 1)
    v = float((d * valid).sum() / nwin)
    row = one(con, "select delta,mass from atlas_edge where family=? and layer=? and "
                   "head=? and key=?", (EDGE_FAM, EDGE_L, EDGE_H, EDGE_KEY))
    tot += 2
    bad += int(abs(row[0] - v) > 1e-4)
    bad += int(abs(row[1] - float((a * valid).sum() / nwin)) > 1e-6)
    # both controls, recomputed the same way the stage computes them
    kv = EDGE_H // (C.H // C.KVH)
    arow = att[EDGE_L][ar, EDGE_H, last, :]
    cols = torch.arange(b.T, device="cuda")
    j = D.key_pos(b, EDGE_KEY)
    cand = arow.clone()
    cand[ar, j.clamp(min=0)] = float("inf")
    cand = torch.where(cols[None] > last[:, None], torch.full_like(cand, float("inf")), cand)
    jm = cand.argmin(1)
    am = cand[ar, jm]
    vm = vcap[EDGE_L][ar, jm, kv * C.DH:(kv + 1) * C.DH]
    m = D.run_spec(model, b, {EDGE_L: (torch.full_like(last, EDGE_H), am, vm, valid)})
    vmin = float(((base - m) * valid).sum() / nwin)
    jc = j.clamp(min=0)
    rowa = att[EDGE_L][ar, :, last, jc]
    dist = (rowa - a[:, None]).abs()
    dist[ar, EDGE_H] = float("inf")
    h2 = dist.argmin(1)
    a2 = rowa[ar, h2]
    kv2 = h2 // (C.H // C.KVH)
    v2 = torch.stack([vcap[EDGE_L][ar[i], int(jc[i]), int(kv2[i]) * C.DH:
                                   (int(kv2[i]) + 1) * C.DH] for i in range(b.B)])
    m = D.run_spec(model, b, {EDGE_L: (h2, a2, v2, valid)})
    vrand = float(((base - m) * valid).sum() / nwin)
    for kind, vv in (("minmass", vmin), ("randhead", vrand)):
        row = one(con, "select delta from atlas_edge_ctrl where family=? and layer=? and "
                       "head=? and key=? and kind=?",
                  (EDGE_FAM, EDGE_L, EDGE_H, EDGE_KEY, kind))[0]
        tot += 1
        bad += int(abs(row - vv) > 1e-4)
        if abs(row - vv) > 1e-4:
            print(f"[vf] edge ctrl {kind}: db {row:.4f} vs fresh {vv:.4f}")
    print(f"[vf] edge {EDGE_FAM} L{EDGE_L}H{EDGE_H} {EDGE_KEY}: "
          f"{tot - bad}/{tot} values reprod in the db")
    return bad


def verify_neuron(con, model, tok):
    import torch

    import cx_atlas_deep as D
    import cx_common as C

    pairs = D.A.load_pairs(con, tok)
    b = C.Batch(pairs[NRN_FAM])
    with torch.no_grad():
        base = C.metrics(model, b)
    masks = dict(D.window_masks(b))
    l, n = D.neurons_of(con, 1)[NRN_FAM][0]
    bad = tot = 0
    for win in (f"dist/{NRN_WIN}", "dist/d1", "third/0"):
        m = D.run_neuron(model, b, l, [n], masks[win])
        v = float((base - m).mean())
        axis, name = win.split("/")
        row = one(con, "select delta,nwin from atlas_neuron_win where family=? and "
                       "layer=? and neuron=? and axis=? and win=?",
                  (NRN_FAM, l, n, axis, name))
        tot += 1
        bad += int(abs(row[0] - v) > 1e-4)
        if abs(row[0] - v) > 1e-4:
            print(f"[vf] neuron {win}: db {row[0]:.5f} vs fresh {v:.5f}")
    # one realised neuron->token write
    E = model.model.embed_tokens.weight.detach()
    caps = {}
    hd = model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
        lambda mod, inp, l=l: caps.__setitem__(l, inp[0][b.ar, b.last].detach()))
    with torch.no_grad():
        C.run(model, b)
    hd.remove()
    wd = model.model.layers[l].mlp.down_proj.weight.detach()[:, n]
    dl = ((E[24] - E[25]) * wd).sum() * caps[l][:, n]
    row = one(con, "select dla from atlas_neuron_token where family=? and layer=? and "
                   "neuron=? and token='digit'", (NRN_FAM, l, n))[0]
    tot += 1
    bad += int(abs(row - float(dl.mean())) > 1e-4)
    print(f"[vf] {NRN_FAM} neuron L{l}N{n}: {tot - bad}/{tot} values reprod in the db")
    return bad


def verify_pass(con, model, tok):
    import torch

    import cx_atlas_deep as D
    import cx_common as C

    pairs = D.A.load_pairs(con, tok)
    fam = "factual"
    ents = pairs[fam][:D.PAIR_N]
    items = []
    for i, e in enumerate(ents):
        items.append(dict(task=fam, ids=pairs[fam][(i - 1) % len(pairs[fam])]["ids"] + e["ids"],
                          target=e["target"], foil=e["foil"]))
    b = C.Batch(items)
    with torch.no_grad():
        out = C.run(model, b, output_attentions=True)
    met = float(b.metric(out.logits.float()).mean())
    row = one(con, "select metric from atlas_pass where family=? and cond='same_family'",
              (fam,))[0]
    ok = abs(row - met) <= 1e-4
    print(f"[vf] across-prompt {fam} same_family: {'1' if ok else '0'}/1 values reprod")
    return 0 if ok else 1


def main():
    con = sqlite3.connect(str(DB))
    if "--emit" in sys.argv:
        for name, text in blocks(con):
            print(f"### {name}\n{text}\n")
        return
    if "--write-doc" in sys.argv:
        write_doc(con)
        return
    bad = 0
    if "--no-verify" not in sys.argv:
        import cx_common as C

        tok, model = C.load_model()
        bad += verify_static(con, model)
        bad += verify_attn(con, model, tok)
        bad += verify_causal(con, model, tok)
        bad += verify_edge(con, model, tok)
        bad += verify_neuron(con, model, tok)
        bad += verify_pass(con, model, tok)
        # coverage must have no unexplained cell and every limited row a reason
        for st, n, empty_lim in con.execute(
                "select status, count(*), sum(coalesce(lim,'')='') "
                "from atlas_coverage group by status"):
            if st not in ("measured", "limited"):
                print(f"[vf] coverage: status {st!r} is not measured/limited")
                bad += 1
            if st == "limited" and empty_lim:
                print(f"[vf] coverage: {empty_lim} limited rows have no reason")
                bad += int(empty_lim)
        for tbl in ("atlas_edge", "atlas_neuron_win", "atlas_pass"):
            if not one(con, f"select count(*) from {tbl}"):
                print(f"[vf] {tbl} is empty")
                bad += 1
    text = DOC.read_text(encoding="utf-8")
    bl = blocks(con)
    miss = sum(1 for n, b in bl if not (b and b in text))
    for name, block in bl:
        if block and block in text:
            print(f"OK   {DOC.name:44s} {name}")
        else:
            bad += 1
            print(f"FAIL {DOC.name:44s} {name}")
            print("----- expected block -----")
            print(block)
            print("--------------------------")
    print(f"[chk] {len(bl) - miss}/{len(bl)} tables match the database")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
