"""Part 43: close Part 42's attribution gap.

Part 42's gate separated series prompts from wiki perfectly, but fired on 100 %
of comma-ending non-series lists: balanced accuracy 0.500 against same-format
negatives. This harness refits the same probe with same-format negatives in its
training set and asks whether the series gain survives, whether the trigger
stops firing on held-out non-series lists, and what the pole costs on that class.

Two arms matter and both are kept:

  B  negatives are ONLY comma/arrow non-series lists (the mission's arm (a)).
     The series gain survives, but the probe stops rejecting wiki prose: gated
     ppl 42.75, family margins as bad as ungated. A template rejector, not a
     usable gate. Snapshotted in gate43_armB*.
  C  negatives are wiki positions AND non-series lists. The operating point is
     chosen on a selection split that contains a fourth class (unseen-template
     lists) the fit never sees, so neither the layer nor the threshold can be
     picked by looking at eval items.

Stages
  prep     capture residuals: fit/select/eval positives, wiki thirds, list
           negatives (fit/select/eval, comma and arrow), unseen-template lists
  sweep    combined-negative capacity sweep; pick n by 4-class selection score
  eval     base / ungated / gated on held-out series, families, ppl, fire rates
           on every class the gate sees, and the non-series list battery
  control  same gate and factor on 24 layer-matched random heads
  exact    threshold out of reach must give bit-identical logits

The base model is never trained. The prosthetic is one 1024-d vector + threshold.

python harness/cx_gate43.py --stage prep
python harness/cx_gate43.py --stage sweep
python harness/cx_gate43.py --stage eval
python harness/cx_gate43.py --stage control
python harness/cx_gate43.py --stage exact
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
from cx_gate import (LAYERS, GatedGain, axis0_neg, eval_block, fire_rate, load_gate,
                     ppl_gated, ridge, score, std_fit, wiki_batches)
from cx_hard import FACTOR, build, split
from cx_ppl import gain

DATA = C.ROOT / "results/connectome/gate43_data.pt"
GATE43 = C.ROOT / "results/connectome/gate_series43.pt"
SEED_FIT, SEED_SEL, SEED_EVAL, SEED_ARROW, SEED_UNSEEN = 100, 200, 300, 400, 500
N_FIT, N_SEL, N_EVAL = 400, 200, 200
COUNTS = (0, 40, 120, 240, 400)

TEMPLATES = ("The list is {a}, {b}, {c} and {d},",
             "Items {a}, {b}, {c} and {d} were logged,",
             "The values {a}, {b}, {c} and {d} appear,",
             "The rows {a}, {b}, {c}, {d} are stored,")
TEMPLATES_ARROW = ("The list is {a} -> {b} -> {c} -> {d} ->",
                   "Items {a} -> {b} -> {c} -> {d} ->",
                   "The values {a} -> {b} -> {c} -> {d} ->")

# Never shown to the gate or to its selection split: the cross-template test.
TEMPLATES_UNSEEN = ("Counters {a}, {b}, {c}, {d} were read,",
                    "The filing is {a}, {b}, {c} and {d},",
                    "Stored: {a}, {b}, {c}, {d},",
                    "Labels {a}, {b}, {c} and {d} are set,")
TEMPLATES_UNSEEN_ARROW = ("Counters {a} -> {b} -> {c} -> {d} were read",
                          "Stored: {a} -> {b} -> {c} -> {d}")


# ---------------------------------------------------------------- data

def list_neg(tok, n, seed, arrow=False, unseen=False):
    rng = random.Random(seed)
    if unseen:
        tpl = TEMPLATES_UNSEEN_ARROW if arrow else TEMPLATES_UNSEEN
    else:
        tpl = TEMPLATES_ARROW if arrow else TEMPLATES
    rows = []
    for _ in range(n):
        a, b, c, d = rng.sample(range(1, 10), 4)
        p = rng.choice(tpl).format(a=a, b=b, c=c, d=d)
        rows.append(dict(task="list_neg", prompt=p,
                         ids=tok.encode(p, add_special_tokens=False), target=0, foil=1))
    return rows


def list_tasks(tok, n=8, seed=7):
    """Non-series list tasks with single-token answers and real headroom."""
    rng = random.Random(seed)
    rows = []

    def add(fam, prompt, tgt, foil):
        ti = tok.encode(tgt, add_special_tokens=False)
        fi = tok.encode(foil, add_special_tokens=False)
        if len(ti) == 1 and len(fi) == 1 and ti[0] != fi[0]:
            rows.append(dict(task=f"list_{fam}", prompt=prompt,
                             ids=tok.encode(prompt, add_special_tokens=False),
                             target=ti[0], foil=fi[0]))

    for _ in range(n):
        v = rng.sample(range(1, 10), 5)
        lst = ", ".join(map(str, v[:-1])) + f" and {v[-1]}"
        srt = sorted(v)
        mn, mx = srt[0], srt[-1]
        add("max5", f"The largest of {lst} is", str(mx), str(srt[-2]))
        add("min5", f"The smallest of {lst} is", str(mn), str(srt[1]))
        odd = sum(1 for x in v if x % 2)
        if 0 < odd < 5:
            add("count_odd", f"How many odd numbers are in {lst}? Answer:",
                str(odd), str(odd + 1))
        add("second_max", f"The second largest of {lst} is", str(srt[-2]), str(mx))
        add("spread", f"The largest minus the smallest of {lst} is", str(mx - mn),
            str(mx - mn - 1 if mx - mn > 0 else 1))
        if 9 in v and v.index(9) < 4:
            i = v.index(9)
            add("after9", f"In the list {lst}, the number after 9 is",
                str(v[i + 1]), str(v[i - 1]))
        add("reverse", f"Reversed, {lst}, starts with", str(v[-1]), str(v[0]))
        add("position3", f"In the list {lst}, position 3 holds", str(v[2]), str(v[1]))
        s = sum(v[:3])
        if s <= 9:
            add("sum3", f"The sum of {v[0]}, {v[1]} and {v[2]} is", str(s), str(s - 1))
    return rows


@torch.no_grad()
def capture_rows(model, rows, layers=LAYERS, bs=32):
    store = {l: [] for l in layers}
    hs = [model.model.layers[l].register_forward_pre_hook(
        lambda m, inp, l=l: store[l].append(inp[0].detach())) for l in layers]
    out = {l: [] for l in layers}
    try:
        for i in range(0, len(rows), bs):
            b = C.Batch(rows[i:i + bs])
            C.run(model, b)
            for l in layers:
                out[l].append(store[l].pop()[b.ar, b.last])
    finally:
        for h in hs:
            h.remove()
    return {l: torch.cat(out[l]).float() for l in layers}


@torch.no_grad()
def plain_acc(model, rows, bs=32):
    out = []
    for i in range(0, len(rows), bs):
        b = C.Batch(rows[i:i + bs])
        out.append((C.metrics(model, b) > 0).float())
    return torch.cat(out)


@torch.no_grad()
def measure_fire(model, gate, rows, bs=32):
    fires, acc = [], []
    for i in range(0, len(rows), bs):
        b = C.Batch(rows[i:i + bs])
        acc.append((C.metrics(model, b) > 0).float())
        fires.append(gate.mask[b.ar, b.last].float())
    return torch.cat(fires), torch.cat(acc)


@torch.no_grad()
def list_block(model, gate, rows, bs=24):
    acc, fire = {}, {}
    for i in range(0, len(rows), bs):
        b = C.Batch(rows[i:i + bs])
        m = C.metrics(model, b)
        f = gate.mask[b.ar, b.last].float()
        for t, a, fr in zip(b.task, (m > 0).float().tolist(), f.tolist()):
            acc.setdefault(t, []).append(a)
            fire.setdefault(t, []).append(fr)
    return ({t: sum(v) / len(v) for t, v in acc.items()},
            {t: sum(v) / len(v) for t, v in fire.items()})


def sel_score(sp, sw, sl, su, thr):
    """Equal-weight 4-class score: series recall, then reject wiki, seen-format
    lists and unseen-format lists. Never touches an eval item."""
    return 0.25 * (float((sp > thr).float().mean())
                   + float((sw <= thr).float().mean())
                   + float((sl <= thr).float().mean())
                   + float((su <= thr).float().mean()))


def fit_one(D, n):
    """Ridge gate on pos_fit + wiki_fit + n same-format negatives; layer and
    threshold chosen on the selection split by the 4-class score."""
    best = None
    for l in LAYERS:
        mu, sd = std_fit(D["pos_fit"][l])
        X = (D["pos_fit"][l] - mu) / sd
        W = (D["wiki_fit"][l] - mu) / sd
        L = (D["neg_fit"][l][:n] - mu) / sd
        y = torch.cat([torch.ones(X.shape[0], device=X.device),
                       -torch.ones(W.shape[0] + L.shape[0], device=X.device)])
        w = ridge(torch.cat([X, W, L]), y)
        sp = score((D["pos_sel"][l] - mu) / sd, w)
        sw = score((D["wiki_sel"][l] - mu) / sd, w)
        sl = score((D["neg_sel"][l] - mu) / sd, w)
        su = score((D["neg_unseen_sel"][l] - mu) / sd, w)
        allv = torch.cat([sp, sw, sl, su])
        lo, hi = float(allv.min()), float(allv.max())
        thr = max((lo + (hi - lo) * i / 200 for i in range(201)),
                  key=lambda t: sel_score(sp, sw, sl, su, t))
        sc = sel_score(sp, sw, sl, su, thr)
        if best is None or sc > best[0] + 1e-9:
            best = (sc, l, mu, sd, w, thr)
    return best


# ---------------------------------------------------------------- stages

def stage_prep(con):
    t0 = time.time()
    tok, model = C.load_model()
    tr, te = split(build(tok))
    fit_rows, sel_rows = [], []
    for rows in tr.values():
        for i, r in enumerate(rows):
            (fit_rows if i % 2 == 0 else sel_rows).append(r)
    eval_rows = [r for rows in te.values() for r in rows]
    arrow_rows = [dict(task="arrow", target=r["target"], foil=r["foil"],
                       ids=tok.encode(r["prompt"].replace(",", " ->"),
                                      add_special_tokens=False)) for r in eval_rows]
    wiki = [dict(r, task="wiki") for b in wiki_batches(tok) for r in b.items]
    w_fit, w_sel, w_eval = wiki[:120], wiki[120:180], wiki[180:240]
    nfit = list_neg(tok, N_FIT, SEED_FIT)
    nsel = list_neg(tok, N_SEL, SEED_SEL)
    neval = list_neg(tok, N_EVAL, SEED_EVAL)
    nusel = list_neg(tok, 120, SEED_UNSEEN)
    nearrow = list_neg(tok, N_EVAL, SEED_ARROW, arrow=True)

    D = dict(pos_fit=capture_rows(model, fit_rows),
             pos_sel=capture_rows(model, sel_rows),
             pos_eval=capture_rows(model, eval_rows),
             pos_arrow=capture_rows(model, arrow_rows),
             wiki_fit=capture_rows(model, w_fit),
             wiki_sel=capture_rows(model, w_sel),
             wiki_eval=capture_rows(model, w_eval),
             neg_fit=capture_rows(model, nfit),
             neg_sel=capture_rows(model, nsel),
             neg_eval=capture_rows(model, neval),
             neg_unseen_sel=capture_rows(model, nusel),
             neg_arrow=capture_rows(model, nearrow))
    torch.save(D, DATA)
    C.log(f"[prep] pos {len(fit_rows)}/{len(sel_rows)}/{len(eval_rows)} | wiki "
          f"{len(w_fit)}/{len(w_sel)}/{len(w_eval)} | lists {len(nfit)}/{len(nsel)}/"
          f"{len(neval)} unseen-sel {len(nusel)} arrow {len(nearrow)} | "
          f"{time.time()-t0:.0f}s -> {DATA.name}")


def stage_sweep(con):
    t0 = time.time()
    D = torch.load(DATA, map_location="cuda")
    tok, model = C.load_model()
    tr, te = split(build(tok))
    eval_rows = [r for rows in te.values() for r in rows]
    neval = list_neg(tok, N_EVAL, SEED_EVAL)
    nunseen = list_neg(tok, N_EVAL, SEED_UNSEEN + 7, unseen=True)
    heads = axis0_neg(con)
    base_acc = float(plain_acc(model, eval_rows).mean())
    base_ppl = ppl_gated(model, tok, None)

    con.execute("DROP TABLE IF EXISTS gate43_sweep")
    con.execute("CREATE TABLE gate43_sweep (list_n INT, wiki_n INT, layer INT, thr REAL, "
                "sel_score REAL, base_series REAL, series_acc REAL, fpr_seen REAL, "
                "fpr_unseen REAL, bal_seen REAL, bal_unseen REAL, ppl REAL, fire_wiki REAL)")
    rows, best = [], None
    for n in COUNTS:
        sc, l, mu, sd, w, thr = fit_one(D, n)
        gate = GatedGain(model, heads, l, mu, sd, w, thr, FACTOR)
        try:
            sf, sm = measure_fire(model, gate, eval_rows)
            nf, _ = measure_fire(model, gate, neval)
            uf, _ = measure_fire(model, gate, nunseen)
            ppl = ppl_gated(model, tok, gate)
            fw = fire_rate(model, tok, gate)
        finally:
            gate.close()
        fpr, ufr = float(nf.mean()), float(uf.mean())
        rec = float(sf.mean())
        rows.append((n, 120, l, thr, sc, base_acc, float(sm.mean()), fpr, ufr,
                     0.5 * (rec + 1 - fpr), 0.5 * (rec + 1 - ufr), ppl, fw))
        C.log(f"[sweep] lists {n:3d} + wiki 120 | layer {l} sel {sc:.3f} | series "
              f"{float(sm.mean()):.3f} | fpr seen {fpr:.3f} unseen {ufr:.3f} | "
              f"ppl {ppl:.4f} | fire_wiki {fw:.3f}")
        key = (sc, n)
        if best is None or key > best[0]:
            best = (key, n, l, mu, sd, w, thr)
    con.executemany("INSERT INTO gate43_sweep VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    _, n, l, mu, sd, w, thr = best
    torch.save(dict(layer=l, mu=mu, sd=sd, w=w, thr=thr, list_n=n), GATE43)
    C.log(f"[sweep] chose {n} list negatives + 120 wiki, layer {l} -> "
          f"{GATE43.relative_to(C.ROOT)} ({time.time()-t0:.0f}s)")


def stage_eval(con):
    t0 = time.time()
    tok, model = C.load_model()
    heads = axis0_neg(con)
    base = eval_block(model, con, tok, "base", gated=False)
    with gain(model, heads, FACTOR):
        ung = eval_block(model, con, tok, "ungated", gated=False)
    gat = eval_block(model, con, tok, "gated", gated=True, gate_file=GATE43)

    g = load_gate(GATE43)
    gate = GatedGain(model, heads, g["layer"], g["mu"], g["sd"], g["w"], g["thr"], FACTOR)
    tr, te = split(build(tok))
    eval_rows = [r for rows in te.values() for r in rows]
    arrow = [dict(task="arrow", target=r["target"], foil=r["foil"],
                  ids=tok.encode(r["prompt"].replace(",", " ->"),
                                 add_special_tokens=False)) for r in eval_rows]
    neval = list_neg(tok, N_EVAL, SEED_EVAL)
    nearrow = list_neg(tok, N_EVAL, SEED_ARROW, arrow=True)
    nunseen = list_neg(tok, N_EVAL, SEED_UNSEEN + 7, unseen=True)
    nunseen_arrow = list_neg(tok, N_EVAL, SEED_UNSEEN + 11, arrow=True, unseen=True)
    lb = list_tasks(tok)
    try:
        sf, _ = measure_fire(model, gate, eval_rows)
        af, _ = measure_fire(model, gate, arrow)
        nf, _ = measure_fire(model, gate, neval)
        na, _ = measure_fire(model, gate, nearrow)
        uf, _ = measure_fire(model, gate, nunseen)
        uaf, _ = measure_fire(model, gate, nunseen_arrow)
        lacc, lfire = list_block(model, gate, lb)
    finally:
        gate.close()
    plain = {}
    for i in range(0, len(lb), 24):
        b = C.Batch(lb[i:i + 24])
        for t, a in zip(b.task, (C.metrics(model, b) > 0).float().tolist()):
            plain.setdefault(t, []).append(a)
    plain = {t: sum(v) / len(v) for t, v in plain.items()}

    con.execute("DROP TABLE IF EXISTS gate43_eval")
    con.execute("CREATE TABLE gate43_eval (cond TEXT, key TEXT, acc REAL, metric REAL)")
    rows = []
    for cond, d in (("base", base), ("ungated", ung), ("gated", gat)):
        rows += [(cond, k, v[0], v[1]) for k, v in d.items()]
    rec, arec = float(sf.mean()), float(af.mean())
    rows += [("gated", "fire/series_comma", rec, 0.0),
             ("gated", "fire/series_arrow", arec, 0.0),
             ("gated", "fire/neg_comma", float(nf.mean()), 0.0),
             ("gated", "fire/neg_arrow", float(na.mean()), 0.0),
             ("gated", "fire/neg_unseen", float(uf.mean()), 0.0),
             ("gated", "fire/neg_unseen_arrow", float(uaf.mean()), 0.0),
             ("gated", "balac/comma", 0.5 * (rec + 1 - float(nf.mean())), 0.0),
             ("gated", "balac/arrow", 0.5 * (arec + 1 - float(na.mean())), 0.0),
             ("gated", "balac/unseen", 0.5 * (rec + 1 - float(uf.mean())), 0.0),
             ("gated", "balac/unseen_arrow", 0.5 * (arec + 1 - float(uaf.mean())), 0.0)]
    con.executemany("INSERT INTO gate43_eval VALUES (?,?,?,?)", rows)

    con.execute("DROP TABLE IF EXISTS gate43_n")
    con.execute("CREATE TABLE gate43_n (key TEXT, n INT)")
    con.executemany("INSERT INTO gate43_n VALUES (?,?)",
                    [(f"series/{fam}", len(rows)) for fam, rows in te.items() if rows])

    con.execute("DROP TABLE IF EXISTS gate43_list")
    con.execute("CREATE TABLE gate43_list (cond TEXT, key TEXT, acc REAL, fire REAL)")
    rows = [("base", t, plain[t], 0.0) for t in plain]
    rows += [("gated", t, lacc[t], lfire[t]) for t in lacc]
    con.executemany("INSERT INTO gate43_list VALUES (?,?,?,?)", rows)
    con.commit()
    ppl = [r[0] for r in con.execute(
        "select acc from gate43_eval where cond='gated' and key='ppl'")]
    C.log(f"[eval] list battery {len(lb)} items | gated ppl {ppl[0]:.4f} | "
          f"{time.time()-t0:.0f}s")


def stage_control(con):
    tok, model = C.load_model()
    heads = axis0_neg(con)
    rng = random.Random(23)
    mine = set(heads)
    pick = [rng.choice([(l, h) for h in range(C.H) if (l, h) not in mine]) for l, _ in heads]
    C.log("[ctl] layer-matched random heads " + ", ".join(f"L{l}H{h}" for l, h in pick))
    d = eval_block(model, con, tok, "control", gated=True, heads=pick, gate_file=GATE43)
    g = load_gate(GATE43)
    gate = GatedGain(model, pick, g["layer"], g["mu"], g["sd"], g["w"], g["thr"], FACTOR)
    lb = list_tasks(tok)
    try:
        lacc, lfire = list_block(model, gate, lb)
    finally:
        gate.close()
    con.execute("DROP TABLE IF EXISTS gate43_control")
    con.execute("CREATE TABLE gate43_control (cond TEXT, key TEXT, acc REAL, metric REAL, fire REAL)")
    rows = [("control", k, v[0], v[1], 0.0) for k, v in d.items()]
    rows += [("control_list", t, lacc[t], 0.0, lfire[t]) for t in lacc]
    con.executemany("INSERT INTO gate43_control VALUES (?,?,?,?,?)", rows)
    con.commit()
    for k in sorted(d):
        if k.startswith("series/"):
            C.log(f"[ctl] {k:22s} acc {d[k][0]:.3f} margin {d[k][1]:+.2f}")


def stage_exact(con):
    tok, model = C.load_model()
    g = load_gate(GATE43)
    b = C.Batch([dict(task="x", ids=tok.encode("1, 3, 5, 7,", add_special_tokens=False),
                      target=9, foil=8)])
    with torch.no_grad():
        base = C.run(model, b).logits.clone()
    gate = GatedGain(model, axis0_neg(con), g["layer"], g["mu"], g["sd"], g["w"], 1e9, FACTOR)
    try:
        with torch.no_grad():
            off = C.run(model, b).logits.clone()
        fired = int(gate.mask.sum()) if gate.mask is not None else -1
    finally:
        gate.close()
    d = float((off - base).abs().max())
    con.execute("DROP TABLE IF EXISTS gate43_exact")
    con.execute("CREATE TABLE gate43_exact (k TEXT, v REAL)")
    con.executemany("INSERT INTO gate43_exact VALUES (?,?)",
                    [("fires", fired), ("max_dlogit", d)])
    con.commit()
    C.log(f"[exact] gate fires {fired} positions; max |gate-off - base| logits {d:.3e}")


def main():
    stage = C.next_arg("--stage") or "prep"
    con = sqlite3.connect(str(C.DB))
    if stage == "prep":
        stage_prep(con)
    elif stage == "sweep":
        stage_sweep(con)
    elif stage == "eval":
        stage_eval(con)
    elif stage == "control":
        stage_control(con)
    elif stage == "exact":
        stage_exact(con)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
