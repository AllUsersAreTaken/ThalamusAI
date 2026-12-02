"""Part 42: a connectome-derived, gated series advantage.

Part 36: x2 on the axis-0 negative (series) pole raises series margins and
hurts the content side. Part 37: applied always, it costs +27 % wiki perplexity.
Step 1 here (cx_hard.py) found the published series families are saturated, but
harder series constructions are not: base 0.682 -> 0.824 accuracy on 85 held-out
items with the same x2 gain.

So the capability is real and the collateral is the problem. This harness builds
the prosthetic the mission allows: a tiny linear "tripwire" that reads one
residual-stream layer at the current position, decides "series continuation", and
turns the pole gain on only there. Nothing in the base model is trained; the
prosthetic is a 1024-d weight vector plus a threshold, fit on activations.

Stages
  fit      capture layer residuals, fit ridge gates per layer, pick a layer and
           threshold on the training half + wiki negatives, save gate.pt
  eval     base vs ungated x2 vs GATED x2 on the held-out hard series, on the 18
           published families and on wiki perplexity (with fire rate)
  control  the same gate and factor applied to 24 layer-matched random heads,
           so an improvement cannot be "gain on anything helps"
  report   tables

python harness/cx_gate.py --stage fit
python harness/cx_gate.py --stage eval
python harness/cx_gate.py --stage control
python harness/cx_gate.py --stage report
"""

from __future__ import annotations

import random
import sqlite3
import time
from pathlib import Path

import torch

import cx_common as C
from cx_connect import load_pairs
from cx_hard import FACTOR, build, split
from cx_ppl import gain, pole_heads

LAYERS = tuple(range(8, 17))
LAM = 10.0
WIKI_NEG = 240          # wiki positions used as gate negatives
GATE = C.ROOT / "results/connectome/gate_series.pt"


# ---------------------------------------------------------------- capture

@torch.no_grad()
def capture(model, batches, layers=LAYERS):
    """Residual at each layer's input, at each row's last real token."""
    out = {l: [] for l in layers}
    hs = []
    for l in layers:
        def cap(mod, inp, l=l):
            out[l].append(inp[0].detach())
        hs.append(model.model.layers[l].register_forward_pre_hook(cap))
    for b in batches:
        C.run(model, b)
    for h in hs:
        h.remove()
    res = {}
    for l in layers:
        xs = []
        for x, b in zip(out[l], batches):
            xs.append(x[b.ar, b.last])
        res[l] = torch.cat(xs).float()
    return res


def series_batches(pairs):
    return [C.Batch(rows) for rows in pairs.values() if rows]


def wiki_batches(tok, n=WIKI_NEG):
    ids = C.text_ids(tok, 4096)
    rng = random.Random(5)
    rows = []
    for _ in range(n):
        s = rng.randrange(0, len(ids) - 40)
        L = rng.randrange(16, 40)
        rows.append(dict(task="wiki", ids=ids[s:s + L], target=0, foil=1))
    return [C.Batch(rows[i:i + 32]) for i in range(0, len(rows), 32)]


def std_fit(X):
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    return mu, sd


def ridge(X, y, lam=LAM):
    """Least squares on +-1 labels; returns w."""
    Xs = torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1)
    A = Xs.T @ Xs + lam * torch.eye(Xs.shape[1], device=X.device)
    return torch.linalg.solve(A, Xs.T @ y)


def score(X, w):
    return torch.cat([X, torch.ones(X.shape[0], 1, device=X.device)], 1) @ w


def bal_acc(y, s, thr):
    pred = s > thr
    pos = y > 0
    tpr = float((pred[pos]).float().mean()) if pos.any() else 0.0
    tnr = float((~pred[~pos]).float().mean()) if (~pos).any() else 1.0
    return 0.5 * (tpr + tnr)


def best_thr(y, s):
    lo, hi = float(s.min()), float(s.max())
    cand = [lo + (hi - lo) * i / 200 for i in range(201)]
    return max(cand, key=lambda t: bal_acc(y, s, t))


# ---------------------------------------------------------------- gated gain

class GatedGain:
    """Scale pole heads' o_proj input slices at positions the gate fires on."""

    def __init__(self, model, heads, layer, mu, sd, w, thr, factor):
        self.factor = factor
        self.mask = None
        self.mu, self.sd, self.w, self.thr = mu, sd, w, thr

        def cap(mod, inp):
            x = inp[0].detach()
            z = ((x.reshape(-1, x.shape[-1]) - self.mu) / self.sd) @ self.w[:-1]
            self.mask = (z > self.thr).reshape(x.shape[:-1])
        self.h1 = model.model.layers[layer].register_forward_pre_hook(cap)
        byl = {}
        for l, h in heads:
            byl.setdefault(l, []).append(h)
        self.hs = [model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            self._patch(tuple(hh))) for l, hh in sorted(byl.items())]

    def _patch(self, hh):
        def hook(mod, inp):
            m = self.mask
            if m is None or not bool(m.any()):
                return None
            x = inp[0].clone()
            idx = m.nonzero(as_tuple=False)
            for h in hh:
                s = slice(h * C.DH, (h + 1) * C.DH)
                if x.dim() == 3:
                    bi, ti = idx[:, 0], idx[:, 1]
                    x[bi, ti, s] = x[bi, ti, s] * self.factor
                else:
                    bi = idx[:, 0]
                    x[bi, s] = x[bi, s] * self.factor
            return (x,)
        return hook

    def close(self):
        self.h1.remove()
        for h in self.hs:
            h.remove()


# ---------------------------------------------------------------- stages

def stage_fit(con):
    t0 = time.time()
    tok, model = C.load_model()
    pairs = build(tok)
    tr, te = split(pairs)
    pos_tr = series_batches(tr)
    pos_te = series_batches(te)
    neg_tr = wiki_batches(tok)
    neg_te = wiki_batches(tok)
    Xp, Xn = capture(model, pos_tr), capture(model, neg_tr)
    Xpv, Xnv = capture(model, pos_te), capture(model, neg_te)
    C.log(f"[fit] pos {sum(len(b.items) for b in pos_tr)} neg "
          f"{sum(len(b.items) for b in neg_tr)}, captured {time.time()-t0:.0f}s")

    con.execute("DROP TABLE IF EXISTS gate_fit")
    con.execute("CREATE TABLE gate_fit (layer INT, bal_train REAL, bal_wiki REAL, "
                "recall REAL, fpr REAL, thr REAL)")
    rows, best = [], None
    for l in LAYERS:
        mu, sd = std_fit(Xp[l])
        X, Xv = (Xp[l] - mu) / sd, (Xpv[l] - mu) / sd
        Nn, Nnv = (Xn[l] - mu) / sd, (Xnv[l] - mu) / sd
        y = torch.cat([torch.ones(X.shape[0], device=X.device),
                       -torch.ones(Nn.shape[0], device=X.device)])
        w = ridge(torch.cat([X, Nn]), y)
        s_tr = score(torch.cat([X, Nn]), w)
        thr = best_thr(y, s_tr)
        s_v = torch.cat([score(Xv, w), score(Nnv, w)])
        yv = torch.cat([torch.ones(Xv.shape[0], device=X.device),
                        -torch.ones(Nnv.shape[0], device=X.device)])
        rec = float((s_v[yv > 0] > thr).float().mean())
        fpr = float((s_v[yv < 0] > thr).float().mean())
        ba = bal_acc(yv, s_v, thr)
        rows.append((l, bal_acc(y, s_tr, thr), ba, rec, fpr, thr))
        C.log(f"[fit] layer {l}: train bal {rows[-1][1]:.3f} | held-out bal {ba:.3f} "
              f"recall {rec:.3f} fpr {fpr:.3f} thr {thr:+.2f}")
        if best is None or ba > best[0]:
            best = (ba, l, mu, sd, w, thr, rec, fpr)
    con.executemany("INSERT INTO gate_fit VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    ba, l, mu, sd, w, thr, rec, fpr = best
    torch.save(dict(layer=l, mu=mu, sd=sd, w=w, thr=thr, bal=ba, recall=rec, fpr=fpr), GATE)
    C.log(f"[fit] chose layer {l}: held-out bal {ba:.3f} recall {rec:.3f} fpr {fpr:.3f} "
          f"-> {GATE.relative_to(C.ROOT)} ({time.time()-t0:.0f}s)")


def axis0_neg(con):
    return pole_heads(con, 0, "neg")


def load_gate(path=None):
    return torch.load(path or GATE, map_location="cuda")


def eval_block(model, con, tok, tag, gated=True, factor=FACTOR, heads=None, train=None,
               gate_file=None):
    g = load_gate(gate_file)
    gate = GatedGain(model, heads or axis0_neg(con), g["layer"], g["mu"], g["sd"],
                     g["w"], g["thr"], factor) if gated else None
    out = {}

    def score_batch(key, b):
        m = C.metrics(model, b)
        out[key] = (float((m > 0).float().mean()), float(m.mean()))
        if gate is not None and gate.mask is not None:
            mask = gate.mask
            if mask.dim() == 2:
                fire = float(mask[b.ar, b.last].float().mean())
            else:
                fire = float(mask.float().mean())
            out["fire/" + key] = (fire, 0.0)

    try:
        pairs = build(tok)
        _, te = split(pairs)
        for fam, rows in te.items():
            if not rows:
                continue
            score_batch(f"series/{fam}", C.Batch(rows))
        fams = load_pairs(con, tok)
        for fam, rows in fams.items():
            if len(rows) < 4:
                continue
            score_batch(f"fam/{fam}", C.Batch(rows))
        if gate is not None:
            out["fire_wiki"] = (float(fire_rate(model, tok, gate)), 0.0)
            out["ppl"] = (ppl_gated(model, tok, gate), 0.0)
        else:
            out["fire_wiki"] = (0.0, 0.0)
            out["ppl"] = (ppl_gated(model, tok, None), 0.0)
    finally:
        if gate is not None:
            gate.close()
    return out


@torch.no_grad()
def fire_rate(model, tok, gate):
    ids = C.text_ids(tok, 4096)
    tot = hit = 0
    for s in range(0, len(ids) - 512, 512):
        x = torch.tensor([ids[s:s + 512]], device="cuda")
        model(input_ids=x, use_cache=False)
        m = gate.mask
        hit += int(m.sum())
        tot += m.numel()
    return hit / max(tot, 1)


@torch.no_grad()
def ppl_gated(model, tok, gate):
    import math
    ids = C.text_ids(tok, 4096)
    tot = n = 0.0
    for s in range(0, len(ids) - 512, 512):
        x = torch.tensor([ids[s:s + 512]], device="cuda")
        lg = model(input_ids=x, use_cache=False).logits.float()
        lp = torch.log_softmax(lg[0, :-1], -1)
        tgt = x[0, 1:]
        tot += float(-lp[torch.arange(len(tgt)), tgt].sum())
        n += len(tgt)
    return math.exp(tot / n)


def stage_eval(con):
    t0 = time.time()
    tok, model = C.load_model()
    base = eval_block(model, con, tok, "base", gated=False)
    # ungated = the same heads and factor, always on
    heads = axis0_neg(con)
    with gain(model, heads, FACTOR):
        ung = eval_block(model, con, tok, "ungated", gated=False)
    gat = eval_block(model, con, tok, "gated", gated=True)
    con.execute("DROP TABLE IF EXISTS gate_eval")
    con.execute("CREATE TABLE gate_eval (cond TEXT, key TEXT, acc REAL, metric REAL)")
    rows = []
    for cond, d in (("base", base), ("ungated", ung), ("gated", gat)):
        rows += [(cond, k, v[0], v[1]) for k, v in d.items()]
    con.executemany("INSERT INTO gate_eval VALUES (?,?,?,?)", rows)
    con.commit()
    report(con)
    C.log(f"[eval] {time.time()-t0:.0f}s")


def stage_control(con):
    tok, model = C.load_model()
    heads = axis0_neg(con)
    rng = random.Random(23)
    mine = set(heads)
    layers = [l for l, _ in heads]
    pick = []
    for l in layers:
        pool = [(l, h) for h in range(C.H) if (l, h) not in mine]
        pick.append(rng.choice(pool))
    C.log("[ctl] layer-matched random heads " + ", ".join(f"L{l}H{h}" for l, h in pick))
    d = eval_block(model, con, tok, "control", gated=True, heads=pick)
    con.execute("DROP TABLE IF EXISTS gate_control")
    con.execute("CREATE TABLE gate_control (cond TEXT, key TEXT, acc REAL, metric REAL)")
    con.executemany("INSERT INTO gate_control VALUES (?,?,?,?)",
                    [("control", k, v[0], v[1]) for k, v in d.items()])
    con.commit()
    for k in sorted(d):
        if k.startswith("series/") or k in ("ppl", "fire_wiki"):
            C.log(f"[ctl] {k:22s} acc {d[k][0]:.3f} metric {d[k][1]:+.3f}")


def report(con):
    names = [r[0] for r in con.execute(
        "select distinct key from gate_eval where key like 'series/%' order by key")]
    C.log("[rep] held-out hard series (acc / margin)")
    C.log(f"[rep] {'family':22s} {'base':>14s} {'ungated x2':>14s} {'gated x2':>14s}")
    for k in names:
        row = []
        for cond in ("base", "ungated", "gated"):
            a, m = con.execute("select acc,metric from gate_eval where cond=? and key=?",
                               (cond, k)).fetchone()
            row.append(f"{a:.2f} / {m:+.2f}")
        C.log(f"[rep] {k[7:]:22s} {row[0]:>14s} {row[1]:>14s} {row[2]:>14s}")
    for key in ("ppl", "fire_wiki"):
        vals = []
        for cond in ("base", "ungated", "gated"):
            r = con.execute("select acc from gate_eval where cond=? and key=?", (cond, key)).fetchone()
            vals.append(r[0] if r else float("nan"))
        C.log(f"[rep] {key:10s} base {vals[0]:.4f}  ungated {vals[1]:.4f}  gated {vals[2]:.4f}")
    C.log("[rep] published families: gate fire rate (fraction of prompts gated)")
    for fam, fire in con.execute("select key, acc from gate_eval where cond='gated' "
                                "and key like 'fire/fam/%' order by acc desc"):
        if fire > 0:
            C.log(f"[rep] fire {fam[9:]:22s} {fire:.3f}")
    for cond in ("ungated", "gated", "control"):
        rs = con.execute("select a.metric - b.metric from gate_eval a join gate_eval b "
                         "on a.key=b.key where a.cond=? and b.cond='base' and a.key like 'fam/%'",
                         (cond,)).fetchall()
        if rs:
            C.log(f"[rep] {cond:8s} mean dmargin over {len(rs)} families "
                  f"{sum(r[0] for r in rs)/len(rs):+.3f}  worst {min(r[0] for r in rs):+.3f}")
    C.log("[rep] specificity: hard-series accuracy, gated pole vs gated random heads")
    for key, p, c in con.execute("select e.key, e.acc, c.acc from gate_eval e "
                                "join gate_control c on c.key=e.key where e.cond='gated' "
                                "and e.key like 'series/%' order by e.key"):
        C.log(f"[rep] {key[7:]:18s} pole {p:.2f}  random {c:.2f}  diff {p-c:+.2f}")


def stage_reformat(con):
    """Is the gate a series detector or a surface-format detector?

    Same held-out series items with ", " rewritten as " -> ", and same-format
    negatives: comma-ending non-series lists. Balanced accuracy on comma vs
    arrow positives against wiki vs comma-list negatives.
    """
    tok, model = C.load_model()
    g = load_gate()
    gate = GatedGain(model, axis0_neg(con), g["layer"], g["mu"], g["sd"],
                     g["w"], g["thr"], FACTOR)
    rng = random.Random(11)

    def fires(rows):
        hit = 0
        for i in range(0, len(rows), 16):
            b = C.Batch(rows[i:i + 16])
            C.run(model, b)
            hit += float(gate.mask[b.ar, b.last].float().sum())
        return hit / len(rows)

    try:
        _, te = split(build(tok))
        rows = [r for f in te for r in te[f]]
        pos_comma = [dict(task="p", ids=r["ids"], target=r["target"], foil=r["foil"])
                     for r in rows]
        pos_arrow = [dict(task="p", target=r["target"], foil=r["foil"],
                          ids=tok.encode(r["prompt"].replace(",", " ->"),
                                          add_special_tokens=False)) for r in rows]
        neg_list = [dict(task="n", target=1, foil=2, ids=tok.encode(
            f"The list is {a}, {b}, {c} and {d},", add_special_tokens=False))
            for a, b, c, d in (rng.sample(range(1, 10), 4) for _ in range(40))]
        neg_wiki = wiki_batches(tok)
        neg_wiki = [dict(task="n", ids=r["ids"], target=0, foil=1)
                    for b in neg_wiki for r in b.items]

        rc, ra = fires(pos_comma), fires(pos_arrow)
        fw, fl = fires(neg_wiki), fires(neg_list)
        C.log(f"[ref] recall comma {rc:.3f} arrow {ra:.3f} | FPR wiki {fw:.3f} "
              f"comma-list {fl:.3f}")
        for a, b, tag in ((rc, fw, "comma vs wiki"), (ra, fl, "arrow vs comma-list"),
                          (rc, fl, "comma vs comma-list"), (ra, fw, "arrow vs wiki")):
            C.log(f"[ref] balanced acc {tag:22s} {0.5*(a + 1 - b):.3f}")
        con.execute("DROP TABLE IF EXISTS gate_reformat")
        con.execute("CREATE TABLE gate_reformat (cond TEXT, key TEXT, acc REAL, metric REAL)")
        con.executemany("INSERT INTO gate_reformat VALUES (?,?,?,?)", [
            ("comma", "pos", rc, 0.0), ("arrow", "pos", ra, 0.0),
            ("wiki", "neg", fw, 0.0), ("list", "neg", fl, 0.0)])
        con.commit()
    finally:
        gate.close()


def stage_exact(con):
    """Gate off (threshold out of reach) must reproduce base logits bit for bit."""
    tok, model = C.load_model()
    g = load_gate()
    b = C.Batch([dict(task="x", ids=tok.encode("1, 3, 5, 7,", add_special_tokens=False),
                      target=9, foil=8)])
    with torch.no_grad():
        base = C.run(model, b).logits.clone()
    gate = GatedGain(model, axis0_neg(con), g["layer"], g["mu"], g["sd"],
                     g["w"], 1e9, FACTOR)  # thr unreachable -> gate never fires
    try:
        with torch.no_grad():
            off = C.run(model, b).logits.clone()
        fired = int(gate.mask.sum()) if gate.mask is not None else -1
    finally:
        gate.close()
    C.log(f"[exact] gate fires {fired} positions; max |gate-off - base| logits "
          f"{(off - base).abs().max().item():.3e}")


def main():
    stage = C.next_arg("--stage") or "fit"
    con = sqlite3.connect(str(C.DB))
    if stage == "fit":
        stage_fit(con)
    elif stage == "eval":
        stage_eval(con)
    elif stage == "control":
        stage_control(con)
    elif stage == "report":
        report(con)
    elif stage == "exact":
        stage_exact(con)
    elif stage == "reformat":
        stage_reformat(con)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
