"""Part 28 -- is the truth of the claim linearly present *before* L17 writes it?

Part 27 closed the localization question.  L17 attends to the two operands at
5.6x chance (17.11), its order statistic (mass(first) - mass(second)) predicts
the gold answer at 0.675, and its inverted head (17.13) at 0.315 is the same
fact with the sign flipped.  Removing all 16 L17 attention heads drops the
4-shot comparison cell to 0.620, and the 0.620 floor is the early stack
(L00-16 dead -> exactly 0.500), not rerouting.

What that leaves open is the one thing Part 26's correction put at the centre:

    the verdict exists as a *latent state* at L17-L18, and the logit margin is
    only a noisy scalar read-out of it.

If that is true, then a linear read of the read-position state should recover
truth *above* the best accuracy any single threshold on the margin can reach
(0.780 is the oracle cut in the speaker battery, 0.851 its AUROC).  If the
margin is already the complete read-out, the probe cannot beat the honest cut,
and the claim has to be withdrawn.

Nothing is trained, nothing is patched permanently: the probe is a closed-form
ridge fit on a *held-out* half of the mirrored pairs, and every patch is a
forward-time hook that is removed again.

Stage `read` (default):

  A. Layer profile.  On the 0-shot comparison pool (`e_gt`, base 0.750),
     capture the read-position state entering L16-L19 in one pass, then fit a
     linear probe on the even pairs and test on the odd pairs (and the
     reverse).  Reported against, on the *same* test items:
       base    margin > 0, the model's own read-out
       honest  one threshold fitted on the *train* fold's margins
       oracle  best threshold on the test fold (0.780-style, optimistic)
       ridge   probe with a lambda chosen by inner CV inside the train fold
       lda     hyperparameter-free class-mean difference (a second linear read)
       null    ridge on permuted train labels
     and within-pair accuracy, which is the sharp test: the two members of a
     mirrored pair have the same operands and opposite gold, so a probe that
     only sees *which numbers are present* scores exactly 0.500 there.

  B. Transfer.  Fit on the whole comparison pool at L17/L18 and test
     *without refitting* on the 0-shot equality cell (`e_eq`, base 1.000 in
     Part 27, 0.810 under L17 ablation) and on the 0-shot binding cell
     (`b_true`/`b_false`, base measured here).  And the reverse: fit on
     binding, test on comparison.  A shared truth direction should transfer;
     a task-specific one will not, and that null is reported.

Stage `patch`:

  C. Mirror patch on value binding.  `b_true` and `b_false` for the same
     table and query symbol share a pair and differ only in the claimed
     value, so replacing item i's read-position state with its partner's is
     the mirror patch of Part 26.  Applied to the state entering L16/L17/L18.

  D. Head mirror patch on comparison at 0-shot, for the two order-statistic
     heads (17.01, 17.13) and two matched random heads as controls.

Stage `ablated` refits the same probe on the state captured with all 16 L17
attention heads zeroed at the read position (the 0.620 condition), and prints the
honest split-fold threshold on the ablated margins, which separates a lost verdict
from a shifted one.

  python harness/cx_probe.py --stage read --n 100 --shots 0
  python harness/cx_probe.py --stage read --n 100 --shots 0 --pool hard
  python harness/cx_probe.py --stage ablated --n 100 --shots 4
  python harness/cx_probe.py --stage patch --n 100 --shots 0
"""

from __future__ import annotations

import json
import random
import sqlite3
import time

import numpy as np
import torch

import cx_common as C
import cx_cmp as K
import cx_triage as T

PROBE_LAYERS = (16, 17, 18, 19)
HEAD_LAYER = 17
HARD_GAPS = (1, 2)                   # pool where no threshold can rescue the read-out
HEAD_PAIRS = (1, 13)                 # 17.01 and 17.13: the order-statistic heads
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0)  # ridge, relative to n * trace / D


# ---------------------------------------------------------------- features


@torch.no_grad()
def hard_pool(tok, n, shots, gaps=HARD_GAPS):
    """Mirrored comparison items with an operand gap of 1-2, where the model errs.

    On the 10-99 pool every gap is usually large, so an oracle threshold on the
    margin already reaches 1.000 and a probe cannot be compared with it.  Here
    the two numbers differ by one or two, the same balanced mirrored design and
    the same prompt template, so a probe that beats the model's own ordering has
    information the scalar margin does not carry.
    """
    E = lambda s: tok.encode(s, add_special_tokens=False)
    yes, no = E(" Yes")[0], E(" No")[0]
    pre = E("\n\n".join(T.SHOTS["cmp"][:shots]) + "\n\n") if shots else []
    g = random.Random(23)
    items = []
    for i in range(n):
        gap = g.choice(gaps) * g.choice((-1, 1))
        a = g.randint(10, 99)
        while not 10 <= a + gap <= 99:
            a = g.randint(10, 99)
        b = a + gap
        for x, y in ((a, b), (b, a)):
            text = f"Question: Is {x} larger than {y}?\nAnswer:"
            items.append(dict(cell="e_gt", pair=i, gold=yes if x > y else no,
                              ids=pre + E(text), text=text))
    return items, yes, no


def scan(model, items, yes, no, layers=PROBE_LAYERS, chunk=25, pos0=False):
    """One pass: Yes-No margin per item and the read-position state entering each layer.

    The state entering layer l is the layer's *input* at the item's last real
    token, i.e. exactly the vector whose L17/L18 write Parts 26-27 localized.
    """
    cap = {l: [None] * len(items) for l in layers}
    cap0 = {l: [None] * len(items) for l in layers} if pos0 else None
    box = {}

    def mk(l):
        def h(mod, inp):
            a, b = box["sl"]
            cap[l][a:b] = inp[0][box["ar"], box["last"]].detach()
            if pos0:
                cap0[l][a:b] = inp[0][box["ar"], 0].detach()
        return h

    hs = [model.model.layers[l].register_forward_pre_hook(mk(l)) for l in layers]
    ms = []
    try:
        for i in range(0, len(items), chunk):
            sub = items[i:i + chunk]
            ids, mask, last = K.batched(sub)
            ar = torch.arange(len(sub), device="cuda")
            box.update(sl=(i, i + len(sub)), ar=ar, last=last)
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            ms += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    finally:
        for h in hs:
            h.remove()
    out = {l: torch.stack(cap[l]).float().cpu().numpy() for l in layers}
    if pos0:
        out0 = {l: torch.stack(cap0[l]).float().cpu().numpy() for l in layers}
        return ms, out, out0
    return ms, out


@torch.no_grad()
def head_in(model, items, layer, chunk=25):
    """The concatenated head outputs at the read position: the input of o_proj."""
    out = [None] * len(items)
    box = {}

    def h(mod, inp):
        a, b = box["sl"]
        out[a:b] = inp[0][box["ar"], box["last"]].detach()

    hd = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(h)
    try:
        for i in range(0, len(items), chunk):
            sub = items[i:i + chunk]
            ids, mask, last = K.batched(sub)
            box.update(sl=(i, i + len(sub)), ar=torch.arange(len(sub), device="cuda"), last=last)
            model(input_ids=ids, attention_mask=mask, use_cache=False)
    finally:
        hd.remove()
    return torch.stack(out)


# ---------------------------------------------------------------- probe


def standard(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-6
    return (X - mu) / sd, mu, sd


def ridge(X, s, lam):
    """Closed-form ridge on standardised features; returns (mu, sd, w)."""
    Z, mu, sd = standard(X)
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    return mu, sd, np.linalg.solve(A, Z.T @ s)


def score(X, model, idx=None):
    X = X if idx is None else X[idx]
    Z = (X - model[0]) / model[1]
    return Z @ model[2]


def lda(X, s):
    Z, mu, sd = standard(X)
    return mu, sd, Z[s > 0].mean(0) - Z[s < 0].mean(0)


def pick_lambda(X, s, pairs):
    """Inner CV inside the train fold: half the pairs fit, the other half score."""
    a = pairs[0::2]
    b = pairs[1::2]
    ia = np.array([i for p in a for i in pairs_of(pairs, p)], dtype=np.int64)
    ib = np.array([i for p in b for i in pairs_of(pairs, p)], dtype=np.int64)
    best = (-1.0, ALPHAS[0])
    Z, _, _ = standard(X)
    base = float(np.mean(np.trace(Z.T @ Z) / Z.shape[1]))
    for alpha in ALPHAS:
        hits = 0
        for tr, te in ((ia, ib), (ib, ia)):
            w = ridge(X[tr], s[tr], alpha * base)
            hits += int(((score(X, w, te) > 0) == (s[te] > 0)).sum())
        acc = hits / (len(ia) + len(ib))
        if acc > best[0]:
            best = (acc, alpha)
    return best[1] * base, best


def pairs_of(pairs, p):
    return np.flatnonzero(pairs == p)


def acc(pred, gold):
    return float(np.mean((pred > 0) == (gold > 0)))


def honest_cut(train_ms, train_gold, test_ms, test_gold):
    """Threshold fitted on the train-fold margins, applied to the test fold."""
    ts = sorted(set(train_ms))
    best = (-1.0, 0.0)
    for t in ts:
        a = float(np.mean((np.array(train_ms) > t) == (train_gold > 0)))
        if a > best[0]:
            best = (a, t)
    return float(np.mean((test_ms > best[1]) == (test_gold > 0))), best[1]


def oracle_cut(ms, gold):
    ts = sorted(set(ms))
    best = (-1.0, 0.0)
    for t in ts:
        a = float(np.mean((np.array(ms) > t) == (gold > 0)))
        if a > best[0]:
            best = (a, t)
    return best


# ---------------------------------------------------------------- read


def read_stage(tok, model, n, shots, yes, no, pool="cmp"):
    if pool == "hard":
        items, yes, no = hard_pool(tok, n, shots)
    else:
        items, yes, no = K.pool(tok, n, shots, "e_gt")
    gold = np.array([1.0 if it["gold"] == yes else -1.0 for it in items])
    pairs = np.array([it["pair"] for it in items])
    t0 = time.time()
    ms, cap, cap0 = scan(model, items, yes, no, pos0=True)
    C.log(f"[probe] pool={pool} e_gt s{shots} n={len(items)} in {time.time() - t0:.0f}s "
          f"base acc {acc(np.array(ms), gold):.3f}")
    # Leak control: position 0 cannot see the operands, so a probe there must be 0.5.
    zmu, zsd, zw = ridge(cap0[PROBE_LAYERS[0]], gold, 1.0)
    C.log(f"[probe] control probe at position 0 (L{PROBE_LAYERS[0]}): "
          f"acc {acc(score(cap0[PROBE_LAYERS[0]], (zmu, zsd, zw)), gold):.3f} (expect 0.500)")
    ms_np = np.array(ms)
    pr0, pos = ms_np > 0, gold > 0
    C.log(f"[probe] at thr 0: TP {int((pr0 & pos).sum())} FP {int((pr0 & ~pos).sum())} "
          f"TN {int((~pr0 & ~pos).sum())} FN {int((~pr0 & pos).sum())}")

    # per-layer profile, two folds (even pairs train, odd test, and the reverse)
    folds = [(pairs % 2 == 0, pairs % 2 == 1), (pairs % 2 == 1, pairs % 2 == 0)]
    rows = []
    for l in PROBE_LAYERS:
        X = cap[l]
        res = dict(layer=l)
        accs = {k: [] for k in ("base", "trainbase", "honest", "oracle", "ridge", "lda", "null", "within")}
        res["thr"], res["yesfrac"] = [], []
        for tr, te in folds:
            lam, inner = pick_lambda(X[tr], gold[tr], pairs[tr])
            w = ridge(X[tr], gold[tr], lam)
            wl = lda(X[tr], gold[tr])
            g = random.Random(13 + l)
            wnull = ridge(X[tr], np.array([g.choice((-1.0, 1.0)) for _ in range(int(tr.sum()))]), lam)
            pr = score(X, w, te)
            accs["ridge"].append(acc(pr, gold[te]))
            accs["lda"].append(acc(score(X, wl, te), gold[te]))
            accs["null"].append(acc(score(X, wnull, te), gold[te]))
            accs["base"].append(acc(ms_np[te], gold[te]))
            accs["trainbase"].append(acc(ms_np[tr], gold[tr]))
            hacc, thr = honest_cut(ms_np[tr], gold[tr], ms_np[te], gold[te])
            accs["honest"].append(hacc)
            res["thr"].append(round(thr, 2))
            res["yesfrac"].append(round(float(np.mean(ms_np[te] > thr)), 3))
            oacc, othr = oracle_cut(list(ms_np[te]), gold[te])
            accs["oracle"].append(oacc)
            # within-pair: both members of each mirrored pair in the test fold
            hit = tot = 0
            for p in np.unique(pairs[te]):
                ix = np.flatnonzero((pairs == p))
                if len(ix) != 2:
                    continue
                hit += int(((pr[np.isin(np.flatnonzero(te), ix)] > 0)
                            == (gold[ix] > 0)).sum())
                tot += 2
            accs["within"].append(hit / tot if tot else float("nan"))
            if l == PROBE_LAYERS[0] and tr[0]:
                res["lambda"] = round(lam, 4)
                res["inner"] = round(inner[0], 3)
                res["theta"] = round(thr, 3)
        for k, v in accs.items():
            res[k] = round(float(np.mean(v)), 3)
        res["p_ridge"] = T.binom_p(int(round(res["ridge"] * len(items))), len(items))
        res["p_within"] = T.binom_p(int(round(res["within"] * len(items))), len(items))
        rows.append(res)
        C.log(f"[probe] L{l:02d} base {res['base']:.3f} (train-fold {res['trainbase']:.3f}) "
              f"honest-cut {res['honest']:.3f} @thr {res['thr']} yes-frac {res['yesfrac']} "
              f"oracle {res['oracle']:.3f} | ridge {res['ridge']:.3f} "
              f"(p {res['p_ridge']:.2g}) lda {res['lda']:.3f} null {res['null']:.3f} | "
              f"within-pair {res['within']:.3f}")

    # direction agreement across layers, in raw feature space: pred = x . (w / sd)
    dirs = {}
    for l in PROBE_LAYERS:
        lam, _ = pick_lambda(cap[l], gold, pairs)
        mu, sd, w = ridge(cap[l], gold, lam)
        d = w / sd
        dirs[l] = d / np.linalg.norm(d)
    cos = {}
    for a in PROBE_LAYERS:
        for b in PROBE_LAYERS:
            if a < b:
                cos[f"{a}-{b}"] = round(float(dirs[a] @ dirs[b]), 3)
    C.log(f"[probe] direction cosine across layers: {cos}")

    # ---- transfer: comparison -> equality and comparison -> binding
    eq, _, _ = K.pool(tok, n, shots, "e_eq")
    full, _, _ = T.build(tok, n, shots)
    bind = [it for it in full if it["cell"] in ("b_true", "b_false")]
    C.log(f"[probe] transfer targets: e_eq {len(eq)} items, binding {len(bind)} items")
    ms_eq, cap_eq = scan(model, eq, yes, no)
    ms_b, cap_b = scan(model, bind, yes, no)
    g_eq = np.array([1.0 if it["gold"] == yes else -1.0 for it in eq])
    g_b = np.array([1.0 if it["gold"] == yes else -1.0 for it in bind])
    C.log(f"[probe] base acc e_eq {acc(np.array(ms_eq), g_eq):.3f}  "
          f"binding {acc(np.array(ms_b), g_b):.3f}")

    xfer = []
    for l in PROBE_LAYERS:
        lam, _ = pick_lambda(cap[l], gold, pairs)
        mu, sd, w = ridge(cap[l], gold, lam)
        r = dict(layer=l)
        for name, X, g in (("e_eq", cap_eq[l], g_eq), ("binding", cap_b[l], g_b)):
            pr = score(X, (mu, sd, w))
            r[name] = round(acc(pr, g), 3)
            r[f"{name}_yes"] = round(float(np.mean(pr > 0)), 3)
            r[f"{name}_p"] = T.binom_p(int(round(r[name] * len(g))), len(g))
            r[f"{name}_base"] = round(acc(np.array(ms_eq if name == "e_eq" else ms_b), g), 3)
        # reverse: fit binding, test comparison
        bp = np.array([it["pair"] for it in bind])
        lam_b, _ = pick_lambda(cap_b[l], g_b, bp)
        mu_b, sd_b, w_b = ridge(cap_b[l], g_b, lam_b)
        prb = score(cap[l], (mu_b, sd_b, w_b))
        r["cmp_from_binding"] = round(acc(prb, gold), 3)
        r["cmp_from_binding_yes"] = round(float(np.mean(prb > 0)), 3)
        # within-target upper bound: 2-fold on the target itself (even/odd items)
        bn = np.array([it["pair"] for it in bind])
        hit = tot = 0
        for f in (0, 1):
            tr, te = bn % 2 == f, bn % 2 != f
            if tr.sum() < 20 or te.sum() < 20:
                continue
            mu2, sd2, w2 = ridge(cap_b[l][tr], g_b[tr], 100.0)
            hit += int(((score(cap_b[l], (mu2, sd2, w2), te) > 0) == (g_b[te] > 0)).sum())
            tot += int(te.sum())
        r["binding_own"] = round(hit / tot, 3) if tot else None
        xfer.append(r)
        C.log(f"[probe] L{l:02d} transfer cmp->e_eq {r['e_eq']:.3f} (yes {r['e_eq_yes']}, "
              f"base {r['e_eq_base']:.3f}) cmp->binding {r['binding']:.3f} "
              f"(yes {r['binding_yes']}, base {r['binding_base']:.3f}) "
              f"binding->cmp {r['cmp_from_binding']:.3f} (yes {r['cmp_from_binding_yes']}) "
              f"binding-own {r['binding_own']}")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_probe (stage TEXT, layer INT, shots INT, n INT, "
                "base REAL, honest REAL, oracle REAL, ridge REAL, lda REAL, null_acc REAL, "
                "within REAL, p_ridge REAL, p_within REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS cmp_xfer (layer INT, shots INT, n INT, cell TEXT, "
                "acc REAL, base REAL, p REAL)")
    con.execute("DELETE FROM cmp_probe WHERE stage=? AND shots=?", (f"read_{pool}", shots))
    con.execute("DELETE FROM cmp_xfer WHERE shots=?", (shots,))
    for r in rows:
        con.execute("INSERT INTO cmp_probe VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"read_{pool}", r["layer"], shots, len(items), r["base"], r["honest"],
                     r["oracle"], r["ridge"], r["lda"], r["null"], r["within"],
                     r["p_ridge"], r["p_within"]))
    for r in xfer:
        for cell in ("e_eq", "binding", "cmp_from_binding", "binding_own"):
            if r.get(cell) is None:
                continue
            n_cell = {"e_eq": len(eq), "binding": len(bind)}.get(cell)
            con.execute("INSERT INTO cmp_xfer VALUES (?,?,?,?,?,?,?)",
                        (r["layer"], shots, n_cell or len(items), cell,
                         r[cell], r.get(f"{cell}_base"), r.get(f"{cell}_p")))
    con.commit()

    out = dict(n=len(items), shots=shots, pool=pool, rows=rows, cosine=cos, transfer=xfer,
               base_full_accuracy=round(acc(np.array(ms_np), gold), 3))
    p = C.ROOT / "logs" / f"cx_probe_read_{pool}_s{shots}_n{len(items)}.json"
    p.write_text(json.dumps(out, indent=1))
    C.log(f"[probe] -> {p.relative_to(C.ROOT)}")
    return out


# ---------------------------------------------------------------- patch


@torch.no_grad()
def patch_state(model, items, src, srcidx, yes, no, layers=(16, 17, 18), chunk=25):
    """Replace item i's read-position state entering each layer with src[srcidx[i]]."""
    box = {}
    hs = []

    def mk(l):
        def h(mod, args, l=l):
            x = args[0].clone()
            a, b = box["sl"]
            idx = torch.tensor(srcidx[a:b], device="cuda")
            x[box["ar"], box["last"]] = srcg[l][idx].to(x.dtype)
            return (x,)
        return h

    for l in layers:
        hs.append(model.model.layers[l].register_forward_pre_hook(mk(l)))
    srcg = {l: torch.from_numpy(src[l]).to("cuda") for l in layers}
    ms = []
    try:
        for i in range(0, len(items), chunk):
            sub = items[i:i + chunk]
            ids, mask, last = K.batched(sub)
            ar = torch.arange(len(sub), device="cuda")
            box.update(sl=(i, i + len(sub)), ar=ar, last=last)
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            ms += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    finally:
        for h in hs:
            h.remove()
    return ms


@torch.no_grad()
def patch_head(model, items, src, srcidx, head, yes, no, layer=HEAD_LAYER, chunk=25):
    """Replace one head's write at the read position with src[srcidx]'s, all else intact."""
    box = {}
    sl = slice(head * C.DH, (head + 1) * C.DH)

    def pre(mod, args):
        x = args[0].clone()
        a, b = box["sl"]
        idx = torch.tensor(srcidx[a:b], device="cuda")
        x[box["ar"], box["last"], sl] = src[idx][:, sl].to(x.dtype)
        return (x,)

    hd = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(pre)
    ms = []
    try:
        for i in range(0, len(items), chunk):
            sub = items[i:i + chunk]
            ids, mask, last = K.batched(sub)
            box.update(sl=(i, i + len(sub)), ar=torch.arange(len(sub), device="cuda"), last=last)
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            ms += (lg[box["ar"], last, yes] - lg[box["ar"], last, no]).tolist()
    finally:
        hd.remove()
    return ms


def patch_stage(tok, model, n, shots, yes, no):
    # ---- C. mirror patch on value binding
    full, _, _ = T.build(tok, n, shots)
    bind = [it for it in full if it["cell"] in ("b_true", "b_false")]
    g_b = np.array([1.0 if it["gold"] == yes else -1.0 for it in bind])
    by_pair = {}
    for j, it in enumerate(bind):
        by_pair.setdefault(it["pair"], []).append(j)
    if any(len(v) != 2 for v in by_pair.values()):
        raise SystemExit("binding pairs are not 2-element sets")
    mirror = [v[1] if v[0] == j else v[0] for j, v in
              ((j, by_pair[it["pair"]]) for j, it in enumerate(bind))]

    t0 = time.time()
    ms_b, cap_b = scan(model, bind, yes, no, layers=PROBE_LAYERS)
    base = acc(np.array(ms_b), g_b)
    C.log(f"[patch] binding s{shots} n={len(bind)} base acc {base:.3f} in {time.time() - t0:.0f}s")

    rows = []
    for l in (16, 17, 18):
        ms = patch_state(model, bind, cap_b, mirror, yes, no, layers=(l,))
        a = acc(np.array(ms), g_b)
        rows.append(dict(target="binding", layer=l, head=None, acc=round(a, 3),
                         dacc=round(a - base, 3),
                         p=T.binom_p(int(round(a * len(bind))), len(bind))))
        C.log(f"[patch] binding mirror-patch L{l:02d} acc {a:.3f} ({a - base:+.3f})")

    # ---- D. head mirror patch on comparison at 0-shot
    items, _, _ = K.pool(tok, n, shots, "e_gt")
    g = np.array([1.0 if it["gold"] == yes else -1.0 for it in items])
    by_pair = {}
    for j, it in enumerate(items):
        by_pair.setdefault(it["pair"], []).append(j)
    mirror = [v[1] if v[0] == j else v[0] for j, v in
              ((j, by_pair[it["pair"]]) for j, it in enumerate(items))]
    t0 = time.time()
    ms_c, cap_c = scan(model, items, yes, no, layers=PROBE_LAYERS)
    hstate = head_in(model, items, HEAD_LAYER)
    base_c = acc(np.array(ms_c), g)
    C.log(f"[patch] comparison s{shots} n={len(items)} base acc {base_c:.3f} "
          f"in {time.time() - t0:.0f}s")

    ctrl = [h for h in (2, 7, 11) if h not in HEAD_PAIRS][:2]
    for head in list(HEAD_PAIRS) + ctrl:
        ms = patch_head(model, items, hstate, mirror, head, yes, no)
        a = acc(np.array(ms), g)
        rows.append(dict(target="cmp", layer=HEAD_LAYER, head=head, acc=round(a, 3),
                         dacc=round(a - base_c, 3),
                         p=T.binom_p(int(round(a * len(items))), len(items))))
        C.log(f"[patch] cmp mirror-patch {HEAD_LAYER}.{head:02d} acc {a:.3f} "
              f"({a - base_c:+.3f}){'  (control)' if head in ctrl else ''}")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_patch (target TEXT, layer INT, head INT, shots INT, "
                "n INT, acc REAL, dacc REAL, p REAL)")
    con.execute("DELETE FROM cmp_patch WHERE shots=?", (shots,))
    for r in rows:
        con.execute("INSERT INTO cmp_patch VALUES (?,?,?,?,?,?,?,?)",
                    (r["target"], r["layer"], r["head"], shots,
                     len(bind) if r["target"] == "binding" else len(items),
                     r["acc"], r["dacc"], r["p"]))
    con.commit()
    p = C.ROOT / "logs" / f"cx_patch_s{shots}_n{n}.json"
    p.write_text(json.dumps(dict(n=n, shots=shots, base_binding=base, base_cmp=base_c,
                                 rows=rows), indent=1))
    C.log(f"[patch] -> {p.relative_to(C.ROOT)}")


@torch.no_grad()
def ablated_scan(model, items, yes, no, layer=17, chunk=25):
    """Same read, but with the whole attention write at `layer` zeroed at the read position.

    This is Part 26's condition that drops the cell to 0.620.  Capturing the L18
    input under it separates two readings of the probe result: if the probe still
    reads truth at 1.000 while the model has lost the answer, the probe is
    reconstructing the operands rather than measuring a verdict state.
    """
    cap = {17: [None] * len(items), 18: [None] * len(items)}
    box = {}

    def mk(l):
        def h(mod, inp):
            a, b = box["sl"]
            cap[l][a:b] = inp[0][box["ar"], box["last"]].detach()
        return h

    def zero(mod, args):
        x = args[0].clone()
        x[box["ar"], box["last"]] = 0
        return (x,)

    hs = [model.model.layers[l].register_forward_pre_hook(mk(l)) for l in (17, 18)]
    hz = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(zero)
    ms = []
    try:
        for i in range(0, len(items), chunk):
            sub = items[i:i + chunk]
            ids, mask, last = K.batched(sub)
            ar = torch.arange(len(sub), device="cuda")
            box.update(sl=(i, i + len(sub)), ar=ar, last=last)
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            ms += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    finally:
        hz.remove()
        for h in hs:
            h.remove()
    return ms, {l: torch.stack(cap[l]).float().cpu().numpy() for l in (17, 18)}


def ablated_stage(tok, model, n, shots, yes, no, pool="cmp"):
    if pool == "hard":
        items, yes, no = hard_pool(tok, n, shots)
    else:
        items, yes, no = K.pool(tok, n, shots, "e_gt")
    gold = np.array([1.0 if it["gold"] == yes else -1.0 for it in items])
    pairs = np.array([it["pair"] for it in items])
    t0 = time.time()
    ms, cap = ablated_scan(model, items, yes, no)
    base = acc(np.array(ms), gold)
    oacc, othr = oracle_cut(ms, gold)
    hh = tot = 0
    for f in (0, 1):
        tr, te = pairs % 2 == f, pairs % 2 != f
        hacc, _ = honest_cut(np.array(ms)[tr], gold[tr], np.array(ms)[te], gold[te])
        hh += hacc * int(te.sum())
        tot += int(te.sum())
    C.log(f"[probe] pool={pool} s{shots} n={len(items)} L17-attn ablated: acc {base:.3f} "
          f"(oracle {oacc:.3f} @thr {othr:+.2f}, honest cut {hh / tot:.3f}) "
          f"in {time.time() - t0:.0f}s")
    rows = []
    for l in (17, 18):
        hit = tot = 0
        for f in (0, 1):
            tr, te = pairs % 2 == f, pairs % 2 != f
            lam, _ = pick_lambda(cap[l][tr], gold[tr], pairs[tr])
            mu, sd, w = ridge(cap[l][tr], gold[tr], lam)
            hit += int(((score(cap[l], (mu, sd, w), te) > 0) == (gold[te] > 0)).sum())
            tot += int(te.sum())
        a = hit / tot
        rows.append(dict(layer=l, acc=round(a, 3), p=T.binom_p(hit, tot)))
        C.log(f"[probe] L17-attn ablated, probe on state entering L{l}: {a:.3f} "
              f"(p {T.binom_p(hit, tot):.2g}) vs model {base:.3f}")
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_probe (stage TEXT, layer INT, shots INT, n INT, "
                "base REAL, honest REAL, oracle REAL, ridge REAL, lda REAL, null_acc REAL, "
                "within REAL, p_ridge REAL, p_within REAL)")
    con.execute("DELETE FROM cmp_probe WHERE stage=? AND shots=?", (f"ablated_{pool}", shots))
    for r in rows:
        con.execute("INSERT INTO cmp_probe VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"ablated_{pool}", r["layer"], shots, len(items), base, None, None,
                     r["acc"], None, None, None, r["p"], None))
    con.commit()
    p = C.ROOT / "logs" / f"cx_probe_ablated_{pool}_s{shots}_n{len(items)}.json"
    p.write_text(json.dumps(dict(n=len(items), shots=shots, pool=pool, model_acc=round(base, 3),
                                 oracle_acc=round(oacc, 3), oracle_thr=round(othr, 3),
                                 honest_cut=round(hh / tot, 3), rows=rows), indent=1))
    C.log(f"[probe] -> {p.relative_to(C.ROOT)}")


def exit_stage(tok, model, n, shots, yes, no, pool="cmp"):
    """Early-exit curve: after k decoder layers, what does a fitted readout read?

    The state after k layers is the input of layer k, so a readout fitted there is
    exactly what an exit head at depth k would use.  Two readouts are compared per
    depth: the model's own unembedding of that state (the raw logit lens, Part 26's
    `cmp_local` lens rows) and a closed-form linear head fitted on half the mirrored
    pairs.  The gap between them is what a fitted exit head buys over the model's
    own read-out, and the depth where the fitted head saturates is where an exit
    would become free of the remaining layers.
    """
    if pool == "bind":
        items = [it for it in T.build(tok, n, shots)[0] if it["cell"] in ("b_true", "b_false")]
    elif pool == "hard":
        items, yes, no = hard_pool(tok, n, shots)
    else:
        items, yes, no = K.pool(tok, n, shots, "e_gt")
    gold = np.array([1.0 if it["gold"] == yes else -1.0 for it in items])
    pairs = np.array([it["pair"] for it in items])
    t0 = time.time()
    ms, cap = scan(model, items, yes, no, layers=tuple(range(C.L)), chunk=25)
    base = acc(np.array(ms), gold)
    wv = (model.model.embed_tokens.weight[yes] - model.model.embed_tokens.weight[no]).detach()
    gn = model.model.norm.weight.detach()
    C.log(f"[exit] pool={pool} s{shots} n={len(items)} base acc {base:.3f} "
          f"captured {C.L} depths in {time.time() - t0:.0f}s")
    rows = []
    for k in range(1, C.L):          # depth k = state entering layer k = output of 0..k-1
        X = cap[k]
        hit = tot = 0
        for f in (0, 1):
            tr, te = pairs % 2 == f, pairs % 2 != f
            # fixed relative penalty: the depth trend is the measurement, and
            # an inner CV per depth costs ~10x the run time for the same curve
            mu, sd, w = ridge(X[tr], gold[tr], 1.0 * int(tr.sum()))
            hit += int(((score(X, (mu, sd, w), te) > 0) == (gold[te] > 0)).sum())
            tot += int(te.sum())
        pa = hit / tot
        xt = torch.from_numpy(X).to("cuda")
        with torch.no_grad():
            lens_ms = (model.model.norm(xt) * wv).sum(-1).cpu().numpy()
        la = acc(lens_ms, gold)
        rows.append(dict(depth=k, probe=round(pa, 3), lens=round(la, 3),
                         skipped=round((C.L - k) / C.L, 3)))
        C.log(f"[exit] after {k:02d} layers: fitted {pa:.3f}  raw lens {la:.3f}  "
              f"skip {C.L - k:02d}/{C.L} layers")
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_exit (pool TEXT, shots INT, depth INT, n INT, "
                "base REAL, probe REAL, lens REAL, skipped REAL)")
    con.execute("DELETE FROM cmp_exit WHERE pool=? AND shots=?", (pool, shots))
    for r in rows:
        con.execute("INSERT INTO cmp_exit VALUES (?,?,?,?,?,?,?,?)",
                    (pool, shots, r["depth"], len(items), round(base, 3), r["probe"],
                     r["lens"], r["skipped"]))
    con.commit()
    p = C.ROOT / "logs" / f"cx_exit_{pool}_s{shots}_n{len(items)}.json"
    p.write_text(json.dumps(dict(pool=pool, shots=shots, n=len(items), base=round(base, 3),
                                 rows=rows), indent=1))
    C.log(f"[exit] -> {p.relative_to(C.ROOT)}")


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 0)
    stage = C.next_arg("--stage") or "read"
    pool = C.next_arg("--pool") or "cmp"
    _, yes, no = T.build(tok, 1, shots)
    model.eval()
    C.log(f"[probe] stage={stage} n={n} shots={shots} layers={PROBE_LAYERS}")

    if stage == "read":
        read_stage(tok, model, n, shots, yes, no, pool)
    elif stage == "patch":
        patch_stage(tok, model, n, shots, yes, no)
    elif stage == "ablated":
        ablated_stage(tok, model, n, shots, yes, no, pool)
    elif stage == "exit":
        exit_stage(tok, model, n, shots, yes, no, pool)
    else:
        raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
