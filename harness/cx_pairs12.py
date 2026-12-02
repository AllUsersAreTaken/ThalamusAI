"""Level 10 preflight: twelve families of length-aligned counterfactual pairs.

Each family is (clean prompt, counterfactual prompt, target, foil) with equal token
length and a single-token target/foil, except the three families whose counterfactual
is necessarily a swap (induction, duplicate suppression, bracket syntax); those are
labelled `swap` and their differing-position count is recorded rather than asserted.

Hard guards, run before anything is written:
  1. alignment   len(clean) == len(cf), target/foil one token each and different,
                 minimal families differ at exactly one position
  2. conservation |sum(DLA_heads) + sum(DLA_neurons) - metric| < 1e-4 on every family
  3. identity    patching clean's own layer-13 residual at the answer reproduces base
  4. floor       clean base accuracy >= 0.60 per family

python harness/cx_pairs12.py [--n 40]
"""

from __future__ import annotations

import itertools
import random
import sqlite3

import torch

import cx_common as C
import cx_neurons as N
import cx_suite as S

WORDS = [w for w in S.WORDS if len(w) > 3]
DAYS, COLORS, ROOMS, NAMES = S.DAYS, S.COLORS, S.ROOMS, S.NAMES
ANT = [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("light", "dark"),
       ("open", "shut"), ("young", "old"), ("hard", "soft"), ("near", "far"), ("full", "empty")]
TEMPL = ["x = (a + (b * c", "f((a, (b, c", "while (a and (b", "if (a and (b and (c",
        "g((a) + (b) - (c"]


def one(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def build(tok, n=40, seed=11):
    rng = random.Random(seed)
    fam = {}

    def add(name, clean, cf, tgt, foil, kind):
        ti, fi = one(tok, tgt), one(tok, foil)
        if ti is None or fi is None or ti == fi:
            return
        ic = tok.encode(clean, add_special_tokens=False)
        ix = tok.encode(cf, add_special_tokens=False)
        if len(ic) != len(ix):
            return
        diff = [i for i, (a, b) in enumerate(zip(ic, ix)) if a != b]
        if kind == "min" and len(diff) != 1:
            return
        # anchor: the flipped token for minimal pairs; for swaps the last differing
        # token (nearest the answer), with a full-transplant guard instead
        fam.setdefault(name, []).append(dict(task=name, prompt=clean, cf=cf, ids=ic, cf_ids=ix,
                                             target=ti, foil=fi,
                                             flip=diff[0] if len(diff) == 1 else diff[-1],
                                             ndiff=len(diff), kind=kind))

    # 1. induction (swap: the motif itself changes, several positions move)
    for _ in range(4000):
        if len(fam.get("induction", [])) >= n:
            break
        w = rng.sample(WORDS, 4)
        seq = (w * 4)[: 10]
        a, b = w[:], w[:]
        a[2], a[3] = a[3], a[2]
        clean = " ".join(seq)
        cf = " ".join((a * 4)[:10])
        add("induction", clean, cf, " " + w[2], " " + a[2], "swap")

    # 2. previous token (flip the penultimate token -> the answer moves)
    for _ in range(4000):
        if len(fam.get("prev_token", [])) >= n:
            break
        k = rng.randint(6, 9)
        seq = rng.sample(WORDS, k)
        x = rng.choice([w for w in WORDS if w not in seq])
        cf = seq[:]
        cf[-2] = x
        add("prev_token", " ".join(seq), " ".join(cf), " " + seq[-2], " " + x, "min")

    # 3. duplicate suppression (swap: both mentions change, else the answer is unchanged)
    for _ in range(4000):
        if len(fam.get("dup_suppress", [])) >= n:
            break
        w = rng.sample(WORDS, 2)
        c = rng.choice(["The key is", "The code is", "The token is", "The word is"])
        clean = f"{c} {w[0]}. {c} {w[0]}. {c}"
        cf = f"{c} {w[1]}. {c} {w[0]}. {c}"
        add("dup_suppress", clean, cf, " " + w[0], " " + w[1], "swap")

    # 4. bracket closure (swap: bracket family changes, answer flips )
    names = itertools.cycle([chr(97 + i) for i in range(26)])
    for t in TEMPL:
        for _ in range(8):
            clean = t.format(a=next(names), b=next(names), c=next(names))
            cf = clean.replace("(", "[")
            lc = tok.encode(clean, add_special_tokens=False)
            add("syntax", clean, cf, ")", "]", "swap")
            del lc

    # 5. factual (single country flip)
    caps = [(c, k) for c, k in S.CAPITALS if one(tok, " " + k)]
    rng.shuffle(caps)
    for i in range(min(n, len(caps) - 1)):
        c1, a1 = caps[i]
        c2, a2 = caps[i + 1]
        add("factual", f"The capital of {c1} is", f"The capital of {c2} is", " " + a1, " " + a2, "min")

    # 6. arithmetic (single operand flip, same as cx_arith)
    pairs = []
    for a in range(1, 9):
        for b in range(1, 9):
            for b2 in range(1, 9):
                if b2 == b or a + b > 9 or a + b2 > 9:
                    continue
                pairs.append((f"{a} + {b} =", f"{a} + {b2} =", str(a + b), str(a + b2)))
    rng.shuffle(pairs)
    for c, x, t1, t2 in pairs[:n]:
        add("arithmetic", c, x, t1, t2, "min")

    # 7. override (value flip only: clean fact vs stale fact, no cue sentence)
    for _ in range(4000):
        if len(fam.get("override", [])) >= n:
            break
        kind, pool, q = rng.choice([
            ("d", DAYS, "Question: What day is the meeting? Answer:"),
            ("c", COLORS, "Question: What color is the car? Answer:"),
            ("r", ROOMS, "Question: Where are the keys? Answer:"),
            ("n", NAMES, "Question: Who is the new manager? Answer:")])
        old, new = rng.sample(pool, 2)
        body = {"d": "The meeting is on", "c": "The car is", "r": "The keys are in the", "n": "The new manager is"}[kind]
        add("override", f"{body} {new}. {q}", f"{body} {old}. {q}", " " + new, " " + old, "min")

    # 8. negation (very vs not)
    adjs = [w for w in COLORS + ["sharp", "round", "heavy", "empty", "solid", "clear",
                                 "bright", "dark", "warm", "cold", "loud", "quiet", "plain"]
            if one(tok, " " + w)]
    for w in (adjs * ((n // max(len(adjs), 1)) + 1))[:n]:
        clean = f"The box is very {w}. Is it {w}? Answer:"
        cf = f"The box is not {w}. Is it {w}? Answer:"
        add("negation", clean, cf, " Yes", " No", "min")

    # 9. IOI (giver flip)
    for i in range(n):
        a, b = rng.sample(NAMES, 2)
        clean = f"When {a} and {b} went to the store, {b} gave a drink to"
        cf = f"When {a} and {b} went to the store, {a} gave a drink to"
        add("ioi", clean, cf, " " + a, " " + b, "min")

    # 10. code variable tracking (print argument flip)
    pairs = []
    for _ in range(200):
        x, y = rng.sample(range(1, 10), 2)
        if x == y:
            continue
        pairs.append((f"x = {x}; y = {y}; print(x)", f"x = {x}; y = {y}; print(y)", str(x), str(y)))
    for c, x, t1, t2 in pairs[:n]:
        add("codevar", c, x, t1, t2, "min")

    # 11. antonym (anchor flip)
    for a, b in (ANT * ((n // len(ANT)) + 1))[:n]:
        add("antonym", f"The opposite of {a} is", f"The opposite of {b} is", " " + b, " " + a, "min")

    # 12. subject-verb agreement across a distractor PP
    for i in range(n):
        w = WORDS[i % len(WORDS)]
        clean = f"The keys to the {w} cabinet"
        cf = f"The key to the {w} cabinet"
        add("sv_agree", clean, cf, " are", " is", "min")
    return fam


def main():
    tokmodel = C.load_model()
    tok, model = tokmodel
    n = int(C.next_arg("--n") or 40)
    fam = build(tok, n)
    C.log(f"[pf] families built: {len(fam)}")
    ok = True
    rows, summary = [], []
    for name, ents in fam.items():
        for i, e in enumerate(ents):
            rows.append((name, i, e["prompt"], e["cf"], len(e["ids"]), e["target"], e["foil"],
                         e["flip"], e["kind"], e["ndiff"]))
        # guard 1: alignment
        assert all(len(e["ids"]) == len(e["cf_ids"]) for e in ents), f"{name} length mismatch"
        assert all(e["target"] != e["foil"] for e in ents), f"{name} target==foil"
        b = C.Batch(ents)
        met = C.metrics(model, b)            # guard 4: floor
        acc = float((met > 0).float().mean())
        _, dla, dla_n, u = N.direct(model, b)  # guard 2
        # the decomposition has three terms: the token's own embedding write into the
        # residual stream, the head writes, and the neuron writes
        emb = (u * model.model.embed_tokens.weight[b.ids[b.ar, b.last]]).sum(-1)
        tot = emb + dla.sum((0, 2)) + torch.cat([dla_n[l] for l in range(C.L)], 1).sum(1)
        cons = float((tot - met).abs().max())
        # guard 3: identity patch at layer 13, answer position
        ar, p = b.ar, b.last
        cap = {}

        def grab(mod, inp, cap=cap):
            cap["x"] = inp[0].detach()[ar, p]

        hd = model.model.layers[13].register_forward_pre_hook(grab)
        with torch.no_grad():
            C.run(model, b)
        hd.remove()

        def put(mod, inp):
            x = inp[0].clone()
            x[ar, p] = cap["x"]
            return (x,)

        hd = model.model.layers[13].register_forward_pre_hook(put)
        ident = float((C.metrics(model, b) - met).abs().max())
        hd.remove()
        good = (cons < 1e-4) and (ident < 1e-6) and (acc >= 0.6)
        ok &= good
        summary.append((name, len(ents), b.T, acc, cons, ident, good, ents[0]["kind"]))
        C.log(f"[pf] {name:13s} n={len(ents):2d} T={b.T:2d} acc {acc:.2f} "
              f"cons {cons:.1e} identity {ident:.1e} {'PASS' if good else 'FAIL'} ({ents[0]['kind']})")

    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS pairs12")
    con.execute("CREATE TABLE pairs12 (family TEXT, idx INT, prompt TEXT, cf TEXT, ntok INT, "
                "target INT, foil INT, flip INT, kind TEXT, ndiff INT)")
    con.executemany("INSERT INTO pairs12 VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("DROP TABLE IF EXISTS preflight12")
    con.execute("CREATE TABLE preflight12 (family TEXT, n INT, T INT, acc REAL, cons REAL, "
                "identity REAL, passed INT, kind TEXT)")
    con.executemany("INSERT INTO preflight12 VALUES (?,?,?,?,?,?,?,?)",
                    [(s[0], s[1], s[2], s[3], s[4], s[5], int(s[6]), s[7]) for s in summary])
    con.commit()
    C.log(f"[pf] {'ALL FAMILIES PASS' if ok else 'FAILURES PRESENT -- do not start the big run'}")
    C.log("[pf] done")


if __name__ == "__main__":
    main()
