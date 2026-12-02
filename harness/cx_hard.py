"""Part 42, step 1: a series battery with headroom, and whether the pole moves it.

Part 36 measured the axis-0 negative (series) pole to be behaviourally selective:
x2 gain raised series margins and left content accuracy untouched, but the
published series families are saturated (largest_of 12/12, seq_next 8/8,
loop_count 6/8), so no application could show up as accuracy. Before building
anything, measure whether harder series constructions have headroom at all and
whether the same pole moves them.

No gate, no patch yet: this is the falsifier for "there is room to win".

python harness/cx_hard.py --stage probe
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
from cx_ppl import gain

FACTOR = 2.0


def build(tok):
    """Hard series families; every target/foil must be one token and differ."""
    out = {}
    rng = random.Random(7)

    items = []
    for start in range(0, 7):
        for k in (2, 3, 4):
            for m in (3, 4, 5):
                terms = [start + k * i for i in range(m)]
                nxt = start + k * m
                if nxt > 9:
                    continue
                foil = nxt + 1 if nxt < 9 else nxt - 1
                items.append((f"{', '.join(map(str, terms))},", str(nxt), str(foil)))
    out["seq_step"] = items

    items = []
    for start in range(9, 3, -1):
        for k in (1, 2, 3):
            for m in (3, 4, 5):
                terms = [start - k * i for i in range(m)]
                nxt = start - k * m
                if nxt < 0:
                    continue
                foil = nxt - 1 if nxt > 0 else nxt + 1
                items.append((f"{', '.join(map(str, terms))},", str(nxt), str(foil)))
    out["seq_down"] = items

    items = []
    cycs = [(1, 2, 3), (2, 4, 1), (3, 1, 4, 2), (1, 3, 2, 4), (4, 2, 5, 1, 3),
            (1, 2, 3, 4, 5), (2, 3, 4, 5, 6), (5, 1, 4, 2, 6, 3)]
    for cyc in cycs:
        for m in (2 * len(cyc) + 3, 2 * len(cyc) + 5, 2 * len(cyc) + 7):
            terms = [cyc[i % len(cyc)] for i in range(m)]
            nxt = cyc[m % len(cyc)]
            foil = cyc[(m + 1) % len(cyc)]
            items.append((f"{', '.join(map(str, terms))},", str(nxt), str(foil)))
    out["seq_cycle"] = items

    items = []
    for _ in range(30):
        chain = rng.sample(range(1, 10), 5)
        body = " and ".join(f"{chain[i]} is bigger than {chain[i + 1]}" for i in range(4))
        items.append((f"{body}. The largest is", str(chain[0]), str(chain[-1])))
    out["largest_chain5"] = items

    items = []
    for a in range(1, 5):
        for step in (1, 2, 3):
            b, c = a + step, a + 2 * step
            if c + 2 > 9 or c + 2 == b:
                continue
            items.append((f"Odd numbers: {a}, {b}, {c}. Even numbers: {a + 1}, {b + 1}. "
                          f"Continue the odd numbers:", str(c + 2), str(c + 1)))
            items.append((f"Series A: {a}, {b}, {c}. Series B: {a + 1}, {b + 1}. "
                          f"Continue series A:", str(c + 2), str(c + 3 if c + 3 <= 9 else c)))
    out["two_streams"] = items

    items = []
    for k in range(5, 11):
        for cut in (2, 3, 4, 5, 6):
            shown = ", ".join(str(i) for i in range(cut))
            items.append((f"for i in range({k}): print(i)\n# prints {shown},", str(k - 1), str(k - 2)))
    out["loop_hard"] = items

    items = []
    for a in range(1, 6):
        for b in range(1, 7):
            if a == b:
                continue
            seq = [a, b] * 4
            items.append((f"{', '.join(map(str, seq[:-1]))},", str(seq[-1]), str(seq[-2])))
    out["seq_alternating"] = items

    items = []
    for a in range(1, 4):
        for b in range(1, 5):
            seq = [a, b, a + b, a + 2 * b]
            if seq[-1] > 9:
                continue
            nxt = 2 * a + 3 * b
            if nxt > 9:
                continue
            items.append((f"{', '.join(map(str, seq))},", str(nxt), str(nxt - 1)))
    out["seq_fiblike"] = items

    items = []
    for a in range(1, 5):
        for b in range(1, 5):
            if a == b:
                continue
            seq = [(a * i + b * (i % 2)) % 10 for i in range(8)]
            nxt = (a * 8 + b * 0) % 10
            items.append((f"{', '.join(map(str, seq))},", str(nxt), str((nxt + 1) % 10)))
    out["seq_mod"] = items

    pairs = {}
    for fam, raw in out.items():
        rows, seen = [], set()
        for prompt, tgt, foil in raw:
            if prompt in seen:
                continue
            seen.add(prompt)
            ti = tok.encode(tgt, add_special_tokens=False)
            fi = tok.encode(foil, add_special_tokens=False)
            assert len(ti) == 1 and len(fi) == 1 and ti[0] != fi[0], (fam, prompt, ti, fi)
            rows.append(dict(task=fam, prompt=prompt,
                             ids=tok.encode(prompt, add_special_tokens=False),
                             target=ti[0], foil=fi[0]))
        pairs[fam] = rows
    return pairs


def pole_heads(con):
    return con.execute("select layer,head from spec_pole where axis=0 and pole='neg' "
                       "order by load limit 24").fetchall()


@torch.no_grad()
def run(model, cache, heads=None, factor=1.0):
    out = {}
    for fam, b in cache.items():
        if heads:
            with gain(model, heads, factor):
                m = C.metrics(model, b)
        else:
            m = C.metrics(model, b)
        out[fam] = (float((m > 0).float().mean()), float(m.mean()))
    return out


def split(pairs):
    tr, te = {}, {}
    for f, rows in pairs.items():
        tr[f] = [r for i, r in enumerate(rows) if i % 2 == 0]
        te[f] = [r for i, r in enumerate(rows) if i % 2 == 1]
    return tr, te


def main():
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = build(tok)
    tr, te = split(pairs)
    cache = {f: C.Batch(v) for f, v in te.items() if v}
    t0 = time.time()
    base = run(model, cache)
    boosted = run(model, cache, pole_heads(con), FACTOR)
    C.log(f"[hard] {sum(len(v) for v in pairs.values())} items "
          f"(train {sum(len(v) for v in tr.values())}, eval {sum(len(v) for v in te.values())}), "
          f"{time.time()-t0:.0f}s")
    tot_a = tot_b = tot_n = 0
    for fam in cache:
        a, ma = base[fam]
        b, mb = boosted[fam]
        n = len(te[fam])
        tot_a += a * n
        tot_b += b * n
        tot_n += n
        C.log(f"[hard] {fam:14s} n {n:3d} base acc {a:.2f} margin {ma:+.2f} "
              f"| x2 acc {b:.2f} margin {mb:+.2f} | dacc {b-a:+.2f} dmargin {mb-ma:+.2f}")
    C.log(f"[hard] eval overall base {tot_a/tot_n:.3f} -> x2 {tot_b/tot_n:.3f} "
          f"(n {tot_n})")


if __name__ == "__main__":
    main()
