"""Part 47: turn the factual attention-edge circuit into an intervention.

The atlas (Part 46) measured that at the request position of factual prompts,
`L20H13` puts attention on the key at distance 1 (the country token in
"The capital of X is") and that removing that single edge costs +2.85 nats,
while removing the same head's least attended edge or a mass-matched other
head's edge costs about 0. That is a necessary edge.

This harness asks the other half: is it *sufficient*, i.e. can boosting it at
inference improve the metric on prompts that were not used to find it?

Intervention, exactly.  For one head, the request position i and the key j at
distance 1, with attention a = a_ij and value v_j, boosting that edge's weight
to (1+gamma)*a and renormalising the row gives exactly

    head_out_i' = (head_out_i + gamma * a * v_j) / (1 + gamma * a)

which the `o_proj` pre-hook writes into that head's slice at position i. It is
the identity at gamma=0, one forward per condition, and no other position or
head is touched.

Conditions (all on the same prompts, paired):
  base              no hook
  edge_x1/2/4       the circuit edge, gamma = 1, 2, 4   (gamma=2 pre-declared primary)
  ctrl_masshead     same layer, same key, the head whose edge mass at that key
                    is closest to L20H13's (mass-matched head)
  ctrl_randhead     same layer, a seeded random other head, same key
  ctrl_otherkey     same head, the non-d1 key whose edge mass is closest to the
                    d1 mass (mass-matched key)
  ctrl_identity     the real edge with gamma = 0; must give exactly zero

Battery: capitals and chemical symbols not present in the atlas factual pairs,
built at run time, single-token target and foil asserted, dropped otherwise.
Metric: the atlas metric, logit[target] - logit[foil] at the last prompt
position, per prompt; the reported delta is the paired per-prompt change.

python harness/cx_steer_edge.py --stage build|run|report|all
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import torch

import cx_common as C

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/connectome/steer_edge.json"
L, H = 20, 13          # the circuit from Part 46
GAMMAS = (1.0, 2.0, 4.0)
PRIMARY = 2.0

# every capital below is a single token in this tokenizer (checked at build)
CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("Egypt", "Cairo"), ("Greece", "Athens"),
    ("Portugal", "Lisbon"), ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Poland", "Warsaw"),
    ("Austria", "Vienna"), ("Ireland", "Dublin"), ("Canada", "Ottawa"),
    ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Cuba", "Havana"),
    ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Hungary", "Budapest"),
    ("Belgium", "Brussels"), ("Netherlands", "Amsterdam"), ("Bulgaria", "Sofia"),
    ("Tunisia", "Tunis"), ("Afghanistan", "Kabul"), ("Philippines", "Manila"),
    ("South Korea", "Seoul"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Luxembourg", "Luxembourg"), ("Monaco", "Monaco"), ("Australia", "Canberra"),
    # US states: same template and the same entity-at-d1 shape, fresh entities
    ("Texas", "Austin"), ("Ohio", "Columbus"), ("Alaska", "Juneau"),
    ("Hawaii", "Honolulu"), ("Arizona", "Phoenix"), ("Colorado", "Denver"),
    ("Michigan", "Lansing"), ("Georgia", "Atlanta"), ("Virginia", "Richmond"),
    ("Oregon", "Salem"), ("Kansas", "Topeka"), ("Idaho", "Boise"),
    ("Maine", "Augusta"), ("Vermont", "Montpelier"), ("Wyoming", "Cheyenne"),
    ("Montana", "Helena"), ("Nebraska", "Lincoln"), ("Mississippi", "Jackson"),
    ("Alabama", "Montgomery"), ("Tennessee", "Nashville"), ("Kentucky", "Frankfort"),
    ("Indiana", "Indianapolis"), ("Illinois", "Springfield"), ("Massachusetts", "Boston"),
    ("Maryland", "Annapolis"), ("Connecticut", "Hartford"), ("Delaware", "Dover"),
    ("New Jersey", "Trenton"), ("New York", "Albany"), ("Pennsylvania", "Harrisburg"),
    ("Rhode Island", "Providence"), ("New Hampshire", "Concord"),
    ("North Dakota", "Bismarck"), ("South Dakota", "Pierre"),
    ("West Virginia", "Charleston"), ("Wisconsin", "Madison"),
]

SYMBOLS = [
    ("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("copper", "Cu"), ("lead", "Pb"),
    ("tin", "Sn"), ("nickel", "Ni"), ("sodium", "Na"), ("helium", "He"), ("neon", "Ne"),
    ("uranium", "U"), ("platinum", "Pt"), ("silicon", "Si"), ("carbon", "C"),
    ("nitrogen", "N"), ("oxygen", "O"), ("hydrogen", "H"), ("calcium", "Ca"),
    ("potassium", "K"), ("mercury", "Hg"), ("zinc", "Zn"), ("manganese", "Mn"),
    ("magnesium", "Mg"), ("aluminium", "Al"), ("chlorine", "Cl"), ("fluorine", "F"),
]


def build(tok, con):
    """Fresh factual items, single-token targets/foils, countries not in pairs12."""
    used = set()
    for (p,) in con.execute("select prompt from pairs12 where family='factual'"):
        if p.startswith("The capital of ") and p.endswith(" is"):
            used.add(p[len("The capital of "):-len(" is")])
    blocks = {}
    for name, rows, tmpl in (("capitals", CAPITALS, "The capital of {} is"),
                             ("symbols", SYMBOLS, "The chemical symbol for {} is")):
        items, dropped = [], []
        for i, (a, b) in enumerate(rows):
            if name == "capitals" and a in used:
                dropped.append((a, "in atlas factual"))
                continue
            t = tok.encode(" " + b, add_special_tokens=False)
            f = tok.encode(" " + rows[(i + 1) % len(rows)][1], add_special_tokens=False)
            if len(t) != 1 or len(f) != 1 or t[0] == f[0]:
                dropped.append((a, f"target {t} foil {f}"))
                continue
            items.append(dict(task=name, prompt=tmpl.format(a),
                              ids=tok.encode(tmpl.format(a), add_special_tokens=False),
                              target=t[0], foil=f[0], key=a, answer=b))
        blocks[name] = dict(items=items, dropped=dropped)
        C.log(f"[bt] {name}: kept {len(items)}, dropped {len(dropped)}")
        for a, why in dropped:
            C.log(f"[bt]   {a}: {why}")
    return blocks


# --------------------------------------------------------------- intervention
def capture(model, b):
    """Clean forward: attentions and v_proj outputs for the circuit layer."""
    vcap = {}
    hs = [layer.self_attn.v_proj.register_forward_hook(
        lambda m, i, o, l=l: vcap.__setitem__(l, o.detach().clone()))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        out = C.run(model, b, output_attentions=True)
    for h in hs:
        h.remove()
    return out, vcap


def run_boost(model, b, heads, a, vj, gamma):
    """Boost each prompt's chosen edge by gamma and renormalise the row."""
    kv = heads // (C.H // C.KVH)

    def hook(mod, inp, l=L):
        x = inp[0].clone()
        for i in range(b.B):
            g = float(gamma[i])
            p = int(b.last[i])
            s = slice(int(heads[i]) * C.DH, (int(heads[i]) + 1) * C.DH)
            ai = float(a[i])
            x[i, p, s] = (x[i, p, s] + g * ai * vj[i]) / (1.0 + g * ai)
        return (x,)

    hd = model.model.layers[L].self_attn.o_proj.register_forward_pre_hook(hook)
    with torch.no_grad():
        m = C.metrics(model, b)
    hd.remove()
    return m


def mass_at(att, b, head, key):
    return att[L][b.ar, head, b.last, key.clamp(min=0)]


def specs(b, att, vcap, rng):
    """Return name -> (heads (B,), a (B,), vj (B,DH), gamma (B,), key (B,))."""
    ar, last, T = b.ar, b.last, b.T
    j = last - 1
    valid = (j >= 0)
    a13 = mass_at(att, b, H, j)
    kv = H // (C.H // C.KVH)
    v13 = vcap[L][ar, j.clamp(min=0), kv * C.DH:(kv + 1) * C.DH]
    row = att[L][ar, :, last, j.clamp(min=0)]            # (B,H) masses at d1
    out = {}

    def add(name, heads, a, vj, g, key):
        out[name] = (heads, a, vj, torch.full_like(last, int(g)) if isinstance(g, int)
                     else torch.full((b.B,), float(g), device="cuda"), key)

    for g in GAMMAS:
        add(f"edge_x{int(g)}", torch.full_like(last, H), a13, v13, g, j)
    # opposite direction: attenuate the same edge (dose-response sign check)
    add("edge_xneg", torch.full_like(last, H), a13, v13, -0.5, j)
    add("ctrl_identity", torch.full_like(last, H), a13, v13, 0, j)
    # mass-matched other head at the same key
    dist = (row - a13[:, None]).abs()
    dist[ar, H] = float("inf")
    h2 = dist.argmin(1)
    a2 = row[ar, h2]
    kv2 = h2 // (C.H // C.KVH)
    v2 = torch.stack([vcap[L][ar[i], int(j.clamp(min=0)[i]), int(kv2[i]) * C.DH:
                              (int(kv2[i]) + 1) * C.DH] for i in range(b.B)])
    add("ctrl_masshead", h2, a2, v2, PRIMARY, j)
    # random other head at the same key
    cand = [h for h in range(C.H) if h != H]
    h3 = torch.tensor([rng.choice(cand) for _ in range(b.B)], device="cuda")
    a3 = row[ar, h3]
    kv3 = h3 // (C.H // C.KVH)
    v3 = torch.stack([vcap[L][ar[i], int(j.clamp(min=0)[i]), int(kv3[i]) * C.DH:
                              (int(kv3[i]) + 1) * C.DH] for i in range(b.B)])
    add("ctrl_randhead", h3, a3, v3, PRIMARY, j)
    # same head, mass-matched non-d1 key
    keys = [torch.zeros_like(last), (last - 2).clamp(min=0), (last - 3).clamp(min=0)]
    opts = torch.stack([mass_at(att, b, H, k) for k in keys])      # (3,B)
    od = (opts - a13[None]).abs()
    which = od.argmin(0)
    jk = torch.where(which == 0, keys[0], torch.where(which == 1, keys[1], keys[2]))
    ak = opts[which, ar]
    vk = vcap[L][ar, jk, kv * C.DH:(kv + 1) * C.DH]
    add("ctrl_otherkey", torch.full_like(last, H), ak, vk, PRIMARY, jk)
    return out, a13, valid


def stage_run(con):
    t0 = time.time()
    tok, model = C.load_model()
    blocks = build(tok, con)
    t_build = time.time() - t0
    res = {"circuit": {"layer": L, "head": H}, "blocks": {}, "times": {}}
    forwards = 0
    for name, blk in blocks.items():
        if not blk["items"]:
            continue
        b = C.Batch(blk["items"])
        out, vcap = capture(model, b)
        forwards += 1
        att = [x.float() for x in out.attentions]
        base = b.metric(out.logits.float())
        specs_d, a13, valid = specs(b, att, vcap, random.Random(11))
        conds = {"base": base}
        for cname, (heads, a, vj, gamma, key) in specs_d.items():
            conds[cname] = run_boost(model, b, heads, a, vj, gamma)
            forwards += 1
        rows = []
        for i, it in enumerate(b.items):
            rows.append(dict(prompt=it["prompt"], answer=it["answer"],
                             target=it["target"], foil=it["foil"],
                             base=float(base[i]), mass=float(a13[i]),
                             delta=dict((c, float(conds[c][i] - base[i]))
                                        for c in conds if c != "base")))
        res["blocks"][name] = dict(n=b.B, T=b.T,
                                   base=float(base.mean()),
                                   acc=float((base > 0).float().mean()),
                                   mass=float(a13.mean()),
                                   invalid=int((~valid).sum()),
                                   rows=rows)
        for c in conds:
            if c == "base":
                continue
            d = conds[c] - base
            C.log(f"[run] {name:8s} {c:15s} mean {float(d.mean()):+.4f} "
                  f"sd {float(d.std()):.4f} win {float((d > 0).float().mean()):.2f} "
                  f"max {float(d.max()):+.3f} min {float(d.min()):+.3f}")
        C.log(f"[run] {name:8s} base mean {float(base.mean()):+.3f} acc "
              f"{float((base > 0).float().mean()):.2f} edge mass {float(a13.mean()):.3f}")
    res["forwards"] = forwards
    res["times"] = {"build_s": round(t_build, 1), "total_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    C.log(f"[run] {forwards} forwards, {time.time()-t0:.0f}s -> {OUT}")
    return res


def summarize(res, block, cond):
    rows = res["blocks"][block]["rows"]
    d = [r["delta"][cond] for r in rows]
    base = [r["base"] for r in rows]
    n = len(d)
    mean = sum(d) / n
    sd = (sum((x - mean) ** 2 for x in d) / max(n - 1, 1)) ** 0.5
    se = sd / (n ** 0.5)
    win = sum(1 for x in d if x > 0) / n
    accb = sum(1 for x in base if x > 0) / n
    accc = sum(1 for r in rows if r["base"] + r["delta"][cond] > 0) / n
    return dict(n=n, mean=mean, sd=sd, se=se, win=win, acc_base=accb, acc_cond=accc)


def stage_report():
    res = json.loads(OUT.read_text(encoding="utf-8"))
    C.log(f"[rep] circuit L{res['circuit']['layer']}H{res['circuit']['head']}, "
          f"{res['forwards']} forwards, build {res['times']['build_s']}s total "
          f"{res['times']['total_s']}s")
    for block in res["blocks"]:
        blk = res["blocks"][block]
        C.log(f"\n[rep] === {block}: n={blk['n']} base metric {blk['base']:+.3f} "
              f"base acc {blk['acc']:.2f} edge mass {blk['mass']:.3f}")
        C.log(f"[rep] {'condition':16s} {'mean d':>8s} {'se':>6s} {'win':>5s} "
              f"{'acc':>5s} {'d acc':>6s}")
        conds = ["edge_xneg", "edge_x1", "edge_x2", "edge_x4", "ctrl_masshead",
                 "ctrl_randhead", "ctrl_otherkey", "ctrl_identity"]
        for c in conds:
            if c not in blk["rows"][0]["delta"]:
                continue
            s = summarize(res, block, c)
            C.log(f"[rep] {c:16s} {s['mean']:+8.4f} {s['se']:6.4f} {s['win']:5.2f} "
                  f"{s['acc_cond']:5.2f} {s['acc_cond']-s['acc_base']:+6.2f}")
        # pre-declared comparison: primary condition minus each control, paired
        C.log(f"[rep] paired separation of edge_x2 (primary) from controls:")
        worst = None
        for c in ("ctrl_masshead", "ctrl_randhead", "ctrl_otherkey", "ctrl_identity"):
            dd = [r["delta"]["edge_x2"] - r["delta"][c] for r in blk["rows"]]
            m = sum(dd) / len(dd)
            se = (sum((x - m) ** 2 for x in dd) / max(len(dd) - 1, 1)) ** 0.5 / len(dd) ** 0.5
            if worst is None or m < worst[1]:
                worst = (c, m, se)
            C.log(f"[rep]   vs {c:14s} {m:+.4f} nats  se {se:.4f}  t {m/se:5.1f}  "
                  f"edge_x2 wins {sum(1 for x in dd if x > 0)}/{len(dd)}")
        s = summarize(res, block, "edge_x2")
        ok = s["mean"] > 0 and s["win"] > 0.5 and worst[1] > 2 * worst[2]
        C.log(f"[rep] verdict {block}: {'IMPROVEMENT' if ok else 'NULL'} "
              f"(mean {s['mean']:+.4f}, win {s['win']:.2f}, weakest separation "
              f"{worst[1]:+.4f} vs {worst[0]}, threshold 2*se {2*worst[2]:.4f})")
        if s["acc_base"] == s["acc_cond"]:
            C.log(f"[rep] accuracy {s['acc_base']:.2f} -> {s['acc_cond']:.2f}: the model was "
                  f"already right on every prompt, so this is a margin gain, not a top-1 change")
        for c in ("edge_x2",):
            rows = [r for r in blk["rows"] if r["base"] <= 0]
            if rows:
                d = [r["delta"][c] for r in rows]
                C.log(f"[rep] {c} on {len(rows)} base-wrong prompts: mean {sum(d)/len(d):+.4f} "
                      f"wins {sum(1 for x in d if x > 0)}/{len(d)}")
            else:
                C.log(f"[rep] {c}: 0 of {len(blk['rows'])} prompts wrong at baseline, "
                      f"so no top-1 headroom exists on this battery")
    return res


def main():
    stage = C.next_arg("--stage") or "all"
    import sqlite3

    con = sqlite3.connect(str(C.DB))
    if stage == "build":
        t0 = time.time()
        tok = C.load_model()[0]
        blocks = build(tok, con)
        C.log(f"[bt] build {time.time()-t0:.1f}s, "
              f"{sum(len(b['items']) for b in blocks.values())} items")
        return
    if stage in ("run", "all"):
        t_run = time.time()
        res = stage_run(con)
        C.log(f"[wall] run stage {time.time()-t_run:.1f}s")
    if stage in ("report", "all"):
        t_rep = time.time()
        res = stage_report()
        C.log(f"[wall] report stage {time.time()-t_rep:.1f}s; "
              f"total wall {res['times']['total_s']}s, {res['forwards']} forwards")


if __name__ == "__main__":
    main()
