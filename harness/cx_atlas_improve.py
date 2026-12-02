"""Part 49: use the atlas numbers to improve the frozen base model, measured.

Metric (fixed before the first run): mean next-token negative log-likelihood
(nats) of the correct single-token answer at the final prompt position,

    NLL_i = -log softmax(logits_i[last])[target_i]      (lower is better)

Secondary: top-1 accuracy over the full vocabulary (argmax == target) and the
target-minus-foil log-probability margin.

Held-out prompts: 36 US-state capitals and 26 chemical symbols, none of which
appears in the 473-prompt atlas battery (pairs12); targets are asserted to be
single tokens at build time.  Split is fixed by index parity before any run:
odd -> dev (used only to choose one alpha), even -> eval (confirmatory).

Intervention (atlas-derived, answer position only): `ax_head_ablate_sum` ranks
heads by mean per-prompt change of the atlas metric under mean ablation.  The
170 heads with mean_delta < 0 are the ones whose removal *helped* the atlas;
their attention write at the final position is scaled by alpha < 1:

    x[last, h*128:(h+1)*128] *= alpha      for h in redundant set

alpha=0 would be a hard ablation; the script sweeps alpha on dev only.  Nothing
is trained and no atlas table is rebuilt.  Controls with the same size and the
same alpha: a seeded random head set and the 170 most-necessary heads.

python harness/cx_atlas_improve.py           # full comparison, writes JSON
python harness/cx_atlas_improve.py --check   # rerun, compare with saved JSON
"""

from __future__ import annotations

import json
import math
import random
import sys
import time

import torch

import cx_common as C

OUT = C.ROOT / "results/connectome/atlas_improve.json"

STATES = [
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


def build_items(tok):
    items, dropped = [], []
    for block, rows, tmpl in (("state", STATES, "The capital of {} is"),
                              ("symbol", SYMBOLS, "The chemical symbol for {} is")):
        for i, (a, b) in enumerate(rows):
            t = tok.encode(" " + b, add_special_tokens=False)
            f = tok.encode(" " + rows[(i + 1) % len(rows)][1], add_special_tokens=False)
            if len(t) != 1 or len(f) != 1 or t[0] == f[0]:
                dropped.append((a, b))
                continue
            prompt = tmpl.format(a)
            items.append(dict(task=block, prompt=prompt,
                              ids=tok.encode(prompt, add_special_tokens=False),
                              target=t[0], foil=f[0], answer=b))
    C.log(f"[data] {len(items)} held-out items, dropped {len(dropped)} "
          f"(target not a single token): {[d[0] for d in dropped]}")
    dev = [it for i, it in enumerate(items) if i % 2 == 1]
    ev = [it for i, it in enumerate(items) if i % 2 == 0]
    C.log(f"[data] dev {len(dev)} eval {len(ev)} (index parity, fixed before any run)")
    return items, dev, ev


# ------------------------------------------------------------------ measurement
def evaluate(model, b, tok):
    with torch.no_grad():
        logits = C.run(model, b).logits.float()
    lp = torch.log_softmax(logits[b.ar, b.last], -1)
    nll = -lp[b.ar, b.target]
    acc = (logits[b.ar, b.last].argmax(-1) == b.target).float()
    margin = lp[b.ar, b.target] - lp[b.ar, b.foil]
    top = [tok.decode([int(t)]) for t in logits[b.ar, b.last].argmax(-1)]
    return dict(nll=nll, acc=acc, margin=margin, top=top)


def head_hook(model, b, pairs, alpha, where):
    """Scale o_proj input for the listed heads at the answer position."""
    by_layer = {}
    for l, h in pairs:
        by_layer.setdefault(l, []).append(h)
    hs = []
    for l, heads in by_layer.items():
        def hook(mod, inp, l=l, heads=heads):
            x = inp[0].clone()
            for h in heads:
                sl = slice(h * C.DH, (h + 1) * C.DH)
                if where == "last":
                    x[b.ar, b.last, sl] = x[b.ar, b.last, sl] * alpha
                else:
                    x[:, :, sl] = x[:, :, sl] * alpha
            return (x,)

        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    return hs


def atlas_sets(con):
    red = [(l, h) for l, h, d in con.execute(
        "select layer, head, mean_delta from ax_head_ablate_sum "
        "order by mean_delta asc")]
    nec = [(l, h) for l, h, d in con.execute(
        "select layer, head, mean_delta from ax_head_ablate_sum "
        "order by mean_delta desc")]
    neg = [(l, h) for l, h, d in con.execute(
        "select layer, head, mean_delta from ax_head_ablate_sum "
        "where mean_delta < 0 order by mean_delta asc")]
    allh = [(l, h) for l in range(C.L) for h in range(C.H)]
    rnd = random.Random(0).sample([p for p in allh if p not in set(neg)], len(neg))
    C.log(f"[atlas] {len(neg)} heads with mean_delta<0 (of {len(allh)}), "
          f"random control {len(rnd)}, necessary control {len(nec[:len(neg)])}")
    return red, nec, neg, rnd


def conditions(model, b, sets):
    red, nec, neg, rnd = sets
    conds = [("base", None)]
    for a in (0.5, 0.6, 0.75, 0.85, 0.9):
        conds.append((f"redall_x{a}_last",
                      lambda a=a: head_hook(model, b, neg, a, "last")))
    for k in (16, 64, len(neg)):
        conds.append((f"red{k}_x0.75_last",
                      lambda k=k: head_hook(model, b, red[:k], 0.75, "last")))
    conds.append((f"rnd{len(neg)}_x0.75_last",
                  lambda: head_hook(model, b, rnd, 0.75, "last")))
    conds.append((f"nec{len(neg)}_x0.75_last",
                  lambda: head_hook(model, b, nec[:len(neg)], 0.75, "last")))
    conds.append(("redall_x1.0_last",
                  lambda: head_hook(model, b, neg, 1.0, "last")))
    return conds


def run_set(model, b, tok, conds):
    out = {}
    for name, make in conds:
        handles = make() if make else []
        out[name] = evaluate(model, b, tok)
        for h in handles:
            h.remove()
    return out


def summarize(b, res):
    rows = []
    base = res["base"]
    for name, r in res.items():
        d = r["nll"] - base["nll"]
        rows.append(dict(
            cond=name, n=b.B, nll=float(r["nll"].mean()),
            acc=float(r["acc"].mean()), margin=float(r["margin"].mean()),
            d_nll=float(d.mean()),
            se=float(d.std(unbiased=False) / b.B ** 0.5),
            wins=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum())))
    return rows


def text_bits(model, tok, pairs, alpha, chunks=2, seq=512):
    """Bits/token on ordinary text; the hook touches only each chunk's last
    position, which is excluded from the loss, so this is a scope control."""
    ids = C.text_ids(tok, chunks * seq)
    items = [dict(task="w", prompt="", ids=ids[s:s + seq], target=0, foil=0)
             for s in range(0, chunks * seq, seq)]
    b = C.Batch(items)
    x = torch.tensor([it["ids"] for it in items],
                     device=next(model.parameters()).device)
    hs = head_hook(model, b, pairs, alpha, "last") if pairs else []
    with torch.no_grad():
        lg = model(input_ids=x, use_cache=False).logits.float()
    lp = torch.log_softmax(lg[:, :-1], -1)
    tgt = x[:, 1:]
    bits = -lp.gather(-1, tgt[..., None]).squeeze(-1).sum() / math.log(2) / tgt.numel()
    for h in hs:
        h.remove()
    return float(bits)


def battery_items(tok, con):
    """The atlas battery itself (fit data, not evidence of generalisation;
    reported only to show the intervention does not regress where the
    redundancy ranking came from)."""
    out = []
    for fam, prompt, tgt, foil in con.execute(
            "select family, prompt, target, foil from pairs12 order by family, idx"):
        out.append(dict(task=fam, prompt=prompt,
                        ids=tok.encode(prompt, add_special_tokens=False),
                        target=tgt, foil=foil))
    return out


def alt_items(tok):
    """Same entities, different templates: a template-transfer check only."""
    out = []
    for tmpl, rows in (("The capital city of {} is", STATES),
                       ("The symbol of {} is", SYMBOLS),
                       ("{}'s capital is", STATES)):
        for a, b in rows:
            t = tok.encode(" " + b, add_special_tokens=False)
            if len(t) != 1:
                continue
            prompt = tmpl.format(a)
            out.append(dict(task="alt", prompt=prompt,
                            ids=tok.encode(prompt, add_special_tokens=False),
                            target=t[0], foil=t[0]))
    return out


def dynamic_hook(model, pairs, alpha):
    """Scale the listed heads at whatever the current last position is; used
    only by --demo so a greedy continuation can be shown."""
    by_layer = {}
    for l, h in pairs:
        by_layer.setdefault(l, []).append(h)
    hs = []
    for l, heads in by_layer.items():
        def hook(mod, inp, heads=heads):
            x = inp[0].clone()
            for h in heads:
                sl = slice(h * C.DH, (h + 1) * C.DH)
                x[:, -1, sl] = x[:, -1, sl] * alpha
            return (x,)

        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    return hs


def demo(model, tok, neg, alpha):
    for p in ("The capital of Texas is", "The capital of Vermont is",
              "The capital of France is", "The chemical symbol for gold is"):
        ids = tok.encode(p, add_special_tokens=False)
        x = torch.tensor([ids], device=next(model.parameters()).device)
        for name, pairs in (("base", []), (f"x{alpha}", neg)):
            hs = dynamic_hook(model, pairs, alpha) if pairs else []
            with torch.no_grad():
                out = model.generate(input_ids=x, max_new_tokens=6, do_sample=False,
                                     pad_token_id=tok.eos_token_id, use_cache=True)
            for h in hs:
                h.remove()
            C.log(f"[demo] {p!r:34s} {name:5s} -> {tok.decode(out[0][len(ids):])!r}")


def main():
    t0 = time.time()
    prev = None
    if "--check" in sys.argv:
        prev = json.loads(OUT.read_text(encoding="utf-8"))
    tok, model = C.load_model()
    con = C.db_open()
    items, dev, ev = build_items(tok)
    b_all, b_dev, b_ev = C.Batch(items), C.Batch(dev), C.Batch(ev)
    sets = atlas_sets(con)

    res_dev = run_set(model, b_dev, tok, conditions(model, b_dev, sets))
    dev_rows = summarize(b_dev, res_dev)
    sel = [r for r in dev_rows if r["cond"].startswith("redall_x")
           and r["cond"] != "redall_x1.0_last"]
    sel.sort(key=lambda r: (r["nll"], -r["wins"]))
    C.log(f"[dev] {len(dev_rows)} conditions on {b_dev.B} prompts")
    C.log(f"[dev] {'condition':22s} {'nll':>8s} {'d_nll':>8s} {'se':>6s} {'wins':>7s} {'acc':>5s}")
    for r in sorted(dev_rows, key=lambda r: r["nll"]):
        C.log(f"[dev] {r['cond']:22s} {r['nll']:8.4f} {r['d_nll']:+8.4f} "
              f"{r['se']:6.4f} {r['wins']:3d}/{r['n']:<3d} {r['acc']:5.3f}")
    best = sel[0]["cond"]
    C.log(f"[dev] chosen on dev only (redall_x* family): {best}")

    res_all = run_set(model, b_all, tok, conditions(model, b_all, sets))
    all_rows = {r["cond"]: r for r in summarize(b_all, res_all)}
    conds_ev = [c for c in conditions(model, b_ev, sets) if c[0] in ("base", best)]
    res_eval = run_set(model, b_ev, tok, conds_ev)
    eval_rows = {r["cond"]: r for r in summarize(b_ev, res_eval)}

    ident = abs(all_rows["redall_x1.0_last"]["nll"] - all_rows["base"]["nll"])
    C.log(f"[sanity] identity hook equals base: max |d_nll| {ident:.2e}")
    for tag, rows in (("dev", {r["cond"]: r for r in dev_rows}),
                      ("eval", eval_rows), ("all", all_rows)):
        r = rows[best]
        C.log(f"[{tag:4s}] base nll {rows['base']['nll']:.4f} acc "
              f"{rows['base']['acc']:.3f} | {best} nll {r['nll']:.4f} "
              f"d {r['d_nll']:+.4f} +- {r['se']:.4f} wins {r['wins']}/{r['n']} "
              f"acc {r['acc']:.3f}")
    for name in ("rnd170_x0.75_last", "nec170_x0.75_last"):
        r = all_rows[name]
        C.log(f"[ctrl] {name:22s} nll {r['nll']:.4f} d {r['d_nll']:+.4f} "
              f"wins {r['wins']}/{r['n']} acc {r['acc']:.3f}")
    for k in (16, 64, len(sets[2])):
        r = all_rows[f"red{k}_x0.75_last"]
        C.log(f"[size] red{k:<4d} nll {r['nll']:.4f} d {r['d_nll']:+.4f} "
              f"wins {r['wins']}/{r['n']}")

    if "--demo" in sys.argv:
        demo(model, tok, sets[2], 0.6)
    bits_base = text_bits(model, tok, [], 1.0)
    bits_cond = text_bits(model, tok, sets[2], 0.75)
    C.log(f"[scope] ordinary-text bits/token: base {bits_base:.6f} | {best} "
          f"{bits_cond:.6f} (hook touches only the final, non-scored position)")

    # secondary checks: the atlas fit battery, and other templates
    b_bat = C.Batch(battery_items(tok, con))
    res_bat = run_set(model, b_bat, tok,
                      [c for c in conditions(model, b_bat, sets)
                       if c[0] in ("base", best)])
    bat_rows = {r["cond"]: r for r in summarize(b_bat, res_bat)}
    b_alt = C.Batch(alt_items(tok))
    res_alt = run_set(model, b_alt, tok,
                      [c for c in conditions(model, b_alt, sets)
                       if c[0] in ("base", best)])
    alt_rows = {r["cond"]: r for r in summarize(b_alt, res_alt)}
    for tag, rows in (("battery", bat_rows), ("alt", alt_rows)):
        r = rows[best]
        C.log(f"[{tag:7s}] n={r['n']} base nll {rows['base']['nll']:.4f} acc "
              f"{rows['base']['acc']:.3f} | {best} nll {r['nll']:.4f} "
              f"d {r['d_nll']:+.4f} wins {r['wins']}/{r['n']} acc {r['acc']:.3f}")

    per = []
    for i, it in enumerate(items):
        per.append(dict(prompt=it["prompt"], target=it["answer"],
                        base=round(float(res_all["base"]["nll"][i]), 4),
                        cond=round(float(res_all[best]["nll"][i]), 4),
                        delta=round(float(res_all[best]["nll"][i]
                                          - res_all["base"]["nll"][i]), 4),
                        base_top=res_all["base"]["top"][i],
                        cond_top=res_all[best]["top"][i],
                        acc_base=int(res_all["base"]["acc"][i]),
                        acc_cond=int(res_all[best]["acc"][i])))
    out = dict(
        metric="mean NLL of the correct single-token answer at the final position",
        metric_note="NLL_i = -log softmax(logits_i[last])[target_i]; lower is better",
        split="index parity: odd=dev (alpha selection), even=eval (confirm)",
        n_items=len(items), n_dev=len(dev), n_eval=len(ev), chosen=best,
        redundant_heads=[list(p) for p in sets[2]],
        dev=dev_rows, all=list(all_rows.values()),
        eval=list(eval_rows.values()), per_prompt=per,
        battery=bat_rows, alt_template=alt_rows,
        text_bits=dict(base=bits_base, cond=bits_cond),
        atlas_top_redundant=con.execute(
            "select layer, head, mean_delta from ax_head_ablate_sum "
            "order by mean_delta asc limit 8").fetchall(),
        atlas_top_necessary=con.execute(
            "select layer, head, mean_delta from ax_head_ablate_sum "
            "order by mean_delta desc limit 5").fetchall(),
        seconds=round(time.time() - t0, 1))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    C.log(f"[out] {OUT}")
    d = all_rows[best]["d_nll"]
    C.log(f"[verdict] {best}: full-set mean NLL {all_rows['base']['nll']:.4f} -> "
          f"{all_rows[best]['nll']:.4f} ({d:+.4f} nats), "
          f"eval-only {eval_rows['base']['nll']:.4f} -> {eval_rows[best]['nll']:.4f} "
          f"({eval_rows[best]['d_nll']:+.4f})")
    C.log(f"[time] {time.time()-t0:.1f}s")

    if prev is not None:
        saved = prev
        bad = []
        for tag in ("dev", "eval", "all"):
            cur = {r["cond"]: r for r in out[tag]}
            old = {r["cond"]: r for r in saved[tag]}
            for name, row in cur.items():
                if name not in old or abs(row["nll"] - old[name]["nll"]) > 1e-9:
                    bad.append((tag, name))
        for i, p in enumerate(out["per_prompt"]):
            if abs(p["base"] - saved["per_prompt"][i]["base"]) > 1e-6 or \
               abs(p["cond"] - saved["per_prompt"][i]["cond"]) > 1e-6:
                bad.append(("per_prompt", i))
        C.log(f"[check] saved {saved['chosen']} / rerun {out['chosen']}")
        C.log(f"[check] mismatches: {bad if bad else 'none'}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
