"""Part 26 -- where is the numerical-comparison decision written, and by which heads?

Part 25 ranked this cell first for localization: `Question: Is 83 larger than 47?
Answer:` with the Yes/No readout, mirrored so every ordering has its opposite gold,
0.995 at 4-shot and 0.750 at 0-shot on a balanced pool, one token out.  The speaker
battery's threshold-only ceiling was 0.780 and its trigger was a lexical role
marker; this cell has neither problem.

Three stages, cheapest first, all on the frozen checkpoint:

  read    one pass over the pool with capture: logit lens at every layer, and exact
          last-position direct logit attribution (DLA) per head.  The final RMSNorm
          is homogeneous, so logit_yes - logit_no = u . x with x the residual before
          the norm and u = (w_yes - w_no) * gain / rms.  Every head's write
          c = W_O[:, head] a_head contributes exactly u . c, so the attribution is
          additive and checkable: embedding + all heads + all MLP neurons must
          reproduce the margin (asserted and stored).

  ablate  zero each head's write at the read position only (its o_proj input
          slice), one forward per head, and read the change in accuracy and in the
          margin.  Last-position-only ablation touches nothing the prompt encoding
          depends on.

  joint   ablate the shortlist all at once, against matched random head sets, on
          both conditions.  A real readout circuit should break under the
          shortlist and survive the controls.

Mirrored pairs set the statistic.  A head that carries the truth of the claim must
write + for gold-Yes items and - for gold-No items, so mean DLA cancels over a
mirrored pool; heads are ranked by `align = mean(DLA * s)`, s = +1/-1 by gold.

  python harness/cx_cmp.py --stage read --n 100 --shots 4
  python harness/cx_cmp.py --stage ablate --layers 0-13
  python harness/cx_cmp.py --stage ablate --layers 14-27
  python harness/cx_cmp.py --stage joint --heads 14.3,20.7 --shots 4
"""

from __future__ import annotations

import json
import random
import sqlite3
import time

import torch

import cx_common as C
import cx_triage as T

D, H, DH, L = C.D, C.H, C.DH, C.L


def pool(tok, n, shots, cell="e_gt"):
    its, yes, no = T.build(tok, n, shots)
    return [it for it in its if it["cell"] == cell], yes, no


def batched(items, device="cuda"):
    B, Tm = len(items), max(len(it["ids"]) for it in items)
    ids = torch.full((B, Tm), C.EOS, dtype=torch.long, device=device)
    mask = torch.zeros((B, Tm), dtype=torch.long, device=device)
    last = torch.zeros(B, dtype=torch.long, device=device)
    for i, it in enumerate(items):
        s = it["ids"]
        ids[i, : len(s)] = torch.tensor(s, device=device)
        mask[i, : len(s)] = 1
        last[i] = len(s) - 1
    return ids, mask, last


def acc_of(ms, items, yes):
    return sum(1 for x, it in zip(ms, items) if (x > 0) == (it["gold"] == yes)) / len(items)


def truth_aligned(ms, base, items, yes):
    """Mean drop in the gold-signed margin: the sensitive readout at a ceiling.

    s = +1 when the claim is true, -1 when false; a head that carries the answer
    lowers s * margin when ablated, even if no item crosses the Yes/No cut.
    """
    d = [((1.0 if it["gold"] == yes else -1.0) * (m - b)) for m, b, it in zip(ms, base, items)]
    return sum(d) / len(d)


def _zeroer(model, heads):
    """Install pre-hooks zeroing the listed heads' writes at each item's read position."""
    def make(ids, mask, last):
        hs = []
        for layer, head in heads:
            def pre(mod, args, head=head):
                x = args[0].clone()
                x[torch.arange(x.shape[0], device=x.device), last,
                  head * DH:(head + 1) * DH] = 0
                return (x,)
            hs.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(pre))

        class Bag(list):
            def remove(self):
                for h in self:
                    h.remove()

        return Bag(hs)
    return make


@torch.no_grad()
def margins(model, items, yes, no, heads=None, chunk=50):
    """Yes-No margin at each item's last real token, optionally ablating `heads`."""
    make = _zeroer(model, heads) if heads else None
    out = []
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, last = batched(sub)
        h = make(ids, mask, last) if make else None
        try:
            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        finally:
            if h is not None:
                h.remove()
        ar = torch.arange(len(sub), device="cuda")
        out += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
    return out


# ---------------------------------------------------------------- read


@torch.no_grad()
def read(model, items, yes, no, chunk=16):
    """Lens + exact DLA in one pass."""
    w = (model.model.embed_tokens.weight[yes] - model.model.embed_tokens.weight[no]).detach()
    gn = model.model.norm.weight.detach()
    E = model.model.embed_tokens.weight

    wv = (model.model.embed_tokens.weight[yes] - model.model.embed_tokens.weight[no]).detach()
    raw = [[] for _ in range(L)]
    xcap, acap = {}, {}
    dla = torch.zeros(L, len(items), H)
    emb = torch.zeros(len(items))
    mlp_sum = torch.zeros(len(items))
    base = []
    handles = []
    for l, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda mod, inp, l=l: xcap.__setitem__(l, inp[0])))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda mod, inp, l=l: acap.__setitem__(l, inp[0])))
        handles.append(layer.register_forward_hook(
            lambda mod, inp, out, l=l: raw[l].append(out[0] if isinstance(out, tuple) else out)))

    lens = [[] for _ in range(L)]
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, last = batched(sub)
        ar = torch.arange(len(sub), device="cuda")
        lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        base += (lg[ar, last, yes] - lg[ar, last, no]).tolist()
        hs = []
        for l in range(L):
            # The lens reads the layer's output; the yes/no margin is the normed
            # state against the two embedding rows, which is the whole lm_head read.
            h = raw[l].pop(0)[ar, last]
            hs.append(h)
            hn = model.model.norm(h.unsqueeze(1))[:, 0]
            lens[l] += (hn * wv).sum(-1).tolist()
        # The final norm's input is exactly the last decoder layer's output; using
        # it avoids a hook on model.norm, which the lens itself calls.
        xp = hs[L - 1]
        rms = (xp.pow(2).mean(-1) + model.config.rms_norm_eps).sqrt()
        u = (w * gn) / rms[:, None]
        emb[i:i + chunk] = (u * E[ids[ar, last]]).sum(-1).cpu()
        for l, layer in enumerate(model.model.layers):
            xh = xcap[l][ar, last].view(len(sub), H, DH)
            wo = layer.self_attn.o_proj.weight.detach().view(D, H, DH)
            c = torch.einsum("bhd,ohd->bho", xh, wo)
            dla[l, i:i + chunk] = torch.einsum("bo,bho->bh", u, c).cpu()
            wd = layer.mlp.down_proj.weight.detach()
            mlp_sum[i:i + chunk] += ((u @ wd) * acap[l][ar, last]).sum(-1).cpu()
    for h in handles:
        h.remove()

    met = torch.tensor(base)
    gap = float((emb + dla.sum((0, 2)) + mlp_sum - met).abs().max())
    s = torch.tensor([1.0 if it["gold"] == yes else -1.0 for it in items])
    align = (dla * s.view(1, -1, 1)).mean(1)
    absd = dla.abs().mean(1)
    return dict(
        n=len(items), base=base, gap=gap,
        lens={l: dict(margin=sum(lens[l]) / len(items), acc=acc_of(lens[l], items, yes))
              for l in range(L)},
        heads={f"{l}.{h}": dict(align=float(align[l, h]), absdla=float(absd[l, h]))
               for l in range(L) for h in range(H)},
    )


# ---------------------------------------------------------------- main


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 100)
    if C.next_arg("--smoke") is not None:
        n = 20
    shots = int(C.next_arg("--shots") or 4)
    stage = C.next_arg("--stage") or "read"
    cell = C.next_arg("--cell") or "e_gt"
    items, yes, no = pool(tok, n, shots, cell)
    model.eval()
    C.log(f"[cmp] stage={stage} cell={cell} shots={shots} n={len(items)} yes={yes} no={no}")

    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS cmp_local (stage TEXT, layer INT, head INT, shots INT, "
                "n INT, acc REAL, margin REAL, align REAL, absdla REAL)")

    if stage == "read":
        t0 = time.time()
        out = read(model, items, yes, no)
        C.log(f"[cmp] base acc {acc_of(out['base'], items, yes):.3f} mean margin "
              f"{sum(out['base']) / len(items):+.3f} in {time.time() - t0:.0f}s")
        C.log(f"[cmp] DLA identity emb+heads+mlp vs margin: max|gap| {out['gap']:.3e}")
        for l in range(L):
            C.log(f"[cmp] lens L{l:02d} acc {out['lens'][l]['acc']:.3f} "
                  f"margin {out['lens'][l]['margin']:+.3f}")
        for k, v in sorted(out["heads"].items(), key=lambda kv: -abs(kv[1]["align"]))[:20]:
            C.log(f"[cmp] DLA {k:6s} align {v['align']:+.4f} |dla| {v['absdla']:.4f}")
        con.execute("DELETE FROM cmp_local WHERE stage IN ('lens','dla') AND shots=?", (shots,))
        for l in range(L):
            con.execute("INSERT INTO cmp_local VALUES (?,?,?,?,?,?,?,?,?)",
                        ("lens", l, None, shots, len(items), out["lens"][l]["acc"],
                         out["lens"][l]["margin"], None, None))
            for h in range(H):
                v = out["heads"][f"{l}.{h}"]
                con.execute("INSERT INTO cmp_local VALUES (?,?,?,?,?,?,?,?,?)",
                            ("dla", l, h, shots, len(items), None, None, v["align"], v["absdla"]))
        con.commit()
        p = C.ROOT / "logs" / f"cx_cmp_read_{cell}_s{shots}_n{len(items)}.json"
        p.write_text(json.dumps(out, indent=1))
        C.log(f"[cmp] -> {p.relative_to(C.ROOT)}")
        return

    base = margins(model, items, yes, no)
    bacc = acc_of(base, items, yes)
    C.log(f"[cmp] baseline acc {bacc:.3f} mean margin {sum(base) / len(base):+.3f}")

    if stage == "ablate":
        lo, hi = (int(x) for x in (C.next_arg("--layers") or "0-27").split("-"))
        t0 = time.time()
        con.execute("DELETE FROM cmp_local WHERE stage='ablate' AND shots=? AND layer BETWEEN ? AND ?",
                    (shots, lo, hi))
        rows = []
        for l in range(lo, hi + 1):
            for h in range(H):
                ms = margins(model, items, yes, no, heads=[(l, h)])
                d = [x - b for x, b in zip(ms, base)]
                a = acc_of(ms, items, yes)
                dabs = sum(abs(x) for x in d) / len(d)
                rows.append((l, h, a, a - bacc, dabs))
                con.execute("INSERT INTO cmp_local VALUES (?,?,?,?,?,?,?,?,?)",
                            ("ablate", l, h, shots, len(items), a, dabs, None, None))
            C.log(f"[cmp] ablate L{l:02d} done {time.time() - t0:.0f}s")
        con.commit()
        rows.sort(key=lambda r: (r[2], -r[4]))
        for r in rows[:15]:
            C.log(f"[cmp] worst L{r[0]:02d}.{r[1]:02d} acc {r[2]:.3f} ({r[3]:+.3f}) mean|d| {r[4]:.3f}")
        p = C.ROOT / "logs" / f"cx_cmp_ablate_{cell}_s{shots}_L{lo}-{hi}.json"
        p.write_text(json.dumps(dict(n=len(items), shots=shots, base=bacc,
                                     rows=[dict(layer=a, head=b, acc=c, dacc=d, dabs=e)
                                           for a, b, c, d, e in rows]), indent=1))
        C.log(f"[cmp] -> {p.relative_to(C.ROOT)}")
        return

    if stage == "patch":
        lo, hi = (int(x) for x in (C.next_arg("--layers") or "0-27").split("-"))
        # capture the state entering each layer at each item's read position
        box = {}
        cap = {l: [None] * len(items) for l in range(L)}
        hs = [model.model.layers[l].register_forward_pre_hook(
            lambda mod, inp, l=l: cap[l].__setitem__(
                slice(*box["sl"]), inp[0][box["ar"], box["last"]].detach().cpu().clone())
        ) for l in range(L)]
        with torch.no_grad():
            for i in range(0, len(items), 50):
                ids, mask, last = batched(items[i:i + 50])
                box.update(sl=(i, i + len(last)), ar=torch.arange(len(last), device="cuda"),
                           last=last)
                model(input_ids=ids, attention_mask=mask, use_cache=False)
        for h in hs:
            h.remove()
        base = margins(model, items, yes, no)
        bacc = acc_of(base, items, yes)
        gold = [it["gold"] for it in items]
        pair = [it["pair"] for it in items]
        mirror, same, oppo = {}, {}, {}
        g = random.Random(5)
        for i in range(len(items)):
            samep = [j for j in range(len(items)) if pair[j] == pair[i] and j != i]
            mirror[i] = samep[0]
            sg = [j for j in range(len(items))
                  if gold[j] == gold[i] and pair[j] != pair[i]]
            same[i] = g.choice(sg)
            og = [j for j in range(len(items)) if gold[j] != gold[i] and pair[j] != pair[i]]
            oppo[i] = g.choice(og)
        C.log(f"[cmp] patch n={len(items)} base acc {bacc:.3f} layers {lo}-{hi}")
        con.execute("DELETE FROM cmp_local WHERE stage='patch' AND shots=? AND layer BETWEEN ? AND ?",
                    (shots, lo, hi))
        out = []
        for l in range(lo, hi + 1):
            row = {}
            for kind, src in (("mirror", mirror), ("samegold", same), ("oppgold", oppo)):
                hit = 0
                for i in range(0, len(items), 50):
                    sub = range(i, min(i + 50, len(items)))
                    ids, mask, last = batched(items[i:sub.stop])
                    nl = torch.stack([cap[l][src[j]] for j in sub]).to("cuda")
                    ar = torch.arange(len(last), device="cuda")

                    def pre(mod, args, nl=nl, last=last):
                        h = args[0].clone()
                        h[ar, last] = nl.to(h.dtype)
                        return (h,)

                    hd = model.model.layers[l].register_forward_pre_hook(pre)
                    try:
                        with torch.no_grad():
                            lg = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
                    finally:
                        hd.remove()
                    m = (lg[ar, last, yes] - lg[ar, last, no]).tolist()
                    hit += sum(1 for j, x in zip(sub, m) if (x > 0) == (gold[src[j]] == yes))
                row[kind] = hit / len(items)
            out.append((l, row["mirror"], row["samegold"], row["oppgold"]))
            con.execute("INSERT INTO cmp_local VALUES (?,?,?,?,?,?,?,?,?)",
                        ("patch", l, None, shots, len(items), row["mirror"], row["samegold"],
                         row["oppgold"], None))
            C.log(f"[cmp] patch L{l:02d} mirror {row['mirror']:.3f} same-gold "
                  f"{row['samegold']:.3f} opp-gold {row['oppgold']:.3f}")
        con.commit()
        p = C.ROOT / "logs" / f"cx_cmp_patch_{cell}_s{shots}_L{lo}-{hi}.json"
        p.write_text(json.dumps(dict(n=len(items), shots=shots, base=bacc,
                                     rows=[dict(layer=a, mirror=b, samegold=c, oppgold=d)
                                           for a, b, c, d in out]), indent=1))
        C.log(f"[cmp] -> {p.relative_to(C.ROOT)}")
        return

    if stage == "layers":
        lo, hi = (int(x) for x in (C.next_arg("--layers") or "0-27").split("-"))
        t0 = time.time()
        rows = []
        con.execute("DELETE FROM cmp_local WHERE stage='layerall' AND shots=? AND layer BETWEEN ? AND ?",
                    (shots, lo, hi))
        for l in range(lo, hi + 1):
            ms = margins(model, items, yes, no, heads=[(l, h) for h in range(H)])
            a = acc_of(ms, items, yes)
            mu = sum(ms) / len(ms)
            al = truth_aligned(ms, base, items, yes)
            rows.append((l, a, mu, al))
            con.execute("INSERT INTO cmp_local VALUES (?,?,?,?,?,?,?,?,?)",
                        ("layerall", l, None, shots, len(items), a, mu, al, None))
            C.log(f"[cmp] layer {l:02d} all-heads acc {a:.3f} ({a - bacc:+.3f}) "
                  f"margin {mu:+.3f} ({mu - sum(base) / len(base):+.3f}) "
                  f"truth-drop {al:+.3f} {time.time() - t0:.0f}s")
        con.commit()
        p = C.ROOT / "logs" / f"cx_cmp_layers_{cell}_s{shots}_L{lo}-{hi}.json"
        p.write_text(json.dumps(dict(n=len(items), shots=shots, base=bacc,
                                     rows=[dict(layer=a, acc=b, margin=c, truth_drop=d)
                                           for a, b, c, d in rows]), indent=1))
        C.log(f"[cmp] -> {p.relative_to(C.ROOT)}")
        return

    if stage == "joint":
        heads = [tuple(int(y) for y in x.split("."))
                 for x in (C.next_arg("--heads") or "").split(",") if x]
        ms = margins(model, items, yes, no, heads=heads)
        a = acc_of(ms, items, yes)
        mu = sum(ms) / len(ms)
        al = truth_aligned(ms, base, items, yes)
        C.log(f"[cmp] joint k={len(heads)} acc {a:.3f} ({a - bacc:+.3f}) "
              f"margin {mu:+.3f} ({mu - sum(base) / len(base):+.3f}) truth-drop {al:+.3f}")
        g = random.Random(11)
        ctrl = []
        for _ in range(5):
            pick = g.sample([(l, h) for l in range(L) for h in range(H)], len(heads))
            mc = margins(model, items, yes, no, heads=pick)
            ctrl.append(acc_of(mc, items, yes))
            C.log(f"[cmp] control acc {acc_of(mc, items, yes):.3f} "
                  f"truth-drop {truth_aligned(mc, base, items, yes):+.3f} {pick}")
        d = dict(n=len(items), shots=shots, heads=heads, base=bacc, joint=a,
                 joint_truth_drop=al, controls=ctrl, ctrl_mean=sum(ctrl) / len(ctrl))
        p = C.ROOT / "logs" / f"cx_cmp_joint_{cell}_s{shots}_k{len(heads)}.json"
        p.write_text(json.dumps(d, indent=1))
        C.log(f"[cmp] -> {p.relative_to(C.ROOT)}")
        return

    raise SystemExit(f"unknown --stage {stage}")


if __name__ == "__main__":
    main()
