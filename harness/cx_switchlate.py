"""Level 11a: are the late specialists real orthogonal knobs?

Part 6 found that the automated switchability probe (cx_atlas12.py --stage switch)
picks the top-DLA head, and that head is L0 in every family -- the writer of the
answer token's own embedding, not the circuit. So the probe answered a question
nobody asked. This stage asks the intended question instead: take the *late*
heads that Part 6's head_profile12 put on top of each family, scale their W_O
write by 0.5x / 2x / 4x, and see which families move.

Each scaled head is paired with a norm-matched control head (same layer, or the
head anywhere whose mean |write| at the answer position is closest) scaled the
same way, so a gain effect cannot be confused with a generic perturbation of a
head that happens to be large.

table switch_late: family, layer, head, scale, metric, frac, ctrl_layer, ctrl_head,
                   ctrl_metric, ctrl_frac, base, base_frac

python harness/cx_switchlate.py [--heads L25H5,L24H1,...] [--scales 0.5,2,4]
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_atlas12 as A

DEFAULT_HEADS = "L25H5,L24H1,L26H0,L20H13,L20H2"


def parse_head(s):
    l, h = s.split("H")
    return int(l[1:]), int(h)


def answer_norms(model, batch):
    """Mean |head write| at the answer position, per (layer, head)."""
    ar, p = batch.ar, batch.last
    acts = {}
    hs = [layer.self_attn.o_proj.register_forward_pre_hook(
        lambda m, i, l=l: acts.__setitem__(l, i[0].detach()[ar, p].view(batch.B, C.H, C.DH)))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        C.run(model, batch)
    for x in hs:
        x.remove()
    return torch.stack([acts[l].abs().mean((0, 2)) for l in range(C.L)])  # (L,H)


@torch.no_grad()
def scaled_metric(model, batch, layer, head, k):
    W = model.model.layers[layer].self_attn.o_proj.weight
    s = slice(head * C.DH, (head + 1) * C.DH)
    orig = W.data[:, s].clone()
    W.data[:, s] = orig * k
    m = C.metrics(model, batch)
    W.data[:, s] = orig
    return m


def main():
    heads = [parse_head(s) for s in (C.next_arg("--heads") or DEFAULT_HEADS).split(",")]
    scales = [float(s) for s in (C.next_arg("--scales") or "0.5,2,4").split(",")]
    # without this, a head's nearest neighbour by write norm is often another head in
    # the same list, so the two become each other's control and the comparison is
    # circular (L25H5 vs L26H0 did exactly that on the first run).
    excl_named = C.next_arg("--exclude-named") is not None
    tag = C.next_arg("--tag")
    tname = "switch_late" + (f"_{tag}" if tag else "")
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = A.load_pairs(con, tok)

    con.execute(f"DROP TABLE IF EXISTS {tname}")
    con.execute(f"CREATE TABLE {tname} (family TEXT, layer INT, head INT, scale REAL, metric REAL, "
                "frac REAL, ctrl_layer INT, ctrl_head INT, ctrl_metric REAL, ctrl_frac REAL, "
                "base REAL, base_frac REAL)")
    rows = []

    # norm-matched control per scaled head, computed once on the union of families
    allb = C.Batch([e for f in A.FAMS if f in pairs for e in pairs[f][:8]])
    na = answer_norms(model, allb)
    ctrl = {}
    for (l, h) in heads:
        t = float(na[l, h])
        banned = set(heads) if excl_named else set()
        cand = [(abs(float(na[l2, hh]) - t), l2, hh) for l2 in range(C.L) for hh in range(C.H)
                if (l2, hh) != (l, h) and (l2, hh) not in banned]
        _, cl, ch = min(cand)
        ctrl[(l, h)] = (cl, ch)
        C.log(f"[sl] L{l}H{h} mean|write| {t:.3f} -> ctrl L{cl}H{ch} {float(na[cl, ch]):.3f}")

    for fam in A.FAMS:
        if fam not in pairs:
            continue
        b = C.Batch(pairs[fam])
        met = C.metrics(model, b)
        base, base_frac = float(met.mean()), float((met > 0).float().mean())
        for (l, h) in heads:
            cl, ch = ctrl[(l, h)]
            for k in scales:
                m = scaled_metric(model, b, l, h, k)
                mc = scaled_metric(model, b, cl, ch, k)
                rows.append((fam, l, h, k, float(m.mean()), float((m > 0).float().mean()),
                             cl, ch, float(mc.mean()), float((mc > 0).float().mean()),
                             base, base_frac))
            line = " ".join(f"{k}x {rows[-len(scales)+i][4]:+.2f}"
                            for i, k in enumerate(scales))
            cline = " ".join(f"{k}x {rows[-len(scales)+i][8]:+.2f}"
                             for i, k in enumerate(scales))
            C.log(f"[sl] {fam:13s} L{l}H{h} base {base:+.2f} | gain {line} | ctrl {cline}")
        con.executemany(f"INSERT INTO {tname} VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        rows.clear()
        con.commit()
    C.log(f"[sl] done -> {C.DB}")


if __name__ == "__main__":
    main()
