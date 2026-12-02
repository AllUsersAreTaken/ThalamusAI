"""Level 11b: why does negation settle at L7 when every other family needs L15-L27?

Part 6's patch2d says the negation decision is already recoverable from the clean
residual by layer 7 (the earliest family by 10-17 layers), and that its strongest
neuron clamp is also the strongest of the twelve (-0.177 nats). Two mechanisms
could produce that:

  A. an early head reads the `very`/`not` token at its own position and writes the
     polarity somewhere the rest of the stack can read it; or
  B. an early MLP turns the token into a polarity feature.

Both are tested position-locally, which is the part cx_atlas12.py never did: every
ablation here touches one position of one layer, so a whole-layer effect cannot be
mistaken for a single-token one.

stages (each writes its own table):
  flip   zero every head's write at the flipped token, one (layer, head) at a time
  ans    the same at the answer position, for contrast
  layer  zero all head writes / the whole MLP write at one position of one layer
  guard  identity checks: unmodified run reproduces base; zero-width mask is a no-op

tables head_pos_ablate (family, layer, head, pos, base, metric, delta)
       layer_pos_ablate (family, layer, pos, kind, base, metric, delta)

python harness/cx_negautopsy.py [--stage all] [--families negation,factual,override]
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_atlas12 as A


@torch.no_grad()
def head_ablate(model, batch, layer, head, pos):
    """Zero head `head` of `layer` at the single position tensor `pos`."""
    ar = batch.ar

    def hook(mod, inp):
        x = inp[0].clone()
        s = slice(head * C.DH, (head + 1) * C.DH)
        x[ar, pos, s] = 0
        return (x,)

    hd = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook)
    m = C.metrics(model, batch)
    hd.remove()
    return m


@torch.no_grad()
def layer_ablate(model, batch, layer, pos, kind):
    ar = batch.ar

    def hook(mod, inp):
        x = inp[0].clone()
        if kind == "heads":
            x[ar, pos, :] = 0
        else:
            x[ar, pos, :] = 0
        return (x,)

    mod = model.model.layers[layer].self_attn.o_proj if kind == "heads" else model.model.layers[layer].mlp.down_proj
    hd = mod.register_forward_pre_hook(hook)
    m = C.metrics(model, batch)
    hd.remove()
    return m


def stage_heads(model, con, fam, ents, pos_name):
    b = C.Batch(ents)
    base_m = C.metrics(model, b)
    base = float(base_m.mean())
    flip_t = torch.tensor([e["flip"] for e in ents], device="cuda")
    pos = flip_t if pos_name == "flip" else b.last
    rows = []
    for l in range(C.L):
        for h in range(C.H):
            m = head_ablate(model, b, l, h, pos)
            rows.append((fam, l, h, pos_name, base, float(m.mean()), float((base_m - m).mean())))
        if l % 7 == 0:
            top = max(range(C.H), key=lambda h: abs(rows[-C.H + h][6]))
            C.log(f"[{pos_name}] {fam} L{l:2d} worst head H{top} delta {rows[-C.H + top][6]:+.3f}")
    con.executemany("INSERT INTO head_pos_ablate VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    best = max(rows, key=lambda r: abs(r[6]))
    C.log(f"[{pos_name}] {fam}: base {base:+.2f} | largest single-head write at {pos_name}: "
          f"L{best[1]}H{best[2]} delta {best[6]:+.3f}")


def stage_layers(model, con, fam, ents):
    b = C.Batch(ents)
    base_m = C.metrics(model, b)
    base = float(base_m.mean())
    flip_t = torch.tensor([e["flip"] for e in ents], device="cuda")
    rows = []
    for pos_name, pos in (("flip", flip_t), ("ans", b.last)):
        for kind in ("heads", "mlp"):
            for l in range(C.L):
                m = layer_ablate(model, b, l, pos, kind)
                rows.append((fam, l, pos_name, kind, base, float(m.mean()), float((base_m - m).mean())))
        C.log(f"[layer] {fam} {pos_name} done")
    con.executemany("INSERT INTO layer_pos_ablate VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    for pos_name in ("flip", "ans"):
        for kind in ("heads", "mlp"):
            sub = [r for r in rows if r[2] == pos_name and r[3] == kind]
            best = max(sub, key=lambda r: abs(r[6]))
            C.log(f"[layer] {fam} {pos_name} {kind}: base {base:+.2f} | strongest L{best[1]} "
                  f"delta {best[6]:+.3f}")


@torch.no_grad()
def stage_norms(model, con, fam, ents):
    """Mean |write| per head and per MLP at both positions.

    A single-position ablation delta is not interpretable on its own: zeroing a large
    write moves any metric. Storing the write norm lets delta be read per unit of
    write instead of as a raw number. head = -1 rows are the MLP of that layer.
    """
    b = C.Batch(ents)
    flip_t = torch.tensor([e["flip"] for e in ents], device="cuda")
    ar = b.ar
    rows = []
    for pos_name, pos in (("flip", flip_t), ("ans", b.last)):
        hcap, mcap = {}, {}
        hs = [layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l=l: hcap.__setitem__(l, i[0].detach()[ar, pos].view(b.B, C.H, C.DH)))
            for l, layer in enumerate(model.model.layers)]
        ms = [layer.mlp.down_proj.register_forward_pre_hook(
            lambda m, i, l=l: mcap.__setitem__(l, i[0].detach()[ar, pos]))
            for l, layer in enumerate(model.model.layers)]
        C.run(model, b)
        for h in hs + ms:
            h.remove()
        for l in range(C.L):
            hn = hcap[l].abs().mean((0, 2))
            rows += [(fam, l, h, pos_name, float(hn[h])) for h in range(C.H)]
            rows.append((fam, l, -1, pos_name, float(mcap[l].abs().mean())))
    con.executemany("INSERT INTO pos_norms VALUES (?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[norm] {fam}: {len(rows)} rows")


def guard(model, con, fam, ents):
    b = C.Batch(ents)
    m1 = C.metrics(model, b)
    m2 = C.metrics(model, b)
    d = float((m1 - m2).abs().max())
    ar = b.ar

    def noop(mod, inp):
        x = inp[0].clone()
        x[ar, b.last, 0:0] = 0
        return (x,)

    hd = model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(noop)
    m3 = C.metrics(model, b)
    hd.remove()
    d2 = float((m1 - m3).abs().max())
    C.log(f"[guard] {fam}: repeat run {d:.1e} | zero-width mask {d2:.1e}")
    assert d < 1e-6 and d2 < 1e-6, f"{fam}: harness not deterministic"


def main():
    stage = C.next_arg("--stage") or "all"
    fams = (C.next_arg("--families") or "negation,factual,override").split(",")
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = A.load_pairs(con, tok)
    con.execute("CREATE TABLE IF NOT EXISTS head_pos_ablate (family TEXT, layer INT, head INT, pos TEXT, "
                "base REAL, metric REAL, delta REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS layer_pos_ablate (family TEXT, layer INT, pos TEXT, "
                "kind TEXT, base REAL, metric REAL, delta REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS pos_norms (family TEXT, layer INT, head INT, pos TEXT, "
                "mean_abs REAL)")
    con.commit()
    for fam in fams:
        if fam not in pairs:
            continue
        ents = pairs[fam]
        guard(model, con, fam, ents)
        if stage in ("flip", "all"):
            con.execute("DELETE FROM head_pos_ablate WHERE family=? AND pos='flip'", (fam,))
            con.commit()
            stage_heads(model, con, fam, ents, "flip")
        if stage in ("ans", "all"):
            con.execute("DELETE FROM head_pos_ablate WHERE family=? AND pos='ans'", (fam,))
            con.commit()
            stage_heads(model, con, fam, ents, "ans")
        if stage in ("layer", "all"):
            con.execute("DELETE FROM layer_pos_ablate WHERE family=?", (fam,))
            con.commit()
            stage_layers(model, con, fam, ents)
        if stage in ("norm", "all"):
            con.execute("DELETE FROM pos_norms WHERE family=?", (fam,))
            con.commit()
            stage_norms(model, con, fam, ents)
    C.log(f"[na] stage {stage} done -> {C.DB}")


if __name__ == "__main__":
    main()
