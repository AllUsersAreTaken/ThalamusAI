"""Close the atlas holes at edge and neuron resolution, and across a prompt.

Three stages, each writes its own tables and its own wall-clock row, and each
names its exact intervention, interventions per cell and battery in the doc:

  edge    per family x top-8 heads x 5 key positions: exact renormalised
          knockout of one attention edge at the request position,
          (head_out - a * v_j) / (1 - a), which is exactly the model with
          that edge's attention set to zero and the rest renormalised.  One
          forward per cell.  Controls: the same head with its *least* attended
          key knocked out (mass control), a same-layer head whose edge mass at
          the same key is closest to the tested mass (mass-matched head), and
          one no-op identity hook per family.  Per-prompt deltas are stored so
          the doc can check a half split without extra forwards.
  neuron  per family x top-8 neurons (|DLA| at the answer) x 5 distance
          windows and 3 absolute thirds: zero-ablation of that neuron's
          down_proj input column at the window positions, one forward per
          cell.  Plus the realised neuron x token attribution: exact per
          neuron DLA for 6 fixed token pairs, one forward per family.
  pass    across-prompt state: the second prompt of each family measured
          alone, after the previous prompt of the same family, and after a
          prompt of a different family (concatenated pass, no cache), with
          the attention mass the second request position puts on the prefix.

The head and neuron sets are measured earlier at the answer position:
head_profile12 and neuron12.

python harness/cx_atlas_deep.py --stage edge|neuron|pass
"""

from __future__ import annotations

import sqlite3
import time

import torch

import cx_common as C
import cx_atlas_multi as A

HEAD_K = 8           # top heads per family by |DLA| at the answer
NEURON_K = 8          # top neurons per family by rank in neuron12
PAIR_N = 8            # prompts per family in the across-prompt stage
KEYS = ("d0", "d1", "d2", "d3", "sink")
QP = (("self", 0, 0), ("d1", 1, 1), ("d2", 2, 2), ("d3-4", 3, 4), ("d5-8", 5, 8))
THIRDS = 3            # absolute position thirds for the token-position axis


def log_time(con, stage, t0, forwards, note):
    con.execute("CREATE TABLE IF NOT EXISTS atlas_stage_time (stage TEXT, seconds REAL, "
                "forwards INT, note TEXT)")
    con.execute("DELETE FROM atlas_stage_time WHERE stage=?", (stage,))
    con.execute("INSERT INTO atlas_stage_time VALUES (?,?,?,?)",
                (stage, round(time.time() - t0, 1), int(forwards), note))
    con.commit()
    C.log(f"[time] {stage} {time.time()-t0:.0f}s {forwards} forwards")


def heads_of(con, k=HEAD_K):
    out = {}
    for fam, l, h in con.execute(
            "select family,layer,head from (select family,layer,head, "
            "row_number() over (partition by family order by abs(dla) desc) r "
            "from head_profile12) where r<=?", (k,)):
        out.setdefault(fam, []).append((l, h))
    return out


def neurons_of(con, k=NEURON_K):
    out = {}
    for fam, l, n in con.execute(
            "select family,layer,neuron from (select family,layer,neuron, "
            "row_number() over (partition by family order by rank) r "
            "from neuron12) where r<=?", (k,)):
        out.setdefault(fam, []).append((l, n))
    return out


def capture(model, b):
    """Run once; capture v_proj outputs per layer and attentions."""
    vcap = {}
    hs = [layer.self_attn.v_proj.register_forward_hook(
        lambda m, i, o, l=l: vcap.__setitem__(l, o.detach().clone()))
        for l, layer in enumerate(model.model.layers)]
    with torch.no_grad():
        out = C.run(model, b, output_attentions=True)
    for h in hs:
        h.remove()
    return out, vcap


def run_spec(model, b, spec):
    """spec: layer -> (heads (B,), a (B,), vj (B,DH), valid (B,))."""
    hs = []
    for l, (heads, a, vj, valid) in spec.items():
        def hook(mod, inp, l=l, heads=heads, a=a, vj=vj, valid=valid):
            x = inp[0].clone()
            for i in range(b.B):
                if not bool(valid[i]):
                    continue
                p = int(b.last[i])
                h = int(heads[i])
                s = slice(h * C.DH, (h + 1) * C.DH)
                ai = float(a[i])
                x[i, p, s] = (x[i, p, s] - ai * vj[i]) / max(1.0 - ai, 1e-6)
            return (x,)

        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(hook))
    with torch.no_grad():
        m = C.metrics(model, b)
    for h in hs:
        h.remove()
    return m


def key_pos(b, label):
    last = b.last
    return {"d0": last, "d1": last - 1, "d2": last - 2, "d3": last - 3}.get(
        label, torch.zeros_like(last))


def edge_cell(model, b, att, vcap, base, l, h, label):
    ar, last = b.ar, b.last
    j = key_pos(b, label)
    valid = (j >= 0) & (j < b.len.to("cuda"))
    jc = j.clamp(min=0)
    kv = h // (C.H // C.KVH)
    a = att[l][ar, h, last, jc]
    vj = vcap[l][ar, jc, kv * C.DH:(kv + 1) * C.DH]
    m = run_spec(model, b, {l: (torch.full_like(last, h), a, vj, valid)})
    return base - m, a, valid


def stage_edge(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS atlas_edge")
    con.execute("CREATE TABLE atlas_edge (family TEXT, layer INT, head INT, key TEXT, "
                "delta REAL, mass REAL, n INT, nwin INT)")
    con.execute("DROP TABLE IF EXISTS atlas_edge_ctrl")
    con.execute("CREATE TABLE atlas_edge_ctrl (family TEXT, layer INT, head INT, key TEXT, "
                "kind TEXT, delta REAL, mass REAL, n INT)")
    con.execute("DROP TABLE IF EXISTS atlas_edge_pb")
    con.execute("CREATE TABLE atlas_edge_pb (family TEXT, layer INT, head INT, key TEXT, "
                "prompt INT, delta REAL, base REAL, mass REAL)")
    heads = heads_of(con)
    fwd = 0
    for fam, ents in pairs.items():
        b = C.Batch(ents)
        out, vcap = capture(model, b)
        att = [x.float() for x in out.attentions]
        base = b.metric(out.logits.float())
        ar, last, T = b.ar, b.last, b.T
        cols = torch.arange(T, device="cuda")
        rows, ctrl, pb = [], [], []
        for l, h in heads[fam]:
            kv = h // (C.H // C.KVH)
            arow = att[l][ar, h, last, :]                       # (B,T) this head's row
            for label in KEYS:
                d, a, valid = edge_cell(model, b, att, vcap, base, l, h, label)
                fwd += 1
                nwin = int(valid.sum())
                md = float((d * valid).sum() / max(nwin, 1))
                ma = float((a * valid).sum() / max(nwin, 1))
                rows.append((fam, l, h, label, md, ma, b.B, nwin))
                for i in range(b.B):
                    if bool(valid[i]):
                        pb.append((fam, l, h, label, i, float(d[i]),
                                   float(base[i]), float(a[i])))
                # control 1: the same head's least attended valid key
                j = key_pos(b, label)
                cand = arow.clone()
                cand[ar, j.clamp(min=0)] = float("inf")
                cand = torch.where(cols[None] > last[:, None],
                                   torch.full_like(cand, float("inf")), cand)
                jm = cand.argmin(1)
                am = cand[ar, jm]
                vm = vcap[l][ar, jm, kv * C.DH:(kv + 1) * C.DH]
                m = run_spec(model, b, {l: (torch.full_like(last, h), am, vm, valid)})
                fwd += 1
                dm = base - m
                ctrl.append((fam, l, h, label, "minmass",
                             float((dm * valid).sum() / max(nwin, 1)),
                             float((am * valid).sum() / max(nwin, 1)), b.B))
                # control 2: same layer, the head whose mass here matches the tested mass
                jc = j.clamp(min=0)
                row = att[l][ar, :, last, jc]                       # (B,H)
                dist = (row - a[:, None]).abs()
                dist[ar, h] = float("inf")
                h2 = dist.argmin(1)
                a2 = row[ar, h2]
                kv2 = h2 // (C.H // C.KVH)
                v2 = torch.stack([vcap[l][ar[i], int(jc[i]), int(kv2[i]) * C.DH:
                                          (int(kv2[i]) + 1) * C.DH] for i in range(b.B)])
                m = run_spec(model, b, {l: (h2, a2, v2, valid)})
                fwd += 1
                d2 = base - m
                ctrl.append((fam, l, h, label, "randhead",
                             float((d2 * valid).sum() / max(nwin, 1)),
                             float((a2 * valid).sum() / max(nwin, 1)), b.B))
            C.log(f"[edge] {fam:13s} L{l}H{h} "
                  f"{' '.join(f'{r[3]}:{r[4]:+.2f}' for r in rows[-len(KEYS):])} "
                  f"({time.time()-t0:.0f}s)")
        # identity guard: a zero edge must leave the forward unchanged
        l0, h0 = heads[fam][0]
        z = torch.zeros_like(base)
        m = run_spec(model, b, {l0: (torch.full_like(last, h0), z,
                                    z[:, None].expand(-1, C.DH),
                                    torch.ones_like(last, dtype=torch.bool))})
        fwd += 1
        ctrl.append((fam, l0, h0, "d0", "identity", float((base - m).mean()), 0.0, b.B))
        con.executemany("INSERT INTO atlas_edge VALUES (?,?,?,?,?,?,?,?)", rows)
        con.executemany("INSERT INTO atlas_edge_ctrl VALUES (?,?,?,?,?,?,?,?)", ctrl)
        con.executemany("INSERT INTO atlas_edge_pb VALUES (?,?,?,?,?,?,?,?)", pb)
        con.commit()
        best = max(rows, key=lambda r: r[4])
        C.log(f"[edge] {fam:13s} best {best[3]} L{best[1]}H{best[2]} {best[4]:+.2f} "
              f"mass {best[5]:.3f} ({time.time()-t0:.0f}s)")
    log_time(con, "edge", t0, fwd,
             f"{len(heads)} families x {HEAD_K} heads x {len(KEYS)} keys x 3 variants")
    C.log(f"[edge] done {time.time()-t0:.0f}s {fwd} forwards")


# ------------------------------------------------------------------ neuron
def run_neuron(model, b, layer, neurons, mask):
    """Zero-ablate the listed neurons' down_proj input columns inside `mask`."""
    idx = torch.tensor(list(neurons), device="cuda")
    keep = (~mask).to(torch.float32)

    def hook(mod, inp, l=layer):
        x = inp[0].clone()
        x[:, :, idx] = x[:, :, idx] * keep[:, :, None]
        return (x,)

    hd = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook)
    with torch.no_grad():
        m = C.metrics(model, b)
    hd.remove()
    return m


def window_masks(b):
    """Distance windows and absolute thirds, per item, as (name, mask) pairs."""
    T = b.T
    idx = torch.arange(T, device="cuda")[None, :]
    valid = b.mask.bool()
    off = (b.len.to("cuda")[:, None] - 1) - idx
    out = [("dist/" + n, valid & (off >= lo) & (off <= hi)) for n, lo, hi in QP]
    thr = b.len.to("cuda")[:, None] - 1
    for k in range(THIRDS):
        lo = (thr + 1) * k // THIRDS
        hi = (thr + 1) * (k + 1) // THIRDS
        out.append((f"third/{k}", valid & (idx >= lo) & (idx < hi)))
    return out


def stage_neuron(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS atlas_neuron_win")
    con.execute("CREATE TABLE atlas_neuron_win (family TEXT, layer INT, neuron INT, "
                "axis TEXT, win TEXT, delta REAL, n INT, nwin INT)")
    con.execute("DROP TABLE IF EXISTS atlas_neuron_ctrl")
    con.execute("CREATE TABLE atlas_neuron_ctrl (family TEXT, kind TEXT, delta REAL, n INT)")
    con.execute("DROP TABLE IF EXISTS atlas_neuron_token")
    con.execute("CREATE TABLE atlas_neuron_token (family TEXT, layer INT, neuron INT, "
                "token TEXT, dla REAL, realised REAL)")
    neur = neurons_of(con)
    E = model.model.embed_tokens.weight.detach()
    pt = [("digit", 24, 25), ("space", 220, 15), ("eos", C.EOS, 0),
          ("the", 1169, 1169), ("and", 323, 323), ("plus", 4506, 4506)]
    fwd = 0
    for fam, ents in pairs.items():
        b = C.Batch(ents)
        with torch.no_grad():
            base = C.metrics(model, b)
        masks = window_masks(b)
        wrows, ctrl, trows = [], [], []
        for l, n in neur[fam]:
            for name, mask in masks:
                m = run_neuron(model, b, l, [n], mask)
                fwd += 1
                axis, win = name.split("/")
                wrows.append((fam, l, n, axis, win, float((base - m).mean()), b.B,
                              int(mask.sum())))
            caps = {}
            hd = model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
                lambda mod, inp, l=l: caps.__setitem__(l, inp[0][b.ar, b.last].detach()))
            with torch.no_grad():
                C.run(model, b)
            hd.remove()
            act = caps[l][:, n]
            wd = model.model.layers[l].mlp.down_proj.weight.detach()[:, n]
            for name, t1, t2 in pt:
                vals = ((E[t1] - E[t2]) * wd).sum() * act
                trows.append((fam, l, n, name, float(vals.mean()), float(vals.mean())))
        con.executemany("INSERT INTO atlas_neuron_win VALUES (?,?,?,?,?,?,?,?)", wrows)
        con.executemany("INSERT INTO atlas_neuron_token VALUES (?,?,?,?,?,?)", trows)
        l0, n0 = neur[fam][0]
        m = run_neuron(model, b, l0, [n0], torch.zeros_like(b.mask, dtype=torch.bool))
        fwd += 1
        g = torch.Generator().manual_seed(9)
        rnd = torch.randint(0, C.I, (NEURON_K,), generator=g).tolist()
        m2 = run_neuron(model, b, l0, rnd, masks[0][1])
        fwd += 1
        con.executemany("INSERT INTO atlas_neuron_ctrl VALUES (?,?,?,?)", [
            (fam, "identity", float((base - m).mean()), b.B),
            (fam, "random", float((base - m2).mean()), b.B)])
        con.commit()
        top = max(wrows, key=lambda r: abs(r[5]))
        d0 = [r[5] for r in wrows if r[3] == "dist" and r[4] == "self"]
        C.log(f"[nrn] {fam:13s} best {top[3]}/{top[4]} L{top[1]}N{top[2]} "
              f"{top[5]:+.3f} | dist0 mean {sum(d0)/max(len(d0),1):+.3f} "
              f"({time.time()-t0:.0f}s)")
    log_time(con, "neuron", t0, fwd,
             f"{len(neur)} families x {NEURON_K} neurons x {len(QP) + THIRDS} windows "
             f"+ {len(pt)} token pairs per family")
    C.log(f"[nrn] done {time.time()-t0:.0f}s {fwd} forwards")


# -------------------------------------------------------------------- pass
def stage_pass(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS atlas_pass")
    con.execute("CREATE TABLE atlas_pass (family TEXT, cond TEXT, metric REAL, "
                "frac_prev REAL, n INT)")
    fams = list(pairs)
    fwd = 0
    for fi, fam in enumerate(fams):
        ents = pairs[fam][:PAIR_N]
        ofam = fams[(fi + 3) % len(fams)]
        other = pairs[ofam][:PAIR_N]
        rows = []
        for cond in ("alone", "same_family", "other_family"):
            items, aplen = [], []
            for i, e in enumerate(ents):
                pre = []
                if cond == "same_family":
                    pre = pairs[fam][(i - 1) % len(pairs[fam])]["ids"]
                elif cond == "other_family":
                    pre = other[i]["ids"]
                items.append(dict(task=fam, ids=pre + e["ids"], target=e["target"],
                                  foil=e["foil"]))
                aplen.append(len(pre))
            b = C.Batch(items)
            with torch.no_grad():
                out = C.run(model, b, output_attentions=True)
            met = b.metric(out.logits.float())
            fr = []
            for l in range(C.L):
                a = out.attentions[l].float()[b.ar, :, b.last, :]    # (B,H,T)
                pre = torch.zeros_like(a)
                for i in range(b.B):
                    pre[i, :, :aplen[i]] = 1.0
                tot = a.sum(-1).clamp_min(1e-9)
                fr.append(float((a * pre).sum(-1).div(tot).mean()))
            fwd += 1
            rows.append((fam, cond, float(met.mean()), sum(fr) / len(fr), b.B))
        con.executemany("INSERT INTO atlas_pass VALUES (?,?,?,?,?)", rows)
        con.commit()
        C.log(f"[pass] {fam:13s} alone {rows[0][2]:+.2f} same {rows[1][2]:+.2f} "
              f"other {rows[2][2]:+.2f} | prefix mass same {rows[1][3]:.3f} "
              f"other {rows[2][3]:.3f}")
    log_time(con, "pass", t0, fwd,
             f"{len(fams)} families x 3 conditions x {PAIR_N} prompts, concatenated pass")
    C.log(f"[pass] done {time.time()-t0:.0f}s {fwd} forwards")


def main():
    stage = C.next_arg("--stage") or "edge"
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = A.load_pairs(con, tok)
    if stage == "edge":
        stage_edge(model, con, pairs)
    elif stage == "neuron":
        stage_neuron(model, con, pairs)
    elif stage == "pass":
        stage_pass(model, con, pairs)
    else:
        raise SystemExit(f"unknown stage {stage}")
    C.log(f"[deep] stage {stage} done")


if __name__ == "__main__":
    main()
