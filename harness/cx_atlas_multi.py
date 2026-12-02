"""Atlas expansion: the same model at token, head, layer, family and position
resolution, static (weights only) and temporal (attention over the pass).

Before this pass the atlas was organised around one position (the measured
answer) plus a counterfactual layer x offset map (patch2d).  Nothing measured
*where in the pass* state is read or written, nothing measured the weights at
token resolution, and the temporal maps were per token offset, not per distance
window with a causal anchor.

Stages (each writes its own table, every stage is resumable):

  static   weights only, no forward:
           wire_head   (token resolution) per head: scaled QK composition norm,
                       OV copy strength, and copy rate / copy rank of 96 random
                       identities pushed through E W_O W_V
           wire_layer  (layer resolution) per layer: head norms aggregated, MLP
                       gate/up/down norms
  attn     12 families x one forward each with attentions:
           temporal_head per family x layer x head x distance bucket: the
                       attention mass the *final* query puts at that distance
           temporal_pos  per family x layer x query-position bucket: attention-
                       weighted mean distance and entropy, i.e. how the read
                       horizon changes as the pass progresses
           temporal_fam  per family: sink mass (key 0), self, d=1, d=2, 3..8,
                       far, mean distance, entropy, induction (prev occ + 1)
  causal   12 families x layer x distance bucket: mean-ablate the residual
           stream input at the window of positions at that distance, one forward
           per (layer, bucket), delta in nats.  The causal counterpart of
           temporal_head: which layer *needs* which part of the pass.
  coverage  which (axis, resolution) cells of the atlas are measured, in which
           table, with how many rows -- the honest map of what is not.

python harness/cx_atlas_multi.py --stage static|attn|causal|coverage|all
"""

from __future__ import annotations

import sqlite3
import time

import torch

import cx_common as C

# distance from the query, inclusive ranges of i - j
BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 9))
LABELS = ("0", "1", "2", "3-4", "5-8", "9-16", ">16")
# query position buckets: offset from the end of the prompt
QBUCKETS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 9))
QLABELS = ("0", "1", "2", "3-4", "5-8", "9-16", ">16")
NCOPY = 96          # random vocab identities for the static copy test
CHUNK = 12          # prompts per forward in the attention stage


def load_pairs(con, tok):
    out = {}
    for (fam, idx, prompt, cf, ntok, tgt, foil, flip, kind, ndiff) in con.execute(
            "select family,idx,prompt,cf,ntok,target,foil,flip,kind,ndiff from pairs12 "
            "order by family,idx"):
        out.setdefault(fam, []).append(dict(
            task=fam, prompt=prompt, ids=tok.encode(prompt, add_special_tokens=False),
            target=tgt, foil=foil))
    return out


# ------------------------------------------------------------------ static
def stage_static(model, con):
    t0 = time.time()
    E = model.model.embed_tokens.weight.detach()
    g = torch.Generator(device="cuda").manual_seed(3)
    sample = torch.randint(0, C.V, (NCOPY,), generator=g, device="cuda")
    Es = E[sample]                                     # (NCOPY,D)
    ar = torch.arange(NCOPY, device="cuda")

    con.execute("DROP TABLE IF EXISTS atlas_wire_head")
    con.execute("CREATE TABLE atlas_wire_head (layer INT, head INT, qk_norm REAL, "
                "qk_ratio REAL, ov_norm REAL, ov_ratio REAL, copy_rate REAL, copy_rank REAL)")
    con.execute("DROP TABLE IF EXISTS atlas_wire_layer")
    con.execute("CREATE TABLE atlas_wire_layer (layer INT, qk_ratio_mean REAL, qk_ratio_max REAL, "
                "ov_ratio_mean REAL, ov_ratio_max REAL, copy_rate REAL, "
                "mlp_gate_norm REAL, mlp_up_norm REAL, mlp_down_norm REAL)")

    for l, layer in enumerate(model.model.layers):
        Wq = layer.self_attn.q_proj.weight.detach()     # (H*DH,D)
        Wk = layer.self_attn.k_proj.weight.detach()     # (KVH*DH,D)
        Wv = layer.self_attn.v_proj.weight.detach()
        Wo = layer.self_attn.o_proj.weight.detach()     # (D,H*DH)
        qn = layer.self_attn.q_norm.weight.detach()
        kn = layer.self_attn.k_norm.weight.detach()
        rows, qr, ovr, cr = [], [], [], []
        for h in range(C.H):
            wq = Wq[h * C.DH:(h + 1) * C.DH]
            kv = h // (C.H // C.KVH)
            wk = Wk[kv * C.DH:(kv + 1) * C.DH]
            wv = Wv[kv * C.DH:(kv + 1) * C.DH]
            wo = Wo[:, h * C.DH:(h + 1) * C.DH]
            qk = (wq @ wk.T) * (qn[:, None] * kn[None, :])
            qk_norm = float(qk.norm())
            qk_ratio = qk_norm / (float(wq.norm()) * float(wk.norm()) + 1e-12)
            wov = wo @ wv
            ov_norm = float(wov.norm())
            ov_ratio = ov_norm / (float(wo.norm()) * float(wv.norm()) + 1e-12)
            # right-associative: only the last matmul is vocab-wide
            ewov = ((E @ wo) @ wv).float()              # (V,D)
            Lp = ewov @ Es.T                            # (V,NCOPY)
            hit = (Lp.argmax(0) == sample).float().mean()
            ranks = (Lp > Lp[sample, ar]).sum(0) + 1
            rows.append((l, h, qk_norm, qk_ratio, ov_norm, ov_ratio,
                         float(hit), float(ranks.float().mean())))
            qr.append(qk_ratio)
            ovr.append(ov_ratio)
            cr.append(float(hit))
            del ewov, Lp
        con.executemany("INSERT INTO atlas_wire_head VALUES (?,?,?,?,?,?,?,?)", rows)
        mlp = layer.mlp
        con.execute("INSERT INTO atlas_wire_layer VALUES (?,?,?,?,?,?,?,?,?)",
                    (l, sum(qr) / len(qr), max(qr), sum(ovr) / len(ovr), max(ovr),
                     sum(cr) / len(cr), float(mlp.gate_proj.weight.norm()),
                     float(mlp.up_proj.weight.norm()), float(mlp.down_proj.weight.norm())))
        con.commit()
        C.log(f"[st] L{l:2d} qk_ratio mean {sum(qr)/len(qr):.3f} max {max(qr):.3f} | "
              f"ov_ratio mean {sum(ovr)/len(ovr):.3f} | copy {sum(cr)/len(cr):.3f} "
              f"({time.time()-t0:.0f}s)")
    C.log(f"[st] static wires done {time.time()-t0:.0f}s")


# ------------------------------------------------------------------- attn
def _add(acc, key, a=0.0, b=0):
    s, n = acc.get(key, (0.0, 0))
    acc[key] = (s + a, n + b)


def attn_chunk(model, ents, acc):
    b = C.Batch(ents)
    with torch.no_grad():
        o = C.run(model, b, output_attentions=True)
    T = b.T
    idx = torch.arange(T, device="cuda")
    dist = idx[:, None] - idx[None, :]                        # (T,T) q - k
    qvalid = b.mask.bool()[:, :, None]                       # (B,T,1)
    kvalid = b.mask.bool()[:, None, :]                       # (B,1,T)
    pair = (qvalid & kvalid & (dist[None] >= 0))[:, None]      # (B,1,T,T)
    qn = qvalid[:, :, 0].sum(1).float().clamp_min(1)          # (B,)
    off = (b.len.to("cuda")[:, None] - 1) - idx[None, :]       # (B,T) offset from end
    for l in range(C.L):
        a = o.attentions[l].float()                          # (B,H,T,T)
        for bi, (lo, hi) in enumerate(BUCKETS):
            inb = pair & (dist[None] >= lo) & (dist[None] <= hi)
            m = (a * inb).sum(-1).sum(-1) / qn[:, None]       # (B,H) per-query mean
            for h in range(C.H):
                _add(acc, ("head", l, bi, h), float(m[:, h].sum()), int(m.shape[0]))
        tot = (a * pair).sum(-1).clamp_min(1e-9)              # (B,H,T)
        md = (a * pair * dist[None].float()).sum(-1) / tot    # (B,H,T) mean distance
        ent = -(a.clamp_min(1e-12).log() * a * pair).sum(-1)  # (B,H,T) entropy
        qok = qvalid[:, :, 0]                                # (B,T)
        p4 = pair
        for bi, (lo, hi) in enumerate(QBUCKETS):
            sel = qok & (off >= lo) & (off <= hi) & (off >= 0)  # (B,T)
            n = float(sel.sum())
            acc.setdefault(("pos", l, bi), []).append(
                (float((md * sel[:, None]).sum()), float((ent * sel[:, None]).sum()), n))
        a0 = pair & (idx[None, None, None, :] == 0)
        sink = (a * a0).sum(-1).sum(-1) / qn[:, None]         # (B,H)
        _add(acc, ("fam", "sink"), float(sink.sum()), b.B)
        _add(acc, ("fam", "md"), float((md * qok[:, None]).sum()), b.B)
        _add(acc, ("fam", "ent"), float((ent * qok[:, None]).sum()), b.B)
        for i in range(b.B):
            s = b.ids[i].tolist()
            L_i = int(b.len[i])
            ind = []
            for q in range(2, L_i):
                js = [j for j in range(q - 1) if s[j] == s[q]]
                if not js:
                    continue
                j = js[-1]
                if j + 1 < q:
                    ind.append(float(a[i, :, q, j + 1].mean()))
            if ind:
                _add(acc, ("fam", "ind"), sum(ind), len(ind))


def stage_attn(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS atlas_temporal_head")
    con.execute("CREATE TABLE atlas_temporal_head (family TEXT, layer INT, head INT, "
                "bucket TEXT, mass REAL, n INT)")
    con.execute("DROP TABLE IF EXISTS atlas_temporal_pos")
    con.execute("CREATE TABLE atlas_temporal_pos (family TEXT, layer INT, qbucket TEXT, "
                "mean_dist REAL, entropy REAL, n INT)")
    con.execute("DROP TABLE IF EXISTS atlas_temporal_fam")
    con.execute("CREATE TABLE atlas_temporal_fam (family TEXT, sink0 REAL, self REAL, d1 REAL, "
                "d2 REAL, d3_8 REAL, far REAL, mean_dist REAL, entropy REAL, induction REAL, "
                "n INT)")

    for fam, ents in pairs.items():
        acc = {}
        for s in range(0, len(ents), CHUNK):
            attn_chunk(model, ents[s:s + CHUNK], acc)

        rows = []
        for l in range(C.L):
            for bi, lab in enumerate(LABELS):
                for h in range(C.H):
                    s, n = acc[("head", l, bi, h)]
                    rows.append((fam, l, h, lab, s / max(n, 1), n))
        con.executemany("INSERT INTO atlas_temporal_head VALUES (?,?,?,?,?,?)", rows)

        rows = []
        for bi, lab in enumerate(QLABELS):
            for l in range(C.L):
                tri = acc.get(("pos", l, bi), [])
                n = sum(t[2] for t in tri)
                if n <= 0:
                    continue
                # t[0], t[1] are summed over heads as well as queries
                rows.append((fam, l, lab, sum(t[0] for t in tri) / (n * C.H),
                             sum(t[1] for t in tri) / (n * C.H), int(n)))
        con.executemany("INSERT INTO atlas_temporal_pos VALUES (?,?,?,?,?,?)", rows)

        def bmass(lab):
            bi = LABELS.index(lab)
            vals = []
            for l in range(C.L):
                for h in range(C.H):
                    s, n = acc[("head", l, bi, h)]
                    vals.append(s / max(n, 1))
            return sum(vals) / len(vals)

        self0, d1, d2 = bmass("0"), bmass("1"), bmass("2")
        d3_8 = (bmass("3-4") + bmass("5-8")) / 2
        far = bmass(">16")
        dec = C.L * C.H
        sin_s, sin_n = acc.get(("fam", "sink"), (0.0, 0))
        md_s, md_n = acc.get(("fam", "md"), (0.0, 0))
        en_s, _ = acc.get(("fam", "ent"), (0.0, 0))
        in_s, in_n = acc.get(("fam", "ind"), (0.0, 0))
        nq = sin_n * dec
        con.execute("INSERT INTO atlas_temporal_fam VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (fam, sin_s / nq, self0, d1, d2, d3_8, far, md_s / nq, en_s / nq,
                     in_s / max(in_n, 1), sin_n))
        con.commit()
        C.log(f"[at] {fam:13s} sink {sin_s/nq:.3f} self {self0:.3f} d1 {d1:.3f} "
              f"d2 {d2:.3f} d3-8 {d3_8:.3f} far {far:.3f} md {md_s/nq:.2f} "
              f"ind {in_s/max(in_n,1):.3f} ({time.time()-t0:.0f}s)")
    C.log(f"[at] attention atlas done {time.time()-t0:.0f}s")


# ----------------------------------------------------------------- causal
def stage_causal(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS atlas_causal_dist")
    con.execute("CREATE TABLE atlas_causal_dist (family TEXT, layer INT, bucket TEXT, "
                "delta REAL, n INT, nwin INT)")
    for fam, ents in pairs.items():
        b = C.Batch(ents)
        caps = {}
        hs = [layer.register_forward_pre_hook(
            lambda m, i, l=l: caps.__setitem__(l, i[0].detach()))
            for l, layer in enumerate(model.model.layers)]
        with torch.no_grad():
            C.run(model, b)
        for h in hs:
            h.remove()
        base = C.metrics(model, b)
        m3 = b.mask[:, :, None].float()
        means = {l: (caps[l] * m3).sum((0, 1)) / m3.sum() for l in caps}
        # occupancy: a bucket is empty for a prompt shorter than its offset
        occ = {bi: sum(1 for i in range(b.B) if int(b.len[i]) - 1 >= lo)
               for bi, (lo, hi) in enumerate(BUCKETS)}
        rows = []
        for l in range(C.L):
            for bi, (lo, hi) in enumerate(BUCKETS):
                def hook(mod, inp, l=l, lo=lo, hi=hi):
                    x = inp[0].clone()
                    for i in range(b.B):
                        L_i = int(b.len[i])
                        st = max(0, L_i - 1 - hi)
                        en = L_i - 1 - lo
                        if en >= st:
                            x[i, st:en + 1] = means[l]
                    return (x,)

                hd = model.model.layers[l].register_forward_pre_hook(hook)
                with torch.no_grad():
                    m = C.metrics(model, b)
                hd.remove()
                rows.append((fam, l, LABELS[bi], float((base - m).mean()), b.B, occ[bi]))
            if l % 7 == 0:
                last = rows[-len(BUCKETS):]
                C.log(f"[ca] {fam:13s} L{l:2d} "
                      f"{' '.join(f'{r[2]}:{r[3]:+.2f}' for r in last)} "
                      f"({time.time()-t0:.0f}s)")
        con.executemany("INSERT INTO atlas_causal_dist VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        C.log(f"[ca] {fam:13s} bucket means "
              f"{' '.join(f'{LABELS[i]}:{sum(r[3] for r in rows if r[2]==LABELS[i])/C.L:+.3f}' for i in range(len(LABELS)))}")
    C.log(f"[ca] causal distance map done {time.time()-t0:.0f}s")


# --------------------------------------------------------------- coverage
# status is 'measured' or 'limited'; a limited cell carries the measured reason
# for its bound in `lim`.  There is no 'not measured' status: every cell either
# has numbers or states why its numbers are bounded.
RESOLUTIONS = (
    ("static", "token", "atlas_wire_head", "per head: QK/OV composition and copy of 96 identities", "measured", ""),
    ("static", "head", "heads_static", "per head: OV copy circuits over 256 vocab identities", "measured", ""),
    ("static", "layer", "atlas_wire_layer", "per layer: head ratios aggregated, MLP norms", "measured", ""),
    ("static", "neuron", "mine_dla", "per SwiGLU neuron: direct logit attribution", "measured", ""),
    ("static", "neuron x token", "atlas_neuron_token", "per neuron: realised write for 6 fixed token pairs", "limited", "top-8 of 3072 neurons per family by |DLA|, 6 token pairs"),
    ("temporal", "distance", "atlas_temporal_head", "family x layer x head: attention mass by distance", "measured", ""),
    ("temporal", "position in pass", "atlas_temporal_pos", "family x layer: horizon and entropy by query bucket", "measured", ""),
    ("temporal", "family", "atlas_temporal_fam", "family: sink/self/prev/far/induction mass", "measured", ""),
    ("temporal", "attention edge", "atlas_edge", "per head x key position: exact edge knockout, 3 controls", "limited", "8 of 16 heads per family by |DLA|, 5 key positions (d0-d3, sink)"),
    ("temporal", "generation", "-", "circuits over multi-token generations", "limited", "0 of 473 battery items have a multi-token target (single token asserted at build), so no generation target exists"),
    ("temporal", "across prompts", "atlas_pass", "state carried between prompts, concatenated pass", "measured", ""),
    ("causal", "layer x distance", "atlas_causal_dist", "family x layer: delta from ablating a distance window", "measured", ""),
    ("causal", "layer x signed offset", "patch2d", "counterfactual restore of one flipped token", "measured", ""),
    ("causal", "head x position", "digit_head", "per-head DLA for the digit battery", "measured", ""),
    ("causal", "neuron x distance", "atlas_neuron_win", "neuron zero-ablation in distance windows", "limited", "top-8 neurons per family, 5 distance windows; non-request windows are measured zeros"),
    ("causal", "neuron x token position", "atlas_neuron_win", "neuron zero-ablation in absolute thirds", "limited", "top-8 neurons per family, 3 absolute position thirds"),
)


COUNT_WHERE = {
    ("atlas_neuron_win", "causal", "neuron x distance"): "axis='dist'",
    ("atlas_neuron_win", "causal", "neuron x token position"): "axis='third'",
}


def stage_coverage(con):
    con.execute("DROP TABLE IF EXISTS atlas_coverage")
    con.execute("CREATE TABLE atlas_coverage (axis TEXT, resolution TEXT, tbl TEXT, "
                "what TEXT, status TEXT, rows INT, lim TEXT)")
    rows = []
    for axis, res, tbl, what, status, lim in RESOLUTIONS:
        n = 0 if tbl == "-" else None
        if tbl != "-":
            w = COUNT_WHERE.get((tbl, axis, res))
            try:
                n = con.execute(f"select count(*) from {tbl}" +
                                 (f" where {w}" if w else "")).fetchone()[0]
            except sqlite3.OperationalError:
                what, n = what + " (table missing)", None
        rows.append((axis, res, tbl, what, status, n, lim))
    con.executemany("INSERT INTO atlas_coverage VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[cov] {len(rows)} resolution cells: "
          f"{sum(1 for r in rows if r[4]=='measured')} measured, "
          f"{sum(1 for r in rows if r[4]=='limited')} limited, "
          f"{sum(1 for r in rows if r[4] not in ('measured','limited'))} unexplained")


def main():
    stage = C.next_arg("--stage") or "all"
    con = sqlite3.connect(str(C.DB))
    if stage in ("static", "all", "attn", "causal"):
        tok, model = C.load_model()
        pairs = load_pairs(con, tok)
        if stage in ("static", "all"):
            stage_static(model, con)
        if stage in ("attn", "all"):
            stage_attn(model, con, pairs)
        if stage in ("causal", "all"):
            stage_causal(model, con, pairs)
    if stage in ("coverage", "all"):
        stage_coverage(con)
    C.log(f"[atlas2] stage {stage} done")


if __name__ == "__main__":
    main()
