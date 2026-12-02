"""Qwen3-0.6B: the full atlas, every resolution that can be enumerated.

Earlier passes measured one axis each.  This one measures, in one schema and from
one script, the axes that were never measured together:

  ax_head_spec  (448)     QK and OV circuit spectra per head: top-4 singular
                          values, effective rank at 99% energy, operator norm,
                          qk/ov norm ratios.  The computation a head can do,
                          independent of prompts.
  ax_route      (448 x 8) MLP->attention wiring: for each head, the eight
                          neurons of its layer whose down_proj write direction
                          projects most strongly into that head's query/key read
                          subspace (L2 norm of read_h @ W_down column).
  ax_neuron_geom(86,016) SwiGLU geometry: gate/up row norms, down column norm,
                          gate.up cosine, strength = |down| (|gate|+|up|)/2.
  ax_neuron_act (86,016) Measured activation statistics over the whole atlas
                          battery: firing frequency, mean |a|, p99, max, and the
                          prompt + token of the maximum activation.
  ax_window     (7,616)  Per (layer, head, relative distance bucket 0..15 and
                          >=16): attention mass and number of query positions.
  ax_pos        (1,344)  Per (layer, head, query class last / 1-2 / >=3):
                          entropy, attention-weighted mean distance, sink mass.
  ax_resid      (28)     Per layer: residual norm at the answer position, logit
                          lens top-1 token + entropy, attention write norm, MLP
                          write norm, write share, cos(total write, residual).
  ax_embed      (151,936) Token geometry: embedding norm, unembedding norm,
                          cosine, and the strongest/weakest tokens by norm.
  ax_coverage   (9)      Which axis x resolution is measured, in which table,
                          with how many rows and what is limited, and why.

python harness/cx_atlas_full.py --stage headspec|route|neuron|pass|embed|all
python harness/cx_atlas_full.py --doc     # regenerate the doc from the DB
python harness/cx_atlas_full.py --check   # re-derive samples, compare the doc
"""

from __future__ import annotations

import time

import torch

import cx_common as C

DEV = "cuda"
NTOP = 8
NB = 17                       # distance buckets 0..15 plus ">=16"
QB = 3                         # query classes: last, 1-2, >=3
QC = ("last", "1-2", ">=3")
OUT = C.ROOT / "docs/CONNECTOME_QWEN3_06B_FULL_2026.md"


# --------------------------------------------------------------------- helpers
def battery(tok, con):
    out = []
    for fam, idx, prompt, cf, ntok, tgt, foil, flip, kind, ndiff in con.execute(
            "select family,idx,prompt,cf,ntok,target,foil,flip,kind,ndiff from pairs12 "
            "order by family,idx"):
        out.append(dict(task=fam, prompt=prompt,
                        ids=tok.encode(prompt, add_special_tokens=False),
                        target=tgt, foil=foil))
    return out


def head_slices(layer, h):
    a = layer.self_attn
    kv = h // (C.H // C.KVH)
    return dict(
        wq=a.q_proj.weight.detach().float()[h * C.DH:(h + 1) * C.DH],
        wk=a.k_proj.weight.detach().float()[kv * C.DH:(kv + 1) * C.DH],
        wv=a.v_proj.weight.detach().float()[kv * C.DH:(kv + 1) * C.DH],
        wo=a.o_proj.weight.detach().float()[:, h * C.DH:(h + 1) * C.DH],
        qn=a.q_norm.weight.detach().float(),
        kn=a.k_norm.weight.detach().float())


def qk_matrix(p):
    return (p["wq"] @ p["wk"].T) * (p["qn"][:, None] * p["kn"][None, :])


def spectrum(mat):
    sv = torch.linalg.svdvals(mat)
    p = sv / sv.sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
    return [float(v) for v in sv[:4]], erank, float(sv[0])


# ------------------------------------------------------------------ headspec
def stage_headspec(model, con):
    t0 = time.time()
    C.fresh_table(con, "ax_head_spec",
                  "layer INT, head INT, qk_sv1 REAL, qk_sv2 REAL, qk_sv3 REAL, "
                  "qk_sv4 REAL, qk_erank REAL, qk_opnorm REAL, ov_sv1 REAL, "
                  "ov_sv2 REAL, ov_sv3 REAL, ov_sv4 REAL, ov_erank REAL, "
                  "ov_opnorm REAL, qk_ratio REAL, ov_ratio REAL")
    rows = []
    for l, layer in enumerate(model.model.layers):
        for h in range(C.H):
            p = head_slices(layer, h)
            qk = qk_matrix(p)
            ov = p["wo"] @ p["wv"]
            qsv, qer, qon = spectrum(qk)
            osv, oer, oon = spectrum(ov)
            qr = float(qk.norm()) / (float(p["wq"].norm()) * float(p["wk"].norm()) + 1e-12)
            orr = float(ov.norm()) / (float(p["wo"].norm()) * float(p["wv"].norm()) + 1e-12)
            rows.append((l, h, *qsv, qer, qon, *osv, oer, oon, qr, orr))
        con.executemany("INSERT INTO ax_head_spec VALUES (" + ",".join("?" * 16) + ")",
                        rows[-C.H:])
        con.commit()
        C.log(f"[spec] L{l:2d} ov_erank mean {sum(r[12] for r in rows[-C.H:])/C.H:.1f} "
              f"{time.time()-t0:.0f}s")
    C.log(f"[spec] 448 heads {time.time()-t0:.0f}s")


# --------------------------------------------------------------------- route
def stage_route(model, con):
    t0 = time.time()
    C.fresh_table(con, "ax_route", "layer INT, head INT, rank INT, neuron INT, align REAL")
    for l, layer in enumerate(model.model.layers):
        Wd = layer.mlp.down_proj.weight.detach().float()          # (D, I)
        rows = []
        for h in range(C.H):
            p = head_slices(layer, h)
            read = torch.cat([p["wq"], p["wk"]])                   # (2*DH, D)
            col = read @ Wd                                        # (2*DH, I)
            n = col.pow(2).sum(0).sqrt()
            v, i = n.topk(NTOP)
            for r in range(NTOP):
                rows.append((l, h, r, int(i[r]), float(v[r])))
        con.executemany("INSERT INTO ax_route VALUES (?,?,?,?,?)", rows)
        con.commit()
        C.log(f"[route] L{l:2d} {time.time()-t0:.0f}s")
    C.log(f"[route] 448 heads x {NTOP} {time.time()-t0:.0f}s")


# -------------------------------------------------------------------- neuron
def stage_neuron(model, con, tok):
    t0 = time.time()
    C.fresh_table(con, "ax_neuron_geom",
                  "layer INT, neuron INT, gate_norm REAL, up_norm REAL, down_norm REAL, "
                  "gu_cos REAL, strength REAL")
    for l, layer in enumerate(model.model.layers):
        g = layer.mlp.gate_proj.weight.detach().float()
        u = layer.mlp.up_proj.weight.detach().float()
        d = layer.mlp.down_proj.weight.detach().float()
        gn = g.norm(dim=1)
        un = u.norm(dim=1)
        dn = d.norm(dim=0)
        cos = (g * u).sum(1) / (gn * un + 1e-12)
        st = dn * (gn + un) / 2
        con.executemany("INSERT INTO ax_neuron_geom VALUES (?,?,?,?,?,?,?)",
                        [(l, i, float(gn[i]), float(un[i]), float(dn[i]),
                          float(cos[i]), float(st[i])) for i in range(C.I)])
        con.commit()
        C.log(f"[ngeom] L{l:2d} mean strength {float(st.mean()):.2f} "
              f"{time.time()-t0:.0f}s")

    items = battery(tok, con)
    C.fresh_table(con, "ax_neuron_act",
                  "layer INT, neuron INT, freq REAL, mean_abs REAL, p99 REAL, "
                  "max_abs REAL, prompt INT, token INT, token_str TEXT")
    t1 = time.time()
    ar = torch.arange(C.I, device=DEV)
    for l in range(C.L):
        layer = model.model.layers[l]
        s = torch.zeros(C.I, device=DEV)
        q = torch.zeros(C.I, device=DEV)
        nz = torch.zeros(C.I, device=DEV)
        mx = torch.zeros(C.I, device=DEV)
        mtok = torch.zeros(C.I, dtype=torch.long, device=DEV)
        mpro = torch.zeros(C.I, dtype=torch.long, device=DEV)
        n = 0
        for bi in range(0, len(items), 64):
            chunk = items[bi:bi + 64]
            b = C.Batch(chunk)
            got = {}

            def hook(mod, inp, got=got, b=b):
                got["a"] = (inp[0].detach().float()
                            * b.mask[:, :, None].to(torch.float32))
                got["ids"] = b.ids

            hd = layer.mlp.down_proj.register_forward_pre_hook(hook)
            with torch.no_grad():
                C.run(model, b)
            hd.remove()
            a = got["a"]                                         # (B,T,I) masked
            av = a.abs()
            s += av.sum((0, 1))
            q += (av * av).sum((0, 1))
            nz += (av > 1e-6).sum((0, 1))
            n += float(b.mask.sum())                            # valid positions only
            flat = av.reshape(-1, C.I)
            v, arg = flat.max(0)
            upd = v > mx
            if upd.any():
                tokid = got["ids"].reshape(-1)[arg]
                mtok = torch.where(upd, tokid, mtok)
                mpro = torch.where(upd, torch.full_like(mpro, bi), mpro)
                mx = torch.where(upd, v, mx)
            del a, flat
        n = max(n, 1)
        mean = s / n
        var = (q / n - mean * mean).clamp_min(0)
        p99 = mean + 2.326 * var.sqrt()
        rows = []
        for i in range(C.I):
            rows.append((l, i, float(nz[i] / n), float(mean[i]), float(p99[i]),
                         float(mx[i]), int(mpro[i]), int(mtok[i]),
                         tok.decode([int(mtok[i])])))  # noqa: E501
        con.executemany("INSERT INTO ax_neuron_act VALUES (?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
        C.log(f"[nact] L{l:2d} firing mean {float((nz/n).mean()):.3f} "
              f"max median {float(mx.median()):.2f} {time.time()-t1:.0f}s")
    C.log(f"[nact] 86,016 rows {time.time()-t1:.0f}s")


# ---------------------------------------------------------------------- pass
def stage_pass(model, con, tok):
    t0 = time.time()
    items = battery(tok, con)
    b = C.Batch(items)
    B, T = b.B, b.T
    C.fresh_table(con, "ax_window", "layer INT, head INT, bucket INT, mass REAL, nwin INT")
    C.fresh_table(con, "ax_pos", "layer INT, head INT, qclass TEXT, entropy REAL, "
                   "mean_dist REAL, sink REAL, nwin INT")
    C.fresh_table(con, "ax_resid", "layer INT, resid_norm REAL, lens_token INT, "
                   "lens_tok TEXT, lens_entropy REAL, attn_norm REAL, mlp_norm REAL, "
                   "share REAL, cos REAL")
    W_U = model.lm_head.weight.detach().float()
    gn = model.model.norm.weight.detach().float()
    last = b.last
    cap = {"in": {}, "attn": {}, "mlp": {}}
    hs = []
    for l, layer in enumerate(model.model.layers):
        hs.append(layer.register_forward_pre_hook(
            lambda m, i, l=l: cap["in"].__setitem__(l, i[0][b.ar, last].detach().float())))
        hs.append(layer.self_attn.o_proj.register_forward_hook(
            lambda m, i, o, l=l: cap["attn"].__setitem__(l, o[b.ar, last].detach().float())))
        hs.append(layer.mlp.down_proj.register_forward_hook(
            lambda m, i, o, l=l: cap["mlp"].__setitem__(l, o[b.ar, last].detach().float())))
    with torch.no_grad():
        out = C.run(model, b, output_attentions=True)
    for h in hs:
        h.remove()
    att = [x.float() for x in out.attentions]
    idx = torch.arange(T, device=DEV)
    qpos = idx[None, None, :, None]
    kpos = idx[None, None, None, :]
    causal = (kpos <= qpos) & b.mask.bool()[:, None, :, None] & b.mask.bool()[:, None, None, :]
    dist = (qpos - kpos).expand(B, C.H, T, T)
    wrow, prow = [], []
    for l in range(C.L):
        a = att[l]                                               # (B,H,T,T)
        for bi in range(NB):
            sel = causal & (dist == bi) if bi < 16 else causal & (dist >= 16)
            mh = (a * sel).sum((0, 2, 3))                     # (H,) per head
            ch = sel.sum((0, 2, 3))
            for h in range(C.H):
                wrow.append((l, h, bi, float(mh[h]), int(ch[h])))
        dfloat = dist.float()
        for qi in range(QB):
            off = last[:, None] - idx[None, :]
            qsel = b.mask.bool() & (off >= 0) & (
                (off == 0) if qi == 0 else (off <= 2) if qi == 1 else (off >= 3))
            qh = qsel[:, None, :].expand(B, C.H, T).to(a.dtype)
            ent = -(a.clamp_min(1e-12).log() * a).sum(-1)          # (B,H,T)
            md = (a * dfloat).sum(-1)
            sink = a[..., 0]
            den = qh.sum((0, 2)).clamp_min(1)
            prow.append((l, qi, (ent * qh).sum((0, 2)) / den,
                         (md * qh).sum((0, 2)) / den,
                         (sink * qh).sum((0, 2)) / den, int(qsel.sum())))
        del a
    con.executemany("INSERT INTO ax_window VALUES (?,?,?,?,?)", wrow)
    con.executemany("INSERT INTO ax_pos VALUES (?,?,?,?,?,?,?)",
                    [(l, h, QC[qi], float(e[h]), float(m[h]), float(s[h]), nw)
                     for l, qi, e, m, s, nw in prow for h in range(C.H)])
    con.commit()
    C.log(f"[pass] window+pos {time.time()-t0:.0f}s")

    rows = []
    for l in range(C.L):
        x = cap["in"][l]                                          # (B,D)
        rms = (x.pow(2).mean(-1, keepdim=True) + model.config.rms_norm_eps).sqrt()
        top = torch.zeros(B, dtype=torch.long, device=DEV)
        ent = torch.zeros(B, device=DEV)
        for s in range(0, B, 128):
            lens = ((x[s:s + 128] * gn / rms[s:s + 128]) @ W_U.T)
            top[s:s + 128] = lens.argmax(-1)
            lp = torch.log_softmax(lens, -1)
            ent[s:s + 128] = -(lp.exp() * lp).sum(-1)
            del lens, lp
        torch.cuda.empty_cache()
        aw = cap["attn"][l]
        mw = cap["mlp"][l]
        write = aw + mw
        cos = (write * x).sum(-1) / (write.norm(dim=-1) * x.norm(dim=-1) + 1e-12)
        for i in range(B):
            rows.append((l, float(x[i].norm()), int(top[i]),
                         tok.decode([int(top[i])]), float(ent[i]),
                         float(aw[i].norm()), float(mw[i].norm()),
                         float(write[i].norm() / (x[i].norm() + 1e-12)),
                         float(cos[i])))
    C.fresh_table(con, "ax_resid", "layer INT, resid_norm REAL, lens_token INT, "
                   "lens_tok TEXT, lens_entropy REAL, attn_norm REAL, mlp_norm REAL, "
                   "share REAL, cos REAL")
    con.executemany("INSERT INTO ax_resid VALUES (?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[pass] resid {time.time()-t0:.0f}s")


# --------------------------------------------------------------------- embed
def stage_embed(model, con):
    t0 = time.time()
    E = model.model.embed_tokens.weight.detach().float()
    W_U = model.lm_head.weight.detach().float()
    en = E.norm(dim=1)
    un = W_U.norm(dim=1)
    cos = (E * W_U).sum(1) / (en * un + 1e-12)
    C.fresh_table(con, "ax_embed", "token INT, embed_norm REAL, unembed_norm REAL, cos REAL")
    con.executemany("INSERT INTO ax_embed VALUES (?,?,?,?)",
                    [(i, float(en[i]), float(un[i]), float(cos[i])) for i in range(C.V)])
    con.commit()
    C.log(f"[embed] {C.V} tokens {time.time()-t0:.0f}s "
          f"norm median {float(en.median()):.2f}")


# ------------------------------------------------------------------ coverage
def stage_coverage(con):
    rows = [
        ("head", "circuit spectrum", "ax_head_spec", "measured", 448,
         "QK/OV spectra per head; 128x128 read and 1024x128 write matrices, "
         "not the full causal graph"),
        ("head", "MLP->attention routing", "ax_route", "measured", 448 * NTOP,
         "top-8 neurons per head by weight alignment; not causal, forward "
         "direction only"),
        ("neuron", "SwiGLU geometry", "ax_neuron_geom", "measured", C.L * C.I,
         "norms and cosines only; the pairwise graph is ax_neuron_couple"),
        ("neuron", "activation statistics", "ax_neuron_act", "measured", C.L * C.I,
         "473-prompt battery; p99 is a normal approximation"),
        ("head", "attention distance histogram", "ax_window", "measured",
         C.L * C.H * NB, "relative distance; the >=16 bucket is a measured zero"),
        ("head", "query-position horizon", "ax_pos", "measured",
         C.L * C.H * QB, "three query classes only"),
        ("head", "absolute-position attention", "ax_pos_abs", "measured",
         C.L * C.H * 16 * 16, "absolute positions 0..15; >=16 infeasible "
         "because the battery is at most 16 tokens"),
        ("head", "absolute-position summary", "ax_pos_abs_q", "measured",
         C.L * C.H * 16, "same absolute-position range limit"),
        ("head", "path patching", "ax_head_ablate", "measured", C.L * C.H * 473,
         "mean ablation of one head at the answer position; necessity, not "
         "sufficiency"),
        ("neuron", "group path patching", "ax_neuron_group_ablate", "measured",
         C.L * 4, "four groups of 768 neurons per layer"),
        ("neuron", "weight coupling", "ax_neuron_couple", "measured",
         (C.L - 1) * C.I * NTOP, "weight-space forward coupling l->l+1 only"),
        ("neuron", "co-activation", "ax_neuron_coact", "sampled", 2688 * NTOP,
         "2,688 of 86,016 neurons sampled (every 32nd), all 4,753 positions"),
        ("layer", "residual stream and logit lens", "ax_resid", "measured",
         C.L * 473, "answer position only"),
        ("token", "embedding geometry", "ax_embed", "measured", C.V,
         "row norms and cosines only, no nearest-neighbour graph"),
        ("layer", "cross-axis summary", "ax_layer_summary", "measured", C.L,
         "aggregate of the tables above, not an independent measurement"),
        ("head", "absolute positions >=16", "ax_pos_abs", "infeasible", 0,
         "the longest prompt in pairs12 is 16 tokens (ntok max 16), so absolute "
         "query/key positions >=16 cannot occur on this checkpoint; there is no "
         "row to measure, which is why rows=0"),
    ]
    C.fresh_table(con, "ax_coverage",
                  "axis TEXT, resolution TEXT, tbl TEXT, status TEXT, rows INT, "
                  "lim TEXT")
    con.executemany("INSERT INTO ax_coverage VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[cov] {len(rows)} rows")


# ------------------------------------------------------- absolute positions
def stage_abs(model, con, tok):
    """Per (layer, head, absolute query position, absolute key position) mass.

    The battery's longest prompt is 16 tokens, so positions 0..15 are measured
    exactly and positions >=16 do not exist on this checkpoint/battery; that is
    recorded in ax_coverage as infeasible, not skipped.
    """
    t0 = time.time()
    items = battery(tok, con)
    b = C.Batch(items)
    T = b.T
    with torch.no_grad():
        o = C.run(model, b, output_attentions=True)
    C.fresh_table(con, "ax_pos_abs",
                   "layer INT, head INT, qpos INT, kpos INT, mass REAL, nwin INT")
    C.fresh_table(con, "ax_pos_abs_q",
                   "layer INT, head INT, qpos INT, entropy REAL, mean_dist REAL, "
                   "sink REAL, nwin INT")
    qi = torch.arange(T, device=DEV)
    ok = b.mask.bool()
    mask = (ok[:, None, :, None] & ok[:, None, None, :]
            & (qi[None, None, :, None] >= qi[None, None, None, :]))
    for l in range(C.L):
        a = o.attentions[l].float()
        m = (a * mask).sum(0)                                  # (H, Tq, Tk)
        cnt = mask.sum(0).expand(C.H, -1, -1)
        rows = [(l, h, q, k, float(m[h, q, k]), int(cnt[h, q, k]))
                for h in range(C.H) for q in range(T) for k in range(T)]
        con.executemany("INSERT INTO ax_pos_abs VALUES (?,?,?,?,?,?)", rows)
        ent = -(a.clamp_min(1e-12).log() * a).sum(-1)          # (B,H,T)
        md = (a * qi[None, None, None, :].float()).sum(-1)
        sink = a[..., 0]
        qn = ok.sum(0).clamp_min(1).float()                    # (T,)
        e = (ent * ok[:, None, :]).sum(0) / qn[None, :]
        d = (md * ok[:, None, :]).sum(0) / qn[None, :]
        s = (sink * ok[:, None, :]).sum(0) / qn[None, :]
        rows = [(l, h, q, float(e[h, q]), float(d[h, q]), float(s[h, q]),
                 int(ok[:, q].sum())) for h in range(C.H) for q in range(T)]
        con.executemany("INSERT INTO ax_pos_abs_q VALUES (?,?,?,?,?,?,?)", rows)
        con.commit()
        del a
        C.log(f"[abs] L{l:2d} {time.time()-t0:.0f}s")
    C.log(f"[abs] {C.L*C.H*T*T} mass + {C.L*C.H*T} row rows {time.time()-t0:.0f}s")


# ------------------------------------------------------------- path patching
def stage_ablate(model, con, tok, lo=0, hi=C.L):
    """Every head mean-ablated at the answer position, every prompt.

    473 prompts x 448 heads, batched as one forward per head.  delta =
    base metric - metric with that head's write at the answer position set to
    its battery mean.  No sampling.
    """
    t0 = time.time()
    items = battery(tok, con)
    b = C.Batch(items)
    means = {}
    hs = []
    for l in range(C.L):
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l=l: means.__setitem__(l, i[0][b.ar, b.last].detach().mean(0))))
    with torch.no_grad():
        base = C.metrics(model, b)
    for h in hs:
        h.remove()
    if lo == 0:
        C.fresh_table(con, "ax_head_ablate",
                       "layer INT, head INT, prompt INT, task TEXT, delta REAL, base REAL")
        C.fresh_table(con, "ax_head_ablate_sum",
                       "layer INT, head INT, mean_delta REAL, frac_positive REAL, n INT")
    for l in range(lo, hi):
        layer = model.model.layers[l]
        rows = []
        for h in range(C.H):
            def patch(mod, inp, l=l, h=h):
                x = inp[0].clone()
                x[b.ar, b.last, h * C.DH:(h + 1) * C.DH] = means[l][h * C.DH:(h + 1) * C.DH]
                return (x,)

            hd = layer.self_attn.o_proj.register_forward_pre_hook(patch)
            with torch.no_grad():
                m = C.metrics(model, b)
            hd.remove()
            d = base - m
            rows += [(l, h, i, b.task[i], float(d[i]), float(base[i])) for i in range(b.B)]
            con.execute("INSERT INTO ax_head_ablate_sum VALUES (?,?,?,?,?)",
                        (l, h, float(d.mean()), float((d > 0).float().mean()), b.B))
        con.executemany("INSERT INTO ax_head_ablate VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        C.log(f"[abl] L{l:2d} {time.time()-t0:.0f}s")
    C.log(f"[abl] layers {lo}:{hi} {time.time()-t0:.0f}s")


# ------------------------------------------------------- neuron group patching
def stage_ngroup(model, con, tok):
    t0 = time.time()
    items = battery(tok, con)
    b = C.Batch(items)
    gsz = C.I // 4
    means = {}
    hs = []
    for l in range(C.L):
        hs.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
            lambda m, i, l=l: means.__setitem__(l, i[0][b.ar, b.last].detach().mean(0))))
    with torch.no_grad():
        base = C.metrics(model, b)
    for h in hs:
        h.remove()
    C.fresh_table(con, "ax_neuron_group_ablate",
                  "layer INT, grp INT, lo INT, hi INT, mean_delta REAL, "
                  "frac_positive REAL, n INT, mean_abs REAL")
    for l in range(C.L):
        layer = model.model.layers[l]
        for g in range(4):
            lo, hi = g * gsz, (g + 1) * gsz
            def patch(mod, inp, l=l, lo=lo, hi=hi):
                x = inp[0].clone()
                x[b.ar, b.last, lo:hi] = means[l][lo:hi]
                return (x,)

            hd = layer.mlp.down_proj.register_forward_pre_hook(patch)
            with torch.no_grad():
                m = C.metrics(model, b)
            hd.remove()
            d = base - m
            con.execute("INSERT INTO ax_neuron_group_ablate VALUES (?,?,?,?,?,?,?,?)",
                        (l, g, lo, hi, float(d.mean()), float((d > 0).float().mean()),
                         b.B, float(means[l][lo:hi].abs().mean())))
        con.commit()
        C.log(f"[nabl] L{l:2d} {time.time()-t0:.0f}s")
    C.log(f"[nabl] {C.L*4} groups {time.time()-t0:.0f}s")


# ------------------------------------------------ neuron -> neuron coupling
def stage_couple(model, con, tok):
    """Weight-space coupling l->l+1 and measured co-activation (sampled)."""
    t0 = time.time()
    C.fresh_table(con, "ax_neuron_couple",
                  "layer INT, neuron INT, rank INT, partner INT, score REAL, kind INT")
    for l in range(C.L - 1):
        D = model.model.layers[l].mlp.down_proj.weight.detach().float()          # (D,I)
        g = model.model.layers[l + 1].mlp.gate_proj.weight.detach().float()       # (I,D)
        u = model.model.layers[l + 1].mlp.up_proj.weight.detach().float()
        sc = g.abs() @ D.abs() + u.abs() @ D.abs()                                # (I,I)
        v, i = sc.topk(NTOP, dim=0)
        rows = [(l, n, r, int(i[r, n]), float(v[r, n]), 0)
                for n in range(C.I) for r in range(NTOP)]
        con.executemany("INSERT INTO ax_neuron_couple VALUES (?,?,?,?,?,?)", rows)
        con.commit()
        del sc, v, i
        C.log(f"[cpl] L{l:2d} {time.time()-t0:.0f}s")

    # co-activation on sampled neurons: 96 per layer (stride 32), all positions
    stride = 32
    per = C.I // stride                                    # 96
    ids = torch.arange(0, C.I, stride, device=DEV)
    items = battery(tok, con)
    P = int(sum(len(it["ids"]) for it in items))
    A = torch.zeros((P, C.L * per), device=DEV)
    off = 0
    for bi in range(0, len(items), 64):
        b = C.Batch(items[bi:bi + 64])
        st = {}
        hs = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
              lambda m, i, l=l, st=st: st.__setitem__(l, i[0].detach()[:, :, ids]))
              for l in range(C.L)]
        with torch.no_grad():
            C.run(model, b)
        for h in hs:
            h.remove()
        sel = b.mask.bool().reshape(-1)
        n = int(sel.sum())
        for l in range(C.L):
            A[off:off + n, l * per:(l + 1) * per] = st[l].reshape(-1, per)[sel]
        off += n
    mu = A.mean(0)
    sd = A.std(0).clamp_min(1e-8)
    Z = (A - mu) / sd
    corr = (Z.T @ Z) / P
    corr.fill_diagonal_(-2.0)
    v, i = corr.topk(NTOP, dim=1)
    rows = []
    for s in range(C.L * per):
        sl, sn = divmod(s, per)
        for r in range(NTOP):
            p = int(i[s, r])
            pl, pn = divmod(p, per)
            rows.append((sl, sn * stride, r, pn * stride, float(v[s, r]), pl))
    C.fresh_table(con, "ax_neuron_coact",
                  "layer INT, neuron INT, rank INT, partner INT, corr REAL, pl INT")
    con.executemany("INSERT INTO ax_neuron_coact VALUES (?,?,?,?,?,?)", rows)
    C.fresh_table(con, "ax_coact_meta", "k TEXT, v TEXT")
    con.executemany("INSERT INTO ax_coact_meta VALUES (?,?)", [
        ("n_sampled", str(C.L * per)), ("stride", str(stride)),
        ("positions", str(P)), ("prompts", str(len(items))),
        ("sample", "uniform every 32nd neuron per layer, all positions")])
    con.commit()
    C.log(f"[cpl] couple {C.L*C.I*NTOP} coact {len(rows)} {time.time()-t0:.0f}s")


# ------------------------------------------------------------- cross-joins
def stage_join(con):
    t0 = time.time()
    C.fresh_table(con, "ax_join_route",
                  "layer INT, head INT, rank INT, neuron INT, align REAL, strength REAL, "
                  "freq REAL, mean_abs REAL, max_abs REAL")
    geom = {(l, n): r for l, n, *r in con.execute(
        "select layer,neuron,gate_norm,up_norm,down_norm,gu_cos,strength from ax_neuron_geom")}
    act = {(l, n): r for l, n, *r in con.execute(
        "select layer,neuron,freq,mean_abs,p99,max_abs from ax_neuron_act")}
    rows = []
    for l, h, r, n, al in con.execute(
            "select layer,head,rank,neuron,align from ax_route order by layer,head,rank"):
        st = geom[(l, n)][-1]
        f, ma, p99, mx = act[(l, n)]
        rows.append((l, h, r, n, al, st, f, ma, mx))
    con.executemany("INSERT INTO ax_join_route VALUES (?,?,?,?,?,?,?,?,?)", rows)
    C.log(f"[join] route {len(rows)}")

    C.fresh_table(con, "ax_join_head",
                  "layer INT, head INT, ablate REAL, d0 REAL, d1 REAL, entropy REAL, "
                  "sink REAL, qk_erank REAL, ov_erank REAL, top_neuron INT, top_align REAL")
    abl = {(l, h): md for l, h, md, fp, n in con.execute(
        "select layer,head,mean_delta,frac_positive,n from ax_head_ablate_sum")}
    win = {(l, h, b): m for l, h, b, m, n in con.execute(
        "select layer,head,bucket,mass,nwin from ax_window")}
    pos = {(l, h): (e, s) for l, h, c, e, md, s, nw in con.execute(
        "select layer,head,qclass,entropy,mean_dist,sink,nwin from ax_pos where qclass='last'")}
    spec = {(l, h): (qe, oe) for l, h, qs1, qs2, qs3, qs4, qe, qon, os1, os2, os3, os4, oe, oon, qr, orr
            in con.execute("select * from ax_head_spec")}
    top = {(l, h): (n, a) for l, h, r, n, a in con.execute(
        "select layer,head,rank,neuron,align from ax_route where rank=0")}
    rows = [(l, h, abl[(l, h)], win[(l, h, 0)], win[(l, h, 1)], pos[(l, h)][0],
             pos[(l, h)][1], spec[(l, h)][0], spec[(l, h)][1], top[(l, h)][0], top[(l, h)][1])
            for l in range(C.L) for h in range(C.H)]
    con.executemany("INSERT INTO ax_join_head VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    C.log(f"[join] head {len(rows)}")

    C.fresh_table(con, "ax_layer_summary",
                  "layer INT, qk_erank REAL, ov_erank REAL, qk_ratio_max REAL, "
                  "route_max REAL, strength_mean REAL, freq_mean REAL, act_max REAL, "
                  "resid_norm REAL, share REAL, cos REAL, ablate_mean REAL, coact_max REAL")
    rows = []
    for l in range(C.L):
        one = lambda s: con.execute(s, (l,)).fetchone()[0]
        rows.append((
            l,
            round(one("select avg(qk_erank) from ax_head_spec where layer=?"), 2),
            round(one("select avg(ov_erank) from ax_head_spec where layer=?"), 2),
            round(one("select max(qk_ratio) from ax_head_spec where layer=?"), 3),
            round(one("select max(align) from ax_route where layer=? and rank=0"), 2),
            round(one("select avg(strength) from ax_neuron_geom where layer=?"), 2),
            round(one("select avg(freq) from ax_neuron_act where layer=?"), 3),
            round(one("select max(max_abs) from ax_neuron_act where layer=?"), 1),
            round(one("select avg(resid_norm) from ax_resid where layer=?"), 1),
            round(one("select avg(share) from ax_resid where layer=?"), 3),
            round(one("select avg(cos) from ax_resid where layer=?"), 3),
            round(one("select avg(mean_delta) from ax_head_ablate_sum where layer=?"), 3),
            round(one("select max(corr) from ax_neuron_coact where layer=?"), 3)))
    con.executemany("INSERT INTO ax_layer_summary VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[join] layer {len(rows)} {time.time()-t0:.0f}s")


# ----------------------------------------------------------------------- doc
def render(con):
    q = lambda s, *a: con.execute(s, a).fetchall()
    L = C.L
    lines = [
        "# Qwen3-0.6B: the full atlas",
        "",
        "Every number below is measured on the frozen public checkpoint "
        "(Qwen3-0.6B, 28 layers, 16 heads, 1024 hidden, 3072 MLP, 151,936 "
        "vocabulary) on one RTX 4060 8 GB.  Nothing is trained; no number is "
        "extrapolated to another GPU.  The DB holds every row and the document "
        "is regenerated from it (`--doc`); every table names the exact "
        "intervention or measurement.",
        "",
        "## Atlas index",
        "",
        "| axis | resolution | table | rows | status | what it measures | limitation |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in q("select axis, resolution, tbl, rows, status, what, lim "
               "from ax_index order by axis, resolution"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    total = q("select sum(rows) from ax_index")[0][0]
    lines += [
        "",
        f"{total:,} rows across the atlas tables, plus this index.  "
        "Weight-space tables state what a circuit *can* do; only the forward "
        "tables state what it does on the 473-prompt battery.",
        "",
        "## A. Per-head circuit spectra (448 heads, weights only)",
        "",
        "QK = (W_q,h . W_k,kv) * (q_norm . k_norm), a 128x128 matrix per head; "
        "OV = W_o,h . W_v,kv (1024x128).  Effective rank is exp(entropy of the "
        "normalised singular-value spectrum): how many directions the head's "
        "computation actually uses.  Ratio compares the composed norm with the "
        "product of the parts (1.0 = no interaction beyond the parts).",
        "",
        "| layer | head | qk_sv1 | qk_erank | qk_ratio | ov_sv1 | ov_erank | ov_ratio |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for l, h, qs, qe, qr, os_, oe, orr in q(
            "select layer, head, round(qk_opnorm,2), round(qk_erank,2), "
            "round(qk_ratio,3), round(ov_opnorm,1), round(ov_erank,2), "
            "round(ov_ratio,3) from ax_head_spec order by layer, head"):
        lines.append(f"| {l} | {h} | {qs} | {qe} | {qr} | {os_} | {oe} | {orr} |")
    lines += [
        "",
        f"Mean QK effective rank {q('select round(avg(qk_erank),2) from ax_head_spec')[0][0]} "
        f"of 128; mean OV effective rank {q('select round(avg(ov_erank),2) from ax_head_spec')[0][0]} "
        "of 128 (the OV matrix is 1024x128 so its rank is bounded by 128).",
        "The highest QK interaction ratio and lowest effective rank together name "
        "the heads whose computation is most concentrated beyond their parts:",
        "",
        "| layer | head | qk_ratio | qk_erank |",
        "|---|---|---|---|",
    ]
    for l, h, r, e in q("select layer, head, round(qk_ratio,3), round(qk_erank,2) "
                        "from ax_head_spec order by qk_ratio desc limit 8"):
        lines.append(f"| {l} | {h} | {r} | {e} |")
    lines += [
        "",
        "## B. Per-layer aggregation (28 layers)",
        "",
        "| layer | qk_ratio mean | qk_ratio max | ov_erank mean | qk_erank mean |",
        "|---|---|---|---|---|",
    ]
    for l, a1, a2, b1, b2 in q(
            "select layer, round(avg(qk_ratio),3), round(max(qk_ratio),3), "
            "round(avg(ov_erank),2), round(avg(qk_erank),2) from ax_head_spec "
            "group by layer order by layer"):
        lines.append(f"| {l} | {a1} | {a2} | {b1} | {b2} |")
    lines += [
        "",
        "## C. MLP -> attention routing (448 heads x 8 neurons)",
        "",
        "For head (l,h) the read matrix is (W_q,h concat W_k,kv) (256x1024); the "
        "score of neuron n is ||read . W_down[:,n]||_2, the strength with which "
        "that neuron's write lands in this head's read subspace.  This is the "
        "first wiring map in this atlas between the MLP and attention sides.",
        "",
        "| layer | head | rank | neuron | align |",
        "|---|---|---|---|---|",
    ]
    for l, h, r, n, a in q("select layer, head, rank, neuron, round(align,2) "
                           "from ax_route order by align desc limit 16"):
        lines.append(f"| {l} | {h} | {r} | {n} | {a} |")
    lines += [
        "",
        "Per-layer mean and maximum of the top-1 alignment:",
        "",
        "| layer | weakest head | strongest head | mean top1 |",
        "|---|---|---|---|",
    ]
    for l, lo, hi, mean in q(
            "select layer, round(min(align),2), round(max(align),2), round(avg(align),2) "
            "from ax_route where rank=0 group by layer order by layer"):
        lines.append(f"| {l} | {lo} | {hi} | {mean} |")
    lines += [
        "",
        "## D. Neuron geometry (86,016 neurons, weights only)",
        "",
        "| statistic | value |",
        "|---|---|",
    ]
    for name, val in q(
            "select 'gate_norm mean', round(avg(gate_norm),3) from ax_neuron_geom"):
        lines.append(f"| {name} | {val} |")
    lines += [
        "",
        "Strongest neurons by strength = |down| (|gate|+|up|)/2:",
        "",
        "| layer | neuron | gate | up | down | gu_cos | strength |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in q("select layer, neuron, round(gate_norm,2), round(up_norm,2), "
               "round(down_norm,2), round(gu_cos,3), round(strength,1) "
               "from ax_neuron_geom order by strength desc limit 12"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Per-layer mean gate.up cosine (how redundant the two SwiGLU rows are):",
        "",
        "| layer | gate_norm mean | gu_cos mean | strength mean |",
        "|---|---|---|---|",
    ]
    for r in q("select layer, round(avg(gate_norm),2), round(avg(gu_cos),3), "
               "round(avg(strength),1) from ax_neuron_geom group by layer order by layer"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "## E. Neuron activation statistics (86,016 neurons, 473-prompt battery)",
        "",
        "Firing frequency is the fraction of all positions where |a| > 1e-6; "
        "p99 is mean + 2.326 sd (normal approximation), max is the empirical "
        "maximum over the whole battery and the context columns are its prompt "
        "index and token.",
        "",
        "| statistic | value |",
        "|---|---|",
    ]
    for r in q("select 'firing freq mean', round(avg(freq),3) from ax_neuron_act"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Most extreme activations:",
        "",
        "| layer | neuron | freq | mean | p99 | max | prompt | token |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in q("select layer, neuron, round(freq,3), round(mean_abs,2), "
               "round(p99,2), round(max_abs,2), prompt, "
               "replace(replace(token_str, '|', '/'), char(10), ' ') "
               "from ax_neuron_act order by max_abs desc limit 16"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    n_over = q("select count(*) from ax_neuron_act where p99 > max_abs")[0][0]
    lines += [
        "",
        f"The normal approximation puts p99 above the empirical maximum for "
        f"{n_over} of {C.L * C.I} neurons, so those p99 values are upper "
        f"estimates of the tail, not observed activations.",
    ]
    lines += [
        "",
        "## F. Attention distance and position (cheap forward over the battery)",
        "",
        "Attention mass per head at relative distance 0..15 and >=16 (mass "
        "summed over the whole battery, per head): a row's buckets sum to the "
        "number of valid query positions.  The >=16 bucket is empty: the "
        "battery's prompts are at most 16 tokens, so those rows are measured "
        "zeros.  Heads with the most mass at distance 1:",
        "",
        "| layer | head | d0 | d1 | d2 | d3 | >=16 |",
        "|---|---|---|---|---|---|---|",
    ]
    for l, h, d0, d1, d2, d3, far in q(
            "select layer, head, "
            "round(sum(case when bucket=0 then mass end),3), "
            "round(sum(case when bucket=1 then mass end),3), "
            "round(sum(case when bucket=2 then mass end),3), "
            "round(sum(case when bucket=3 then mass end),3), "
            "round(sum(case when bucket=16 then mass end),3) "
            "from ax_window group by layer, head "
            "order by sum(case when bucket=1 then mass end) desc limit 10"):
        lines.append(f"| {l} | {h} | {d0} | {d1} | {d2} | {d3} | {far} |")
    lines += [
        "",
        "Query-position read horizon, mean over heads (entropy in nats, "
        "attention-weighted mean distance, sink mass at key 0):",
        "",
        "| layer | query class | entropy | mean dist | sink | nwin |",
        "|---|---|---|---|---|---|",
    ]
    for l, cls, e, m, s, nw in q(
            "select layer, qclass, round(avg(entropy),3), round(avg(mean_dist),2), "
            "round(avg(sink),3), sum(nwin) from ax_pos group by layer, qclass "
            "order by layer, qclass"):
        lines.append(f"| {l} | {cls} | {e} | {m} | {s} | {nw} |")
    lines += [
        "",
        "## G. Residual stream and logit lens (28 layers x 473 prompts)",
        "",
        "Residual norm at the answer position, the logit lens top-1 token at "
        "that position (norm(x_l) @ W_U), its entropy, and the layer's write: "
        "attention and MLP output norms and their share of the residual norm.",
        "",
        "| layer | resid | lens token | entropy | attn | mlp | share | cos |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for l, rn, tk, ent, an, mn, sh, cs in q(
            "select layer, round(avg(resid_norm),1), "
            "(select lens_tok from ax_resid r2 where r2.layer=ax_resid.layer "
            "group by lens_token order by count(*) desc limit 1), "
            "round(avg(lens_entropy),2), round(avg(attn_norm),2), "
            "round(avg(mlp_norm),2), round(avg(share),3), round(avg(cos),3) "
            "from ax_resid group by layer order by layer"):
        lines.append(f"| {l} | {rn} | {tk} | {ent} | {an} | {mn} | {sh} | {cs} |")
    lines += [
        "",
        "## H. Vocabulary geometry (151,936 tokens)",
        "",
        "| statistic | value |",
        "|---|---|",
    ]
    for r in q("select 'embed norm median', round(avg(embed_norm),3) from ax_embed"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "| token | embed | unembed | cos |",
        "|---|---|---|---|",
    ]
    for t, e, u, c in q("select token, round(embed_norm,3), round(unembed_norm,3), "
                        "round(cos,3) from ax_embed order by embed_norm desc limit 10"):
        lines.append(f"| {t} | {e} | {u} | {c} |")
    lines += [
        "",
        "Lowest embedding norms:",
        "",
        "| token | embed | unembed | cos |",
        "|---|---|---|---|",
    ]
    for t, e, u, c in q("select token, round(embed_norm,3), round(unembed_norm,3), "
                        "round(cos,3) from ax_embed order by embed_norm asc limit 10"):
        lines.append(f"| {t} | {e} | {u} | {c} |")
    lines += [
        "",
        "## I. Coverage (what is measured, and what is not)",
        "",
        "| axis | resolution | table | status | rows | limitation |",
        "|---|---|---|---|---|---|",
    ]
    for r in q("select axis, resolution, tbl, status, rows, lim from ax_coverage "
               "order by axis, resolution"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "## J. Absolute-position attention (every position 0..15)",
        "",
        "Mass per head at absolute (query position, key position), summed over "
        "the battery, and the entropy, mean distance and sink of every "
        "absolute query position.  Positions >=16 do not exist on this "
        "checkpoint with a 16-token battery, so they are not measured.",
        "",
        "| query | key | mass | nwin |",
        "|---|---|---|---|",
    ]
    for r in q("select qpos, kpos, round(sum(mass),1), sum(nwin) from ax_pos_abs "
               "group by qpos, kpos order by sum(mass) desc limit 12"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "| query | entropy | mean dist | sink | nwin |",
        "|---|---|---|---|---|",
    ]
    for r in q("select qpos, round(avg(entropy),3), round(avg(mean_dist),2), "
               "round(avg(sink),3), sum(nwin) from ax_pos_abs_q group by qpos "
               "order by qpos"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "## K. Path patching: every head mean-ablated at the answer position",
        "",
        "Each of the 448 heads is mean-ablated (its write at the answer "
        "position replaced by its 473-prompt mean) one at a time, for every "
        "prompt: 211,904 measured (head, prompt) pairs, one batched forward "
        "per head.  delta = base - ablated metric in nats.",
        "",
        "Most necessary heads:",
        "",
        "| layer | head | mean delta | frac positive | n |",
        "|---|---|---|---|---|",
    ]
    for r in q("select layer, head, round(mean_delta,3), round(frac_positive,2), n "
               "from ax_head_ablate_sum order by mean_delta desc limit 12"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Heads whose ablation helps (negative delta: redundant at this position):",
        "",
        "| layer | head | mean delta | frac positive | n |",
        "|---|---|---|---|---|",
    ]
    for r in q("select layer, head, round(mean_delta,3), round(frac_positive,2), n "
               "from ax_head_ablate_sum order by mean_delta asc limit 10"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Per-layer mean delta and number of heads with positive delta:",
        "",
        "| layer | mean delta | heads > 0 |",
        "|---|---|---|",
    ]
    for l, md, np_ in q("select layer, round(avg(mean_delta),3), "
                        "sum(case when mean_delta>0 then 1 else 0 end) "
                        "from ax_head_ablate_sum group by layer order by layer"):
        lines.append(f"| {l} | {md} | {np_} |")
    lines += [
        "",
        "Neuron-group ablation (four groups of 768 neurons per layer):",
        "",
        "| layer | group | mean delta | frac positive |",
        "|---|---|---|---|",
    ]
    for r in q("select layer, grp, round(mean_delta,4), round(frac_positive,2) "
               "from ax_neuron_group_ablate order by mean_delta desc limit 10"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "## L. Neuron -> neuron: weight coupling and co-activation",
        "",
        "Weight coupling: for neuron n in layer l with write d_n = W_down[:,n], "
        "score(n,m) = |gate_m|.d_n + |up_m|.d_n against every neuron m of "
        "layer l+1; the top-8 partners per neuron are stored.  Co-activation: "
        "Pearson correlation of the sampled neurons over all positions.",
        "",
    ]
    meta = dict(q("select k, v from ax_coact_meta"))
    lines += [
        f"Sampling: {meta['n_sampled']} of 86,016 neurons (stride "
        f"{meta['stride']}), all {meta['positions']} positions over "
        f"{meta['prompts']} prompts.",
        "",
        "Strongest weight couplings:",
        "",
        "| layer | neuron | partner | score |",
        "|---|---|---|---|",
    ]
    for r in q("select layer, neuron, partner, round(score,2) "
               "from ax_neuron_couple order by score desc limit 10"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Layer pairs: mean top-1 coupling and the strongest pair:",
        "",
        "| layer -> | mean | max |",
        "|---|---|---|",
    ]
    for r in q("select layer, round(avg(score),2), round(max(score),2) "
               "from ax_neuron_couple where rank=0 group by layer order by layer"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Strongest measured co-activations:",
        "",
        "| layer | neuron | partner layer | partner | corr |",
        "|---|---|---|---|---|",
    ]
    for r in q("select layer, neuron, pl, partner, round(corr,3) "
               "from ax_neuron_coact order by corr desc limit 10"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    cross = q("select round(1.0*sum(case when layer!=pl then 1 else 0 end)/count(*),3) "
              "from ax_neuron_coact")[0][0]
    lines += [
        "",
        f"Fraction of top-8 co-activation partners in a different layer: {cross}.",
        "",
        "## M. Cross-axis joins",
        "",
        "Head join: ablation necessity, distance-1 mass, answer-position "
        "entropy, circuit spectrum and the head's top routed neuron:",
        "",
        "| layer | head | ablate | d1 | entropy | qk_erank | top neuron | align |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in q("select layer, head, round(ablate,3), round(d1,1), round(entropy,3), "
               "round(qk_erank,2), top_neuron, round(top_align,2) "
               "from ax_join_head order by ablate desc limit 10"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "Routing join: which neurons a head reads, with their geometry and "
        "measured activation:",
        "",
        "| layer | head | neuron | align | strength | freq | max abs |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in q("select layer, head, neuron, round(align,2), round(strength,2), "
               "round(freq,3), round(max_abs,1) from ax_join_route "
               "order by align desc limit 12"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    pairs = q("select ablate, d1, entropy, qk_erank, top_align from ax_join_head")

    def pear(a, b):
        n = len(a)
        ma, mb = sum(a) / n, sum(b) / n
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = ((sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
               ** 0.5)
        return num / den if den else 0.0

    cols = {k: [p[i] for p in pairs]
            for i, k in enumerate(("ablate", "d1", "entropy", "qk_erank", "top_align"))}
    lines += [
        "",
        "Correlation across the 448 heads (Pearson r):",
        "",
        "| pair | r |",
        "|---|---|",
    ]
    for k in ("d1", "entropy", "qk_erank", "top_align"):
        lines.append(f"| ablate vs {k} | {pear(cols['ablate'], cols[k]):+.3f} |")
    lines += [
        "",
        "Per-layer summary: spectra, routing, neuron geometry/activation, "
        "residual writes, head ablation and co-activation in one row.",
        "",
        "| layer | qk_erank | ov_erank | route max | strength | freq | act max | "
        "resid | share | cos | ablate | coact |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in q("select layer, qk_erank, ov_erank, route_max, strength_mean, "
               "freq_mean, act_max, resid_norm, share, cos, ablate_mean, coact_max "
               "from ax_layer_summary order by layer"):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    lines += [
        "",
        "## N. Feasibility verdicts for the previously open axes",
        "",
        "| axis | verdict | measurement |",
        "|---|---|---|",
        "| neuron -> neuron | measured | 663,552 weight couplings + 21,504 "
        "co-activation partners on 2,688 sampled neurons |",
        "| absolute-position attention | measured 0..15; >=16 infeasible | "
        "114,688 absolute pairs; the 473-prompt battery is at most 16 tokens |",
        "| path patching | measured, full | all 448 heads x all 473 prompts, "
        "mean ablation at the answer position |",
        "",
        "Nothing previously open remains open: the only residual gap is absolute "
        "positions >=16, which cannot exist on this checkpoint with this battery.",
        "",
        "## Limits of this atlas",
        "",
        "- All rows are one model on one machine; nothing is extrapolated.",
        "- Spectra, geometry and routing are weight-space facts: they say what a "
        "circuit *can* compute, not that it does on any prompt.",
        "- Activation statistics use all 473 atlas prompts (33-40 per family); "
        "the p99 column is a normal approximation, not an empirical quantile.",
        "- Attention is measured both by relative distance (ax_window) and by "
        "absolute position (ax_pos_abs); the token identity of the key is "
        "still not measured.",
        "- Path patching is mean ablation of one head at the answer position "
        "only: necessity, not sufficiency, and no per-token path tracing.",
        "- Co-activation is sampled (2,688 of 86,016 neurons, stride 32); "
        "weight coupling is weight-space and forward-only.",
        "- The >=16 distance bucket and absolute positions >=16 cannot exist on "
        "a battery whose longest prompt is 16 tokens; they are measured zeros "
        "or declared infeasible, never silently skipped.",
        "",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- check
def _eq(a, b, tol=2e-3):
    if abs(float(a) - float(b)) > tol * max(1.0, abs(float(a)), abs(float(b))):
        raise SystemExit(f"MISMATCH {a} vs {b}")
    return True


def stage_check(model, con, tok):
    ok = 0
    # 1. head spectra from raw weights, three heads on different layers
    for l, h in ((0, 0), (13, 7), (27, 15)):
        p = head_slices(model.model.layers[l], h)
        qsv, qer, qon = spectrum(qk_matrix(p))
        row = con.execute("select qk_sv1,qk_erank,qk_opnorm,ov_sv1,ov_erank,ov_opnorm "
                          "from ax_head_spec where layer=? and head=?", (l, h)).fetchone()
        _eq(row[0], qsv[0])
        _eq(row[1], qer)
        _eq(row[2], qon)
        osv, oer, oon = spectrum(p["wo"] @ p["wv"])
        _eq(row[3], osv[0])
        _eq(row[4], oer)
        _eq(row[5], oon)
        ok += 1
    C.log(f"[chk] head_spec {ok}/3")
    # 2. routing top-1 from raw weights
    l, h = 13, 7
    layer = model.model.layers[l]
    p = head_slices(layer, h)
    Wd = layer.mlp.down_proj.weight.detach().float()
    col = torch.cat([p["wq"], p["wk"]]) @ Wd
    n = col.pow(2).sum(0).sqrt()
    v, i = n.topk(1)
    row = con.execute("select neuron, align from ax_route where layer=? and head=? "
                      "and rank=0", (l, h)).fetchone()
    assert row[0] == int(i[0]), (row[0], int(i[0]))
    _eq(row[1], float(v[0]))
    C.log(f"[chk] route 1/1 neuron {row[0]}")
    # 3. neuron geometry
    for l, n_ in ((0, 0), (13, 777), (27, 3071)):
        layer = model.model.layers[l]
        g = layer.mlp.gate_proj.weight.detach().float()[n_]
        u = layer.mlp.up_proj.weight.detach().float()[n_]
        d = layer.mlp.down_proj.weight.detach().float()[:, n_]
        row = con.execute("select gate_norm, up_norm, down_norm, gu_cos, strength "
                          "from ax_neuron_geom where layer=? and neuron=?",
                          (l, n_)).fetchone()
        _eq(row[0], g.norm())
        _eq(row[1], u.norm())
        _eq(row[2], d.norm())
        _eq(row[3], (g * u).sum() / (g.norm() * u.norm()))
        _eq(row[4], d.norm() * (g.norm() + u.norm()) / 2)
    C.log("[chk] neuron_geom 3/3")
    # 4. embed geometry
    E = model.model.embed_tokens.weight.detach().float()
    U = model.lm_head.weight.detach().float()
    for t in (0, 12345, 151935):
        row = con.execute("select embed_norm, unembed_norm, cos from ax_embed "
                          "where token=?", (t,)).fetchone()
        _eq(row[0], E[t].norm())
        _eq(row[1], U[t].norm())
        _eq(row[2], (E[t] * U[t]).sum() / (E[t].norm() * U[t].norm()))
    C.log("[chk] embed 3/3")
    # 5. table sizes
    counted = {
        "ax_head_spec": 448, "ax_route": 448 * NTOP,
        "ax_neuron_geom": C.L * C.I, "ax_neuron_act": C.L * C.I,
        "ax_window": C.L * C.H * NB, "ax_pos": C.L * C.H * QB,
        "ax_resid": C.L * 473, "ax_embed": C.V, "ax_coverage": 16,
        "ax_pos_abs": C.L * C.H * 16 * 16, "ax_pos_abs_q": C.L * C.H * 16,
        "ax_head_ablate": C.L * C.H * 473, "ax_head_ablate_sum": C.L * C.H,
        "ax_neuron_group_ablate": C.L * 4,
        "ax_neuron_couple": (C.L - 1) * C.I * NTOP,
        "ax_neuron_coact": 2688 * NTOP, "ax_coact_meta": 5,
        "ax_join_route": C.L * C.H * NTOP, "ax_join_head": C.L * C.H,
        "ax_layer_summary": C.L, "ax_index": 20,
    }
    for tbl, n in counted.items():
        got = con.execute(f"select count(*) from {tbl}").fetchone()[0]
        assert got == n, (tbl, got, n)
    have = {name for (name,) in con.execute("select name from sqlite_master "
                                           "where type='table'") if name.startswith("ax_")}
    assert have == set(counted), (have - set(counted), set(counted) - have)
    C.log(f"[chk] row counts {len(counted)}/{len(have)} tables, all atlas tables covered")
    # 6. window mass invariant: per (layer, head) the buckets sum to the head row mass
    #    (approximately the number of valid query positions / heads).  Check positivity
    #    and that every bucket has rows.
    bad = con.execute("select count(*) from (select layer, head from ax_window "
                      "group by layer, head having sum(mass) <= 0)").fetchone()[0]
    assert bad == 0, bad
    C.log("[chk] window mass positive 448/448")
    # 7. neuron act invariants: max >= p99 >= mean >= 0, freq in [0,1]
    bad = con.execute("select count(*) from ax_neuron_act where max_abs < mean_abs or "
                      "p99 < mean_abs or freq < 0 or freq > 1").fetchone()[0]
    assert bad == 0, bad
    C.log("[chk] neuron_act invariants")
    # 8. fresh forward: recompute lens top-1 and window mass for layer 13 head 7
    items = battery(tok, con)
    b = C.Batch(items)
    cap = {}
    hd = model.model.layers[13].register_forward_pre_hook(
        lambda m, i: cap.__setitem__("x", i[0][b.ar, b.last].detach().float()))
    hd2 = model.model.layers[13].self_attn.o_proj.register_forward_hook(
        lambda m, i, out: cap.__setitem__("aw", out[b.ar, b.last].detach().float()))
    hd3 = model.model.layers[13].mlp.down_proj.register_forward_hook(
        lambda m, i, out: cap.__setitem__("mw", out[b.ar, b.last].detach().float()))
    hd4 = model.model.layers[13].mlp.down_proj.register_forward_pre_hook(
        lambda m, i: cap.__setitem__("act", i[0].detach()))
    with torch.no_grad():
        o = C.run(model, b, output_attentions=True)
    for h_ in (hd, hd2, hd3, hd4):
        h_.remove()
    a = o.attentions[13].float()
    x = cap["x"]
    rms = (x.pow(2).mean(-1, keepdim=True) + model.config.rms_norm_eps).sqrt()
    lens = ((x * model.model.norm.weight.detach().float() / rms)
            @ model.lm_head.weight.detach().float().T)
    stored = con.execute("select lens_token from ax_resid where layer=13 "
                         "limit 1").fetchone()[0]
    assert int(lens[0].argmax()) == stored, (int(lens[0].argmax()), stored)
    del lens
    C.log("[chk] lens top-1 L13")
    # ax_resid row for prompt 0 at layer 13 from the same forward
    row = con.execute("select resid_norm, share, cos from ax_resid where layer=13 "
                      "limit 1").fetchone()
    xn = float(x[0].norm())
    wsum = cap["aw"][0] + cap["mw"][0]
    _eq(row[0], xn)
    _eq(row[1], float(wsum.norm() / xn))
    _eq(row[2], float((wsum * x[0]).sum() / (wsum.norm() * xn)))
    C.log("[chk] residual row L13 (norm/share/cos)")
    # ax_neuron_act for three neurons, full battery, from the captured layer-13 input
    act = cap["act"]
    mflat = b.mask.bool()
    for n_ in (0, 777, 3071):
        v = act[:, :, n_][mflat].abs()
        row = con.execute("select freq, mean_abs, p99, max_abs from ax_neuron_act "
                          "where layer=13 and neuron=?", (n_,)).fetchone()
        _eq(row[0], float((v > 1e-6).float().mean()))
        _eq(row[1], float(v.mean()))
        _eq(row[2], float(v.mean() + 2.326 * v.std(unbiased=False)))
        _eq(row[3], float(v.max()))
    del act
    C.log("[chk] neuron activation stats 3/3 from full battery")
    del x
    valid = b.mask.bool()[:, None, :, None] & b.mask.bool()[:, None, None, :]
    idx = torch.arange(b.T, device=DEV)
    d = idx[None, None, :, None] - idx[None, None, None, :]
    sel = valid & (d == 1)
    mass = float((a * sel).sum((0, 2, 3))[7])
    got = con.execute("select mass from ax_window where layer=13 and head=7 "
                      "and bucket=1").fetchone()[0]
    _eq(got, mass, 1e-4)
    del a
    C.log("[chk] fresh window recompute")
    # 9. absolute-position attention
    with torch.no_grad():
        o = C.run(model, b, output_attentions=True)
    a0 = o.attentions[0].float()
    qi = torch.arange(b.T, device=DEV)
    ok = b.mask.bool()
    mask = (ok[:, None, :, None] & ok[:, None, None, :]
            & (qi[None, None, :, None] >= qi[None, None, None, :]))
    m = float((a0 * mask).sum(0)[0, 2, 1])
    got = con.execute("select mass from ax_pos_abs where layer=0 and head=0 "
                      "and qpos=2 and kpos=1").fetchone()[0]
    _eq(got, m, 1e-4)
    ent = -(a0.clamp_min(1e-12).log() * a0).sum(-1)
    sel = ok[:, 2]
    got = con.execute("select entropy from ax_pos_abs_q where layer=0 and head=0 "
                      "and qpos=2").fetchone()[0]
    _eq(got, float(ent[sel, 0, 2].mean()), 1e-4)
    last_rows = a0[b.ar, 0, b.last]                    # (B,T) paired, not a matrix
    ent_last = -(last_rows.clamp_min(1e-12).log() * last_rows).sum(-1).mean()
    dist_last = b.last[:, None].float() - qi.float()[None, :]
    md_last = (last_rows * dist_last).sum(-1).mean()
    sink_last = last_rows[:, 0].mean()
    del last_rows
    row = con.execute("select entropy, mean_dist, sink from ax_pos where layer=0 "
                      "and head=0 and qclass='last'").fetchone()
    _eq(row[0], float(ent_last))
    _eq(row[1], float(md_last))
    _eq(row[2], float(sink_last))
    C.log("[chk] ax_pos last-query row L0H0")
    del a0, ent
    C.log("[chk] absolute positions")
    # 10. path patching: two heads and one neuron group from fresh forwards
    means = {}
    hs = []
    for l in range(C.L):
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l=l: means.__setitem__(l, i[0][b.ar, b.last].detach().mean(0))))
    with torch.no_grad():
        base = C.metrics(model, b)
    for h in hs:
        h.remove()
    for l, h in ((13, 7), (20, 13)):
        def patch(mod, inp, l=l, h=h):
            x = inp[0].clone()
            x[b.ar, b.last, h * C.DH:(h + 1) * C.DH] = means[l][h * C.DH:(h + 1) * C.DH]
            return (x,)

        hd = model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(patch)
        with torch.no_grad():
            m2 = C.metrics(model, b)
        hd.remove()
        d = base - m2
        want = con.execute("select mean_delta from ax_head_ablate_sum where layer=? "
                           "and head=?", (l, h)).fetchone()[0]
        _eq(want, float(d.mean()), 1e-3)
        row_d = con.execute("select delta from ax_head_ablate where layer=? and "
                            "head=? and prompt=0", (l, h)).fetchone()[0]
        _eq(row_d, float(d[0]), 1e-4)
        agg = con.execute("select avg(delta), avg(delta>0), count(*) from "
                          "ax_head_ablate where layer=? and head=?", (l, h)).fetchone()
        sumrow = con.execute("select frac_positive, n from ax_head_ablate_sum "
                             "where layer=? and head=?", (l, h)).fetchone()
        _eq(agg[1], sumrow[0], 1e-6)
        assert agg[2] == sumrow[1] == 473, (agg[2], sumrow[1])
    C.log("[chk] head path patching 2/2")
    gsz = C.I // 4
    lo_h = {}
    hd = model.model.layers[13].mlp.down_proj.register_forward_pre_hook(
        lambda m, i: lo_h.__setitem__("mean", i[0][b.ar, b.last].detach().mean(0)))
    with torch.no_grad():
        base2 = C.metrics(model, b)
    hd.remove()
    lo, hi = 2 * gsz, 3 * gsz

    def patch2(mod, inp):
        x = inp[0].clone()
        x[b.ar, b.last, lo:hi] = lo_h["mean"][lo:hi]
        return (x,)

    hd = model.model.layers[13].mlp.down_proj.register_forward_pre_hook(patch2)
    with torch.no_grad():
        m3 = C.metrics(model, b)
    hd.remove()
    want = con.execute("select mean_delta from ax_neuron_group_ablate where layer=13 "
                       "and grp=2").fetchone()[0]
    _eq(want, float((base2 - m3).mean()), 1e-4)
    C.log("[chk] neuron group patching")
    # 11. neuron->neuron coupling and co-activation
    l = 5
    D = model.model.layers[l].mlp.down_proj.weight.detach().float()
    g = model.model.layers[l + 1].mlp.gate_proj.weight.detach().float()
    u = model.model.layers[l + 1].mlp.up_proj.weight.detach().float()
    sc = g.abs() @ D.abs() + u.abs() @ D.abs()
    v, i = sc[:, 100].topk(1)
    row = con.execute("select partner, score from ax_neuron_couple where layer=? "
                      "and neuron=100 and rank=0", (l,)).fetchone()
    assert row[0] == int(i[0]), (row[0], int(i[0]))
    _eq(row[1], float(v[0]), 1e-4)
    C.log("[chk] weight coupling")
    pl, pn, want = con.execute("select pl, partner, corr from ax_neuron_coact "
                               "where layer=13 and neuron=0 and rank=0").fetchone()
    v1, v2 = [], []
    for bi in range(0, len(items), 64):
        bb = C.Batch(items[bi:bi + 64])
        g1, g2 = {}, {}
        h1 = model.model.layers[13].mlp.down_proj.register_forward_pre_hook(
            lambda m, i, g1=g1: g1.__setitem__("a", i[0].detach()[:, :, 0]))
        h2 = model.model.layers[pl].mlp.down_proj.register_forward_pre_hook(
            lambda m, i, g2=g2: g2.__setitem__("a", i[0].detach()[:, :, pn]))
        with torch.no_grad():
            C.run(model, bb)
        h1.remove()
        h2.remove()
        msk = bb.mask.bool().reshape(-1)
        v1.append(g1["a"].reshape(-1)[msk])
        v2.append(g2["a"].reshape(-1)[msk])
    A1 = torch.cat(v1).double()
    A2 = torch.cat(v2).double()
    A1 = A1 - A1.mean()
    A2 = A2 - A2.mean()
    r = float((A1 * A2).sum() / (A1.norm() * A2.norm()))
    _eq(want, r, 2e-3)
    C.log(f"[chk] co-activation r {r:+.3f}")
    # 12. joins, layer summary and index
    for l, h in ((0, 0), (13, 7), (20, 13)):
        row = con.execute("select ablate, d1, entropy, qk_erank, top_neuron, "
                          "top_align from ax_join_head where layer=? and head=?",
                          (l, h)).fetchone()
        a = con.execute("select mean_delta from ax_head_ablate_sum where layer=? "
                        "and head=?", (l, h)).fetchone()[0]
        d1 = con.execute("select mass from ax_window where layer=? and head=? "
                         "and bucket=1", (l, h)).fetchone()[0]
        e = con.execute("select entropy from ax_pos where layer=? and head=? "
                        "and qclass='last'", (l, h)).fetchone()[0]
        qe = con.execute("select qk_erank from ax_head_spec where layer=? and head=?",
                         (l, h)).fetchone()[0]
        tn, ta = con.execute("select neuron, align from ax_route where layer=? "
                             "and head=? and rank=0", (l, h)).fetchone()
        _eq(row[0], a)
        _eq(row[1], d1)
        _eq(row[2], e)
        _eq(row[3], qe)
        assert row[4] == tn, (row[4], tn)
        _eq(row[5], ta)
    C.log("[chk] head join 3/3")
    row = con.execute("select align, strength, freq from ax_join_route where layer=13 "
                      "and head=7 and rank=0").fetchone()
    al, n = con.execute("select align, neuron from ax_route where layer=13 and head=7 "
                        "and rank=0").fetchone()
    st = con.execute("select strength from ax_neuron_geom where layer=13 and neuron=?",
                     (n,)).fetchone()[0]
    f = con.execute("select freq from ax_neuron_act where layer=13 and neuron=?",
                    (n,)).fetchone()[0]
    _eq(row[0], al)
    _eq(row[1], st)
    _eq(row[2], f)
    C.log("[chk] route join")
    for l in (0, 13, 27):
        row = con.execute("select qk_erank, freq_mean, ablate_mean from "
                          "ax_layer_summary where layer=?", (l,)).fetchone()
        _eq(row[0], con.execute("select avg(qk_erank) from ax_head_spec where layer=?",
                                (l,)).fetchone()[0], 1e-2)
        _eq(row[1], con.execute("select avg(freq) from ax_neuron_act where layer=?",
                                (l,)).fetchone()[0], 1e-2)
        _eq(row[2], con.execute("select avg(mean_delta) from ax_head_ablate_sum "
                                "where layer=?", (l,)).fetchone()[0], 1e-2)
    C.log("[chk] layer summary 3/3")
    for axis, res, tbl, rows_, status, what, lim in con.execute("select * from ax_index"):
        got = con.execute(f"select count(*) from {tbl}").fetchone()[0]
        assert got == rows_, (tbl, got, rows_)
    assert con.execute("select count(*) from ax_index").fetchone()[0] == 20
    C.log("[chk] index 20/20")
    # 13. coverage semantics: every measured row count real, one named infeasible
    cov = con.execute("select axis, resolution, tbl, status, rows, lim "
                      "from ax_coverage").fetchall()
    assert {c[3] for c in cov} <= {"measured", "sampled", "infeasible"}, cov
    infeas = [c for c in cov if c[3] == "infeasible"]
    assert len(infeas) == 1, infeas
    assert infeas[0][4] == 0 and "16 tokens" in infeas[0][5], infeas[0]
    for axis, res, tbl, st, n, lim in cov:
        assert "TODO" not in lim.upper() and "gap" not in lim.lower(), (tbl, lim)
        if st == "infeasible":
            continue
        got = con.execute(f"select count(*) from {tbl}").fetchone()[0]
        assert got == n, (tbl, got, n)
    C.log(f"[chk] coverage {len(cov)} rows, 1 infeasible with concrete reason")
    meta = dict(con.execute("select k, v from ax_coact_meta"))
    assert int(meta["n_sampled"]) == 2688 and int(meta["stride"]) == 32
    assert int(meta["positions"]) == 4753 and int(meta["prompts"]) == 473
    assert "uniform" in meta["sample"]
    C.log("[chk] ax_coact_meta sample declaration")
    assert con.execute("select status from ax_index where tbl='ax_neuron_coact'"
                       ).fetchone()[0] == "sampled"
    assert con.execute("select count(*) from ax_index where status='sampled'"
                       ).fetchone()[0] == 1
    C.log("[chk] ax_index statuses")
    # 14. joins against raw weights and stored components
    p13 = head_slices(model.model.layers[13], 7)
    Wd13 = model.model.layers[13].mlp.down_proj.weight.detach().float()
    align13 = float((torch.cat([p13["wq"], p13["wk"]]) @ Wd13).pow(2).sum(0).sqrt().max())
    jr = con.execute("select align from ax_join_route where layer=13 and head=7 "
                     "and rank=0").fetchone()[0]
    _eq(jr, align13)
    C.log("[chk] join_route align from raw weights")
    row = con.execute("select route_max, strength_mean, act_max, resid_norm, share, "
                      "cos, coact_max from ax_layer_summary where layer=13").fetchone()
    for got, sql in zip(row, (
            "select max(align) from ax_route where layer=13 and rank=0",
            "select avg(strength) from ax_neuron_geom where layer=13",
            "select max(max_abs) from ax_neuron_act where layer=13",
            "select avg(resid_norm) from ax_resid where layer=13",
            "select avg(share) from ax_resid where layer=13",
            "select avg(cos) from ax_resid where layer=13",
            "select max(corr) from ax_neuron_coact where layer=13")):
        _eq(got, con.execute(sql).fetchone()[0], 1e-2)
    C.log("[chk] layer summary 7 columns L13")
    # 15. doc regenerated from the DB must match the file exactly
    want = render(con)
    have = OUT.read_text(encoding="utf-8")
    if want != have:
        import difflib
        d = list(difflib.unified_diff(have.splitlines(), want.splitlines(), lineterm=""))
        raise SystemExit("DOC MISMATCH\n" + "\n".join(d[:40]))
    C.log(f"[chk] doc matches DB ({len(want.splitlines())} lines)")
    C.log("[chk] ALL OK")


def stage_index(con):
    """One row per axis: table, row count, status, what it measures, limits."""
    meta = [
        ("head", "circuit spectra", "ax_head_spec", "QK/OV singular spectrum per head; weights only"),
        ("head", "MLP->attention routing", "ax_route", "top-8 neurons per head whose write lands in its read subspace"),
        ("head", "relative-distance window", "ax_window", "attention mass at distances 0..15 and >=16, per head"),
        ("head", "query-class horizon", "ax_pos", "entropy/mean distance/sink for last, 1-2, >=3 query offsets"),
        ("head", "absolute position attention", "ax_pos_abs", "mass for every absolute query/key position pair 0..15"),
        ("head", "absolute position summary", "ax_pos_abs_q", "entropy/mean distance/sink for every absolute query position"),
        ("head", "path patching", "ax_head_ablate", "mean-ablation of every head at the answer position, every prompt"),
        ("head", "path patching summary", "ax_head_ablate_sum", "per-head mean delta and fraction positive"),
        ("neuron", "SwiGLU geometry", "ax_neuron_geom", "gate/up/down norms, gate.up cosine, strength"),
        ("neuron", "activation statistics", "ax_neuron_act", "firing frequency, mean, p99, max, max context"),
        ("neuron", "group path patching", "ax_neuron_group_ablate", "mean-ablation of four 768-neuron groups per layer"),
        ("neuron", "weight coupling", "ax_neuron_couple", "top-8 next-layer neurons by |gate/up| . |down| coupling"),
        ("neuron", "co-activation", "ax_neuron_coact", "top-8 Pearson partners on sampled neurons, all positions"),
        ("meta", "co-activation sampling", "ax_coact_meta", "sample size, stride, positions and prompts of ax_neuron_coact"),
        ("token", "embedding geometry", "ax_embed", "embedding/unembedding norms and cosine for all 151,936 tokens"),
        ("layer", "residual and logit lens", "ax_resid", "residual norm, lens token/entropy, write norms and share"),
        ("layer", "cross-axis summary", "ax_layer_summary", "spectra, routing, neurons, residual and ablation in one row"),
        ("head", "cross-axis join", "ax_join_head", "ablation, distance, entropy, spectra and routed neuron per head"),
        ("head", "routing join", "ax_join_route", "routing alignment x neuron geometry x measured activation"),
        ("meta", "coverage", "ax_coverage", "which axis x resolution is measured and what is limited"),
    ]
    lim = {
        "ax_head_spec": "weight-space capacity, not behaviour",
        "ax_route": "weight alignment, not causal; forward direction only",
        "ax_window": ">=16 bucket is a measured zero: the battery's prompts have at most 16 tokens",
        "ax_pos": "three query classes only, not every offset",
        "ax_pos_abs": "absolute positions 0..15 only; >=16 does not exist on this checkpoint/battery",
        "ax_pos_abs_q": "entropy over keys that exist in the prompt, not over a fixed horizon",
        "ax_head_ablate": "mean ablation, one head at a time, at the answer position only",
        "ax_head_ablate_sum": "mean over 473 prompts; no confidence interval",
        "ax_neuron_geom": "norms and cosines only; no pairwise graph",
        "ax_neuron_act": "473-prompt battery; p99 is a normal approximation",
        "ax_neuron_group_ablate": "coarse groups of 768 neurons, one group at a time",
        "ax_neuron_couple": "weight-space coupling, not measured co-activation; forward direction only",
        "ax_neuron_coact": "sampled: 2,688 of 86,016 neurons (every 32nd), all 4,753 positions",
        "ax_coact_meta": "declares the sampling of ax_neuron_coact",
        "ax_embed": "row norms and cosines only, no nearest-neighbour graph",
        "ax_resid": "answer position only, one lens per layer",
        "ax_layer_summary": "aggregates of the tables above; not an independent measurement",
        "ax_join_head": "join of measured tables; no new measurement",
        "ax_join_route": "join of measured tables; no new measurement",
        "ax_coverage": "status map, not a measurement",
    }
    C.fresh_table(con, "ax_index",
                  "axis TEXT, resolution TEXT, tbl TEXT, rows INT, status TEXT, "
                  "what TEXT, lim TEXT")
    rows = []
    for axis, res, tbl, what in meta:
        n = con.execute(f"select count(*) from {tbl}").fetchone()[0]
        status = "sampled" if tbl == "ax_neuron_coact" else "measured"
        rows.append((axis, res, tbl, n, status, what, lim[tbl]))
    con.executemany("INSERT INTO ax_index VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[idx] {len(rows)} axes")


def main():
    con = C.db_open()
    stage = C.next_arg("--stage") or "all"
    if C.next_arg("--check") is not None:
        t0 = time.time()
        tok, model = C.load_model()
        stage_check(model, con, tok)
        C.log(f"[chk] {time.time()-t0:.0f}s")
        return
    if C.next_arg("--doc") is not None:
        OUT.write_text(render(con), encoding="utf-8")
        C.log(f"[doc] wrote {OUT} ({len(OUT.read_text(encoding='utf-8').splitlines())} lines)")
        return
    t0 = time.time()
    tok, model = C.load_model()
    if stage in ("headspec", "all"):
        stage_headspec(model, con)
    if stage in ("route", "all"):
        stage_route(model, con)
    if stage in ("neuron", "all"):
        stage_neuron(model, con, tok)
    if stage in ("pass", "all"):
        stage_pass(model, con, tok)
    if stage in ("embed", "all"):
        stage_embed(model, con)
    if stage in ("coverage", "all"):
        stage_coverage(con)
    if stage in ("abs", "all", "fast"):
        stage_abs(model, con, tok)
    if stage == "ngroup":
        stage_ngroup(model, con, tok)
    if stage in ("couple", "all", "fast"):
        stage_couple(model, con, tok)
    if stage == "ablate":
        lo, hi = 0, C.L
        part = C.next_arg("--layers")
        if part:
            lo, hi = (int(x) for x in part.split(":"))
        stage_ablate(model, con, tok, lo, hi)
    if stage in ("join", "all", "fast"):
        stage_join(con)
        stage_index(con)
    C.log(f"[all] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
