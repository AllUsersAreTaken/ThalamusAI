"""Level 1: static weight-space connectome of Qwen3-0.6B (frozen weights only).

Three products, no forward passes:
  1. OV copy/suppress circuits per head: W_OV = W_O[:,h] W_V[kvh] pushed through
     the tied unembedding E.  For a sample of source tokens, does the head move
     that token's own logit up (copy) or down (anti-copy), and where does the
     token rank in the promoted distribution?
  2. Head-to-head composition: ||W_Q^(l2,h2) W_OV^(l1,h1)||_F for all 448x448
     pairs, and the same for W_K.  Raw norms plus a scale-free ratio.
  3. Every SwiGLU column of W_down projected through E -> top-5 promoted and
     top-5 suppressed tokens for all 86,016 neurons.

Caveats recorded in the db: (a) raw W_down columns ignore the gate/up factor and
any RMSNorm scale, so they are directions, not realised writes; (b) Qwen3 has
q_norm/k_norm, so composition norms are pre-norm and therefore approximate;
(c) OV analysis ignores the input-dependent attention weight.

python harness/cx_static.py [--skip-neurons] [--skip-comp] [--sample 256]
"""

from __future__ import annotations

import json
import sqlite3
import time

import torch

import cx_common as C

DEV = "cuda"


def head_tbl(sd, l, h):
    wo = sd[f"model.layers.{l}.self_attn.o_proj.weight"][:, h * C.DH : (h + 1) * C.DH]
    wv = sd[f"model.layers.{l}.self_attn.v_proj.weight"][(h // 2) * C.DH : ((h // 2) + 1) * C.DH]
    return wo, wv


def main():
    t_start = time.time()
    sd = C.load_weights()
    E = sd.get("lm_head.weight", sd["model.embed_tokens.weight"])  # tied
    C.log(f"[static] E {tuple(E.shape)} tied={sd.get('lm_head.weight') is None}")

    sample = int(C.next_arg("--sample") or 256)
    g = torch.Generator(device=DEV).manual_seed(1234)
    src = torch.randint(100, 151000, (sample,), generator=g, device=DEV)
    src = torch.unique(src)

    con = C.db_open()
    C.fresh_table(
        con,
        "heads_static",
        "layer INT, head INT, kv_head INT, copy_top1 REAL, copy_top5 REAL, copy_self REAL, "
        "copy_rank REAL, anti_self REAL, top_promoted TEXT, q_comp_rank INT, k_comp_rank INT",
    )
    con.commit()

    comp = torch.zeros(C.L, C.H, C.L, C.H)
    comp_k = torch.zeros(C.L, C.H, C.L, C.H)
    rows = []

    for l in range(C.L):
        for h in range(C.H):
            wo, wv = head_tbl(sd, l, h)
            wov = wo @ wv  # (D,D)
            # Columns of W_OV at the sampled source tokens, pushed through E.
            f = E @ (wov @ E[src].T)  # (V, S) logit change for each source token
            f_t = f.T
            tgt = f_t[torch.arange(len(src)), src]
            # rank of the source token inside its own promoted distribution
            rank = (f_t > tgt[:, None]).sum(1).float()
            top1 = (f_t.argmax(1) == src).float().mean()
            # top-5 membership: is src in the 5 largest?
            thresh = f_t.topk(6, dim=1).values[:, -1]
            top5 = (tgt >= thresh).float().mean()
            self_score = tgt.mean()
            anti = (-tgt).mean()
            topi = int(f_t.mean(1).argmax())
            # mean over source tokens of the promoted token distribution, top-1
            rows.append(
                (
                    l,
                    h,
                    h // 2,
                    float(top1),
                    float(top5),
                    float(self_score),
                    float(rank.mean()),
                    float(anti),
                    json.dumps([topi]),
                )
            )
            del f, f_t, wov
        C.log(f"[static] OV layer {l} done {time.time()-t_start:.0f}s")
    con.executemany(
        "INSERT INTO heads_static VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL)", rows
    )
    con.commit()

    if C.next_arg("--skip-comp") is None:
        # stack W_OV (448, D, D) once
        wov = torch.empty(C.L * C.H, C.D, C.D, device=DEV)
        for l in range(C.L):
            for h in range(C.H):
                wo, wv = head_tbl(sd, l, h)
                wov[l * C.H + h] = wo @ wv
        wq = torch.stack([sd[f"model.layers.{l}.self_attn.q_proj.weight"][h * C.DH : (h + 1) * C.DH] for l in range(C.L) for h in range(C.H)])
        wk = torch.stack([sd[f"model.layers.{l}.self_attn.k_proj.weight"][(h // 2) * C.DH : ((h // 2) + 1) * C.DH] for l in range(C.L) for h in range(C.H)])
        n_ov = wov.flatten(1).norm(dim=1)
        n_q = wq.flatten(1).norm(dim=1)
        n_k = wk.flatten(1).norm(dim=1)
        C.fresh_table(con, "comp", "l2 INT, h2 INT, l1 INT, h1 INT, q_norm REAL, k_norm REAL, q_rel REAL, k_rel REAL")
        crow = []
        for t in range(C.L * C.H):
            qn = torch.einsum("id,sdj->sij", wq[t], wov).flatten(1).norm(dim=1)
            kn = torch.einsum("id,sdj->sij", wk[t], wov).flatten(1).norm(dim=1)
            l2, h2 = divmod(t, C.H)
            for s in range(C.L * C.H):
                l1, h1 = divmod(s, C.H)
                crow.append((l2, h2, l1, h1, float(qn[s]), float(kn[s]), float(qn[s] / (n_q[t] * n_ov[s])), float(kn[s] / (n_k[t] * n_ov[s]))))
            if t % 64 == 0:
                C.log(f"[static] comp {t}/448 {time.time()-t_start:.0f}s")
        con.executemany("INSERT INTO comp VALUES (?,?,?,?,?,?,?,?)", crow)
        con.commit()
        del wov, crow
        torch.cuda.empty_cache()

    if C.next_arg("--skip-neurons") is None:
        C.fresh_table(con, "neurons", "layer INT, neuron INT, promote TEXT, suppress TEXT, promote_score REAL, suppress_score REAL")
        nrow = []
        for l in range(C.L):
            wd = sd[f"model.layers.{l}.mlp.down_proj.weight"]  # (D, I)
            best = torch.full((2, C.I), -1e30, device=DEV)
            besti = torch.zeros((2, C.I), dtype=torch.long, device=DEV)
            worst = torch.full((2, C.I), 1e30, device=DEV)
            worsti = torch.zeros((2, C.I), dtype=torch.long, device=DEV)
            for s in range(0, C.V, 16384):
                p = E[s : s + 16384] @ wd  # (chunk, I)
                v, i = p.topk(5, dim=0)
                # merge chunk top-5 into running top-5 (two-stage sort, exact)
                allv = torch.cat([best, v])
                alli = torch.cat([besti, i + s])
                best, idx = allv.topk(5, dim=0)
                besti = alli.gather(0, idx)
                vv, ii = (-p).topk(5, dim=0)
                allv = torch.cat([worst, vv])
                alli = torch.cat([worsti, ii + s])
                worst, idx = allv.topk(5, dim=0)
                worsti = alli.gather(0, idx)
            nrow.append((l, besti, worsti, best, worst))
            C.log(f"[static] neurons layer {l} {time.time()-t_start:.0f}s")
        from transformers import AutoTokenizer

        tk = AutoTokenizer.from_pretrained(str(C.SNAP))
        out = []
        for l, bi, wi, bv, wv_ in nrow:
            for n in range(C.I):
                out.append(
                    (
                        l,
                        n,
                        json.dumps([[int(i), tk.decode([int(i)])] for i in bi[:, n]]),
                        json.dumps([[int(i), tk.decode([int(i)])] for i in wi[:, n]]),
                        float(bv[:, n].mean()),
                        float(wv_[:, n].mean()),
                    )
                )
        con.executemany("INSERT INTO neurons VALUES (?,?,?,?,?,?)", out)
        con.commit()
        C.log(f"[static] neuron rows {len(out)}")

    C.db_set(con, "static_prompts", {"sample_tokens": int(len(src)), "layers": C.L})
    con.commit()
    C.log(f"[static] done {time.time()-t_start:.0f}s -> {C.DB}")


if __name__ == "__main__":
    main()
