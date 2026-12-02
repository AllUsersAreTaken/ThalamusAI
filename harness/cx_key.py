"""Level 15: Plato's Key inside one model -- is the functional key low-dimensional?

Plato's Key (Hazy Research, 2026-11-25) swaps the hidden state at the last subject
token between two LLMs after a rotation fit in closed form, and reports that
(a) transfer peaks at 22-38 % of depth, (b) a 256-component compression keeps 74 %
of full transfer accuracy, and (c) 18 % of the recipient's *dark memories* -- facts
it stores but fails to recall -- are unlocked by the swap.

That experiment needs a donor model. The single-model version is the self-swap the
paper uses as its reference: replace the recipient's key for "Germany" with its own
key for "France" at layer l, and the answer flips. `pairs12` already contains
exactly those pairs (a clean prompt and a one-token counterfactual), and `patch2d`
already measured where a *full* residual patch recovers the answer. This level
asks the question the paper's compression result implies:

    how many dimensions of the key subspace are causally sufficient?

Stages
  key     for 9 minimal-pair families, layers L4-L14, at the flipped subject
          token: patch the counterfactual run with
            delta   x_cf + P_k (x_clean - x_cf)          (k = 8..256, 1024 = full)
            comp    mu + P_k (x_clean - mu)              (paper's compression)
            rand    random orthonormal k-subspace, 2 draws
            off     everything *but* the top-k subspace
          where P_k is the projector onto the top-k principal components of the
          pooled clean-key distribution at that layer. Recovery is normalised by
          the clean-vs-counterfactual gap, so 1.0 = full patch, 0.0 = no effect.
          Also records the key spectrum (how many dims the 353 keys actually use)
          and how much of the clean-counterfactual difference lies in the top-k.
  dark    the paper's dark-memory criterion on the 91 held-out RAG misses:
          does a paraphrased question, or three solved in-context memos, recover
          the answer the model failed to give? Then cross-tabulates the trained
          Part 11 router's fixes against that classification.

No training in `key`; `dark` only loads the existing router checkpoint.

python harness/cx_key.py --stage key
python harness/cx_key.py --stage dark
"""

from __future__ import annotations

import math
import random
import sqlite3
import time

import numpy as np
import torch

import cx_common as C
import cx_atlas12 as A

D, DH, H, L = C.D, C.DH, C.H, C.L
LAYERS = list(range(4, 15))
RANKS = [8, 16, 32, 64, 128, 256]
MIN_FAMS: list[str] = []


def log(*a):
    C.log(*a)


# ---------------------------------------------------------------- data

def load_min(con, tok):
    """Minimal pairs only: one token differs, so the flip position is a real key."""
    out = {}
    q = ("select family, idx, prompt, cf, flip, target, foil, ndiff from pairs12 "
         "where kind='min' order by family, idx")
    for fam, idx, prompt, cf, flip, tgt, foil, ndiff in con.execute(q):
        ids = tok.encode(prompt, add_special_tokens=False)
        cids = tok.encode(cf, add_special_tokens=False)
        if len(ids) != len(cids):
            raise SystemExit(f"{fam}#{idx}: pair length mismatch {len(ids)}/{len(cids)}")
        out.setdefault(fam, []).append(dict(task=fam, ids=ids, cf_ids=cids, flip=int(flip),
                                            target=tgt, foil=foil, idx=idx, ndiff=ndiff))
    return out


# ---------------------------------------------------------------- capture

@torch.no_grad()
def keys_at(model, ents, side, layers):
    """Residual at the flipped token, at the input of every layer in `layers`."""
    b = C.Batch([dict(task=e["task"], ids=e[side], target=e["target"], foil=e["foil"])
                 for e in ents])
    pos = torch.tensor([e["flip"] for e in ents], device="cuda")
    cap, hs = {}, []
    for l in layers:
        def pre(mod, inp, l=l):
            cap[l] = inp[0][b.ar, pos].detach().float()
        hs.append(model.model.layers[l].register_forward_pre_hook(pre))
    C.run(model, b)
    for h in hs:
        h.remove()
    return torch.stack([cap[l] for l in layers], 1)          # (N, nL, D)


@torch.no_grad()
def metric_at(model, ents, side):
    b = C.Batch([dict(task=e["task"], ids=e[side], target=e["target"], foil=e["foil"])
                 for e in ents])
    lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    lp = lg[b.ar, b.last]
    return lp[b.ar, b.target] - lp[b.ar, b.foil]


@torch.no_grad()
def patch_metric(model, ents, layer, vec):
    """Run the counterfactual prompt with the residual at the flip replaced by `vec`."""
    b = C.Batch([dict(task=e["task"], ids=e["cf_ids"], target=e["target"], foil=e["foil"])
                 for e in ents])
    pos = torch.tensor([e["flip"] for e in ents], device="cuda")

    def pre(mod, inp):
        x = inp[0].clone()
        x[b.ar, pos] = vec
        return (x,)
    h = model.model.layers[layer].register_forward_pre_hook(pre)
    lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    h.remove()
    lp = lg[b.ar, b.last]
    return lp[b.ar, b.target] - lp[b.ar, b.foil]


# ---------------------------------------------------------------- tables

def setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS key_scan (family TEXT, layer INT, mode TEXT, k INT, "
                "rec REAL, unlock REAL, n INT)")
    con.execute("CREATE TABLE IF NOT EXISTS key_own (family TEXT, layer INT, k INT, rec REAL, "
                "unlock REAL, n INT, effrank REAL, rank INT)")
    con.execute("CREATE TABLE IF NOT EXISTS key_spec (family TEXT, layer INT, k INT, energy REAL, "
                "diff_energy REAL, effrank REAL, n INT)")
    con.execute("CREATE TABLE IF NOT EXISTS key_dark (condition TEXT, n INT, acc REAL, note TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS key_dark_link (arm TEXT, dark_fixed INT, dark_n INT, "
                "nondark_fixed INT, nondark_n INT)")
    con.commit()


def clear(con, table, family=None):
    if family is None:
        con.execute(f"DELETE FROM {table}")
    else:
        con.execute(f"DELETE FROM {table} WHERE family=?", (family,))
    con.commit()


# ---------------------------------------------------------------- stage: key

def stage_key(tok, model, con, only=None):
    global MIN_FAMS
    pairs = load_min(con, tok)
    MIN_FAMS = [f for f in A.FAMS if f in pairs and (only is None or f == only)]
    log(f"[key] families {MIN_FAMS} | layers {LAYERS[0]}-{LAYERS[-1]} | ranks {RANKS}")
    if only:
        clear(con, "key_scan", only)
        clear(con, "key_spec", only)
    else:
        clear(con, "key_scan")
        clear(con, "key_spec")

    # capture clean and counterfactual keys once, for every family and layer
    ck, xk, mcl, mcf = {}, {}, {}, {}
    t0 = time.time()
    for fam in MIN_FAMS:
        ents = pairs[fam]
        ck[fam] = keys_at(model, ents, "ids", LAYERS)
        xk[fam] = keys_at(model, ents, "cf_ids", LAYERS)
        mcl[fam] = metric_at(model, ents, "ids")
        mcf[fam] = metric_at(model, ents, "cf_ids")
        log(f"[key] {fam:12s} n {len(ents):2d} flip {ents[0]['flip']:2d} | clean "
            f"{float(mcl[fam].mean()):+6.2f} cf {float(mcf[fam].mean()):+6.2f} "
            f"cf acc {float((mcf[fam] > 0).float().mean()):.2f} ({time.time()-t0:.0f}s)")

    pooled = {li: torch.cat([ck[f][:, li] for f in MIN_FAMS]) for li in range(len(LAYERS))}
    mu = {li: pooled[li].mean(0, keepdim=True) for li in range(len(LAYERS))}

    # spectrum of the pooled key distribution at each layer
    for li, l in enumerate(LAYERS):
        K = pooled[li] - mu[li]
        U, S, Vt = torch.linalg.svd(K, full_matrices=False)
        lam = (S ** 2).cpu().numpy()
        energy = np.cumsum(lam) / lam.sum()
        p = lam / lam.sum()
        effrank = float(1.0 / (p ** 2).sum())
        kmax = len(lam) - 1
        base = {k: float(energy[min(k, kmax) - 1]) for k in RANKS}
        # difference energy in the same basis, per family
        for fam in MIN_FAMS:
            diff = ck[fam][:, li] - xk[fam][:, li]
            proj = []
            for k in RANKS:
                U_k = Vt[:k]
                proj.append(float((((diff @ U_k.T) ** 2).sum(1)).sum() / (diff ** 2).sum()))
            con.executemany("INSERT INTO key_spec VALUES (?,?,?,?,?,?,?)",
                            [(fam, l, k, base[k], pe, effrank, len(ck[fam]))
                             for k, pe in zip([r for r in RANKS if r <= kmax], proj)])
        con.commit()
        log(f"[key] L{l:2d} key spectrum: top8 {base[8]:.3f} 16 {base[16]:.3f} 64 {base[64]:.3f} "
            f"128 {base[128]:.3f} 256 {base[256]:.3f} | effective rank {effrank:.1f}")

    def basis(li, k, seed=None):
        if seed is None:
            K = pooled[li] - mu[li]
            _, _, Vt = torch.linalg.svd(K, full_matrices=False)
            return Vt[:k]
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(D, k, device="cuda", generator=g))
        return Q.T

    t0 = time.time()
    for fam in MIN_FAMS:
        ents = pairs[fam]
        gap = (mcl[fam] - mcf[fam]).clamp_min(0.5)

        def rec_of(m):
            return ((m - mcf[fam]) / gap).clamp(-2, 2)

        for li, l in enumerate(LAYERS):
            cl, cf_ = ck[fam][:, li], xk[fam][:, li]
            kmax = len(pooled[li]) - 1
            Uc = basis(li, min(256, kmax))
            # full patch = the clean key itself
            m = patch_metric(model, ents, l, cl)
            rows = [(fam, l, "full", 1024, float(rec_of(m).mean()),
                     float((m > 0).float().mean()), len(ents))]
            for k in [r for r in RANKS if r <= kmax]:
                Uk = Uc[:k]
                diff = cl - cf_
                p = (diff @ Uk.T) @ Uk
                mm = patch_metric(model, ents, l, cf_ + p)
                rows.append((fam, l, "delta", k, float(rec_of(mm).mean()),
                             float((mm > 0).float().mean()), len(ents)))
                if k == 64:
                    mm = patch_metric(model, ents, l, cf_ + diff - p)
                    rows.append((fam, l, "off", k, float(rec_of(mm).mean()),
                                 float((mm > 0).float().mean()), len(ents)))
                if k == 128:
                    vec = mu[li] + ((cl - mu[li]) @ Uk.T) @ Uk
                    mm = patch_metric(model, ents, l, vec)
                    rows.append((fam, l, "comp", k, float(rec_of(mm).mean()),
                                 float((mm > 0).float().mean()), len(ents)))
            for seed in (11, 29):
                for k in (64, 128):
                    Uk = basis(li, k, seed=seed)
                    d = cl - cf_
                    p = (d @ Uk.T) @ Uk
                    mm = patch_metric(model, ents, l, cf_ + p)
                    rows.append((fam, l, f"rand{seed}", k, float(rec_of(mm).mean()),
                                 float((mm > 0).float().mean()), len(ents)))
            con.executemany("INSERT INTO key_scan VALUES (?,?,?,?,?,?,?)", rows)
        con.commit()
        best = con.execute("select layer,mode,k,rec from key_scan where family=? order by rec desc limit 1",
                           (fam,)).fetchone()
        k16 = con.execute("select rec from key_scan where family=? and mode='delta' and k=16 and layer=8",
                          (fam,)).fetchone()
        full8 = con.execute("select rec from key_scan where family=? and mode='full' and layer=8",
                            (fam,)).fetchone()
        log(f"[key] {fam:12s} best {best[2]} {best[1]} L{best[0]} rec {best[3]:+.2f} | "
            f"L8 k16 {k16[0]:+.2f} vs full {full8[0]:+.2f} ({time.time()-t0:.0f}s)")

    # held-out basis check: fit PCA on even-idx keys, evaluate odd-idx keys at k=64
    for fam in MIN_FAMS:
        ents = pairs[fam]
        od = [i for i, e in enumerate(ents) if e["idx"] % 2 == 1]
        if not od:
            continue
        sub = [ents[i] for i in od]
        odt = torch.tensor(od, device="cuda")
        for li, l in enumerate(LAYERS):
            parts = []
            for f in MIN_FAMS:
                ev_f = [i for i, e in enumerate(pairs[f]) if e["idx"] % 2 == 0]
                parts.append(ck[f][:, li][torch.tensor(ev_f, device="cuda")])
            Kall = torch.cat(parts)
            _, _, Vt = torch.linalg.svd(Kall - Kall.mean(0, keepdim=True), full_matrices=False)
            Uk = Vt[:64]
            cl = ck[fam][:, li][odt]
            cf_ = xk[fam][:, li][odt]
            m = patch_metric(model, sub, l, cf_ + ((cl - cf_) @ Uk.T) @ Uk)
            gap = (mcl[fam][odt] - mcf[fam][odt]).clamp_min(0.5)
            con.execute("INSERT INTO key_scan VALUES (?,?,?,?,?,?,?)",
                        (fam, l, "delta_ho", 64, float(((m - mcf[fam][odt]) / gap).mean()),
                         float((m > 0).float().mean()), len(sub)))
        con.commit()
    log("[key] held-out basis check stored as mode='delta_ho' (k=64)")


# ---------------------------------------------------------------- stage: dark

Q2P = {
    "What day is the launch?": "When is the launch?",
    "What color is the limit?": "Which color does the limit have?",
    "Where are the keys?": "The keys are in which room?",
    "Who is the contact?": "The contact is who?",
    "What is the passcode?": "Which word is the passcode?",
}


def paraphrase(e, tok):
    text = e["prompt"]
    for q, p in Q2P.items():
        if q in text:
            t2 = text.replace(q, p)
            return dict(e, task="para", prompt=t2, ids=tok.encode(t2, add_special_tokens=False))
    return None


def few_shot(e, demos, tok):
    text = "\n\n".join(d["prompt"] + " " + d["answer"] for d in demos) + "\n\n" + e["prompt"]
    return dict(e, task="shot", prompt=text, ids=tok.encode(text, add_special_tokens=False))


@torch.no_grad()
def outcomes(model, ents, bs=12):
    """Per-item metric (log p(target) - log p(foil)) at the last prompt token."""
    vals = []
    for i in range(0, len(ents), bs):
        b = C.Batch(ents[i:i + bs])
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append((lp[b.ar, b.target] - lp[b.ar, b.foil]).cpu())
    return torch.cat(vals)


def stage_dark(tok, model, con, seed=0):
    import cx_thal as T
    from cx_surgft import rag_split

    train, held = rag_split(tok, n=150, seed=1234)
    con.execute("DELETE FROM key_dark")
    con.execute("DELETE FROM key_dark_link")
    con.commit()
    base = outcomes(model, held)
    miss = base <= 0
    log(f"[dark] held {len(held)} memos | base acc {float((~miss).float().mean()):.3f} "
        f"({int((~miss).sum())}/{len(held)}) | misses {int(miss.sum())}")

    # the two rescue checks are only meaningful on misses
    miss_ents = [held[i] for i in range(len(held)) if bool(miss[i])]
    para = [paraphrase(e, tok) for e in miss_ents]
    assert all(p is not None for p in para), "question template not found in a RAG memo"
    p_out = outcomes(model, para, bs=8)

    # three solved memos of the same topic, then the memo (long prompts: small batch)
    qof = {}
    for e in train:
        for q in Q2P:
            if q in e["prompt"]:
                qof.setdefault(q, []).append(e)
    shot = []
    for e in miss_ents:
        q = next(qq for qq in Q2P if qq in e["prompt"])
        shot.append(few_shot(e, qof[q][:3], tok))
    s_out = outcomes(model, shot, bs=2)

    para_ok = p_out > 0
    shot_ok = s_out > 0
    dark = para_ok | shot_ok
    log(f"[dark] among {len(miss_ents)} misses: paraphrase rescues {int(para_ok.sum())} "
        f"({float(para_ok.float().mean()):.2f}), 3-shot rescues {int(shot_ok.sum())} "
        f"({float(shot_ok.float().mean()):.2f}), dark {int(dark.sum())}/{len(miss_ents)} "
        f"({float(dark.float().mean()):.2f})")
    con.executemany("INSERT INTO key_dark VALUES (?,?,?,?)", [
        ("base_acc", len(held), float((~miss).float().mean()), "held-out RAG memos"),
        ("miss_para_rescue", len(miss_ents), float(para_ok.float().mean()), "rephrased question"),
        ("miss_fewshot_rescue", len(miss_ents), float(shot_ok.float().mean()), "3 solved memos"),
        ("miss_dark_frac", len(miss_ents), float(dark.float().mean()),
         "rescued by paraphrase or 3-shot"),
    ])

    # cross-tabulate the Part 11 router's fixes against the dark classification
    for arm in ("thalamus", "lora"):
        try:
            obj, params, teardown = T.build_arm(model, arm, seed)
        except FileNotFoundError:
            continue
        out = outcomes(model, held)
        teardown()
        fixed = (out > 0) & miss                 # only base misses that the arm repairs
        fixed_m = fixed[miss]
        d_fix = int((fixed_m & dark).sum())
        nd_fix = int((fixed_m & ~dark).sum())
        log(f"[dark] {arm:9s} repairs {int(fixed.sum())}/{int(miss.sum())} misses | "
            f"dark {d_fix}/{int(dark.sum())} ({d_fix/max(int(dark.sum()),1):.2f}) | "
            f"non-dark {nd_fix}/{int((~dark).sum())} "
            f"({nd_fix/max(int((~dark).sum()),1):.2f})")
        con.execute("INSERT INTO key_dark_link VALUES (?,?,?,?,?)",
                    (arm, d_fix, int(dark.sum()), nd_fix, int((~dark).sum())))
        torch.cuda.empty_cache()
    con.commit()


def stage_own(tok, model, con):
    """Per-family key basis: fit on even-idx prompts, patch odd-idx prompts.

    The pooled basis in `key` answers "is one shared low-dim key space enough";
    this answers "how many dims does this family's own key need". With 20 fit
    prompts the rank is at most 19, so k=4/8/16 is the whole testable range --
    and if 8 dims already match the full patch, the key is far below the paper's
    128-256 components.
    """
    pairs = load_min(con, tok)
    fams = [f for f in A.FAMS if f in pairs]
    con.execute("DELETE FROM key_own")
    con.commit()
    for fam in fams:
        ents = pairs[fam]
        K = keys_at(model, ents, "ids", LAYERS)
        X = keys_at(model, ents, "cf_ids", LAYERS)
        mcl = metric_at(model, ents, "ids")
        mcf = metric_at(model, ents, "cf_ids")
        ev_i = [i for i, e in enumerate(ents) if e["idx"] % 2 == 0]
        od_i = [i for i, e in enumerate(ents) if e["idx"] % 2 == 1]
        evt = torch.tensor(ev_i, device="cuda")
        odt = torch.tensor(od_i, device="cuda")
        sub = [ents[i] for i in od_i]
        gap = (mcl[odt] - mcf[odt]).clamp_min(0.5)
        rows = []
        for li, l in enumerate(LAYERS):
            Kfit = K[:, li][evt]
            Kc = Kfit - Kfit.mean(0, keepdim=True)
            _, S, Vt = torch.linalg.svd(Kc, full_matrices=False)
            lam = (S ** 2).cpu().numpy()
            p = lam / lam.sum()
            eff = float(1.0 / (p ** 2).sum())
            rank = int((lam > 1e-12).sum())
            cl, cf_ = K[:, li][odt], X[:, li][odt]
            for k in (4, 8, 16):
                if k > rank:
                    continue
                Uk = Vt[:k]
                m = patch_metric(model, sub, l, cf_ + ((cl - cf_) @ Uk.T) @ Uk)
                rows.append((fam, l, k, float(((m - mcf[odt]) / gap).mean()),
                             float((m > 0).float().mean()), len(sub), eff, rank))
            # full patch on the same half, as the reference for this split
            m = patch_metric(model, sub, l, cl)
            rows.append((fam, l, rank + 1, float(((m - mcf[odt]) / gap).mean()),
                         float((m > 0).float().mean()), len(sub), eff, rank))
        con.executemany("INSERT INTO key_own VALUES (?,?,?,?,?,?,?,?)", rows)
        con.commit()
        best = con.execute("select layer,k,rec,effrank from key_own where family=? order by rec desc limit 1",
                           (fam,)).fetchone()
        k8 = con.execute("select rec from key_own where family=? and k=8 and layer=?",
                         (fam, best[0])).fetchone()
        log(f"[own] {fam:12s} effrank {best[3]:.1f} | best L{best[0]} k{best[1]} {best[2]:+.2f} "
            f"| k8 at that layer {k8[0]:+.2f}" if k8 else f"[own] {fam} best L{best[0]}")


def main():
    stage = C.next_arg("--stage") or "key"
    con = sqlite3.connect(str(C.DB))
    setup(con)
    tok, model = C.load_model()
    if stage == "key":
        stage_key(tok, model, con, only=C.next_arg("--family"))
    elif stage == "own":
        stage_own(tok, model, con)
    elif stage == "dark":
        stage_dark(tok, model, con)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    log(f"[key] stage {stage} done")


if __name__ == "__main__":
    main()
