"""Level 14: a per-token head-gain router ("thalamus") and its matched controls.

Parts 8-10 edited *static* structures: a fixed attribution map, a fixed 2-knob
dial, one fixed write direction. Every one of them had to compromise across tasks,
because one setting of a head gain cannot be right for a RAG memo and an induction
prompt at the same time. This level asks whether a 74K-parameter, per-token gain
router on the frozen checkpoint can break that trade-off, and whether it beats
two controls that spend the same budget the dumb way.

The router reads the residual stream at the inputs of L18, L19 and L20 (their
mean; 1024-d), runs 1024 -> 64 -> 128, and emits a log-gain for each of the 128
heads in L20-L27 at every token position:

    g = exp(clamp(a, -1.2, 1.2))        g in [0.30, 3.32]

Its last layer is zero-initialised, so g = 1.0 exactly at step 0: the router is
the identity function until it is trained. It is the only thing that trains; the
checkpoint stays frozen and no base weight is ever written.

Objective (equal weight per task per step, so the tasks genuinely collide):
  rag        150 unsorted, uncued RAG memos (target = updated value)
  induction  half of the atlas induction prompts (target token)
  ioi        half of the atlas ioi prompts
  factual    half of the atlas factual prompts
  anchor     KL(base || routed) on a 128-token wiki slice disjoint from the
             perplexity slice, weight 0.5, plus L2 on the log-gains, weight 0.05

Arms, all trained for the same number of steps on the same data order:
  thalamus   74K-param per-token router (the proposal)
  static     the same 128 gain scalars, input-independent (dynamic-vs-static test)
  lora       rank-3 LoRA on q_proj in L20-L27 = 73,728 params (parameter-matched
             weight edit on the same layers, identity-initialised the same way)

Everything is a forward hook. Checkpoints are resumable, so each run fits in a
foreground call.

Stages:
  smoke   identity check (g=1 must reproduce base exactly), gradient check, timing
  train   --arm thalamus|static|lora --seed 0 --steps 400   (resumable)
  eval    every finished arm + base + the Part 10 L25H5 x2 reference
  gains   answer-position gain vectors for the trained router, saved as npz
  state   PCA / between-family variance / k-means silhouette of those vectors

Tables: thal_run(arm, seed, step, ppl, ...), thal_fam(arm, seed, family, metric,
acc, n, split), thal_step(arm, seed, step, task, ce, kl, l2, gn), thal_state(...)

python harness/cx_thal.py --stage smoke
python harness/cx_thal.py --stage train --arm thalamus --seed 0 --steps 400
"""

from __future__ import annotations

import random
import sqlite3
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import cx_common as C
import cx_atlas12 as A
import cx_surgft as S
import cx_surg0 as G0
from cx_rag import build as build_rag

D, DH, H, L = C.D, C.DH, C.H, C.L
DOWN0, NDOWN = 20, 8
NGAIN = NDOWN * H                      # 128 heads in L20-L27
BOUND = 1.2
LR = 1e-3
BS = {"rag": 6, "induction": 8, "ioi": 8, "factual": 8}
KL_W = 0.5
L2_W = 0.05
TASKS = ["rag", "induction", "ioi", "factual"]
TRAINED = ("rag", "induction", "ioi", "factual")
CKPT = C.ROOT / "results/connectome"
WIKI_TOK = 15360                       # the perplexity slice, unchanged from S.ppl_eval
ANCHOR = (40000, 52000)                # disjoint from it


def log(*a):
    C.log(*a)


# ---------------------------------------------------------------- data

def data(tok, con):
    """Held-out halves for the three atlas tasks the router is trained on; the
    other nine families are collateral and are never trained on."""
    pairs = A.load_pairs(con, tok)
    rng = random.Random(7)
    tr, ev = {}, {}
    for fam in ("induction", "ioi", "factual"):
        e = pairs[fam][:]
        rng.shuffle(e)
        k = len(e) // 2
        tr[fam], ev[fam] = e[:k], e[k:]
    rag_tr = [e for e in build_rag(tok, 150, seed=1234) if e["task"] == "A_unsorted_nocue"]
    rag_ev = [e for e in build_rag(tok, 150, seed=1235) if e["task"] == "A_unsorted_nocue"]
    train = dict(tr, rag=rag_tr)
    evalset = {f: (ev[f] if f in ev else pairs[f]) for f in A.FAMS if f in pairs}
    evalset["rag"] = rag_ev
    return train, evalset


def wiki_slices(tok):
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(txt, add_special_tokens=False)
    return ids[:WIKI_TOK], ids[ANCHOR[0]:ANCHOR[1]]


# ---------------------------------------------------------------- router

class Thalamus(torch.nn.Module):
    """Per-token log-gain router over the 128 heads of L20-L27.

    mode='dyn'    a = MLP(mean(x_18, x_19, x_20))      (per token)
    mode='static' a = a learned (8,16) table            (same at every position)

    g = exp(clamp(a)) applied to each head's o_proj write. Zero-init output layer
    means g = 1 exactly, so an untrained router is bit-identical to the base model.
    """

    def __init__(self, mode="dyn", hidden=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        self.fc1 = torch.nn.Linear(D, hidden)
        self.fc2 = torch.nn.Linear(hidden, NGAIN)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)
        self.static = torch.nn.Parameter(torch.zeros(NDOWN, H))
        self.g = None
        self.a = None
        self.buf = []
        self.enabled = True
        self.hs = []

    def params(self):
        if self.mode == "static":
            return [self.static]
        return list(self.fc1.parameters()) + list(self.fc2.parameters())

    def attach(self, model):
        for li in (18, 19, 20):
            self.hs.append(model.model.layers[li].register_forward_pre_hook(
                self._make_pre(li), with_kwargs=True))
        for li in range(NDOWN):
            mod = model.model.layers[DOWN0 + li].self_attn.o_proj
            self.hs.append(mod.register_forward_hook(self._make_write(li, mod.weight)))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def _make_pre(self, li):
        def hook(mod, args, kwargs):
            if not self.enabled:
                self.g = self.a = None
                return None
            x = args[0] if args else kwargs["hidden_states"]
            if li == 18:
                self.buf = []
            self.buf.append(x)
            if li != 20:
                return None
            xin = torch.stack(self.buf).mean(0)          # read L18-L20, 1024-d
            if self.mode == "dyn":
                a = self.fc2(torch.tanh(self.fc1(xin)))
            else:
                a = self.static.reshape(1, 1, NGAIN).expand(xin.shape[0], xin.shape[1], NGAIN)
            self.a = a.clamp(-BOUND, BOUND)
            self.g = torch.exp(self.a).view(xin.shape[0], xin.shape[1], NDOWN, H)
            self.buf = []
            return None
        return hook

    def _make_write(self, li, W):
        def hook(mod, inp, out):
            if self.g is None:
                return None
            w = inp[0]
            if w.dim() != 3:
                return None
            B, T, F_ = w.shape
            g = self.g[:, :, li, :]                      # (B,T,H)
            wg = (w.view(B, T, H, DH) * g.unsqueeze(-1)).reshape(B, T, F_)
            return out + (wg - w) @ W.t()
        return hook


class LoraLate(torch.nn.Module):
    """Rank-3 LoRA on q_proj in L20-L27: 8 x 3 x (1024 + 2048) = 73,728 params."""

    def __init__(self, rank=3):
        super().__init__()
        self.rank = rank
        self.plist = torch.nn.ParameterList()
        for _ in range(L - DOWN0):
            self.plist.append(torch.nn.Parameter(
                torch.randn(self.rank, D, device="cuda") / (D ** 0.5)))
            self.plist.append(torch.nn.Parameter(
                torch.zeros(H * DH, self.rank, device="cuda")))
        self.hs = []
        self.enabled = True

    def params(self):
        return list(self.plist.parameters())

    def attach(self, model):
        for i, l in enumerate(range(DOWN0, L)):
            mod = model.model.layers[l].self_attn.q_proj
            A_, B_ = self.plist[2 * i], self.plist[2 * i + 1]
            self.hs.append(mod.register_forward_hook(
                lambda m, inp, out, A_=A_, B_=B_: None if not self.enabled
                else out + (inp[0] @ A_.T) @ B_.T))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []


def build_arm(model, arm, seed, load=True):
    """Return (object, params, teardown). `arm` is the DB label."""
    if arm in ("thalamus", "static"):
        obj = Thalamus(mode="dyn" if arm == "thalamus" else "static", seed=seed).cuda()
        path = CKPT / f"thal_{arm}_{seed}.pt"
        if load and path.exists():
            obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
        obj.attach(model)
        return obj, obj.params(), obj.detach
    if arm == "lora":
        obj = LoraLate(3)
        path = CKPT / f"thal_lora_{seed}.pt"
        if load and path.exists():
            obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
        obj.attach(model)
        return obj, obj.params(), obj.detach
    raise SystemExit(f"unknown arm {arm!r}")


# ---------------------------------------------------------------- eval

@torch.no_grad()
def eval_sets(model, evalset, chunk=16):
    out = {}
    for fam, ents in evalset.items():
        vals = []
        for i in range(0, len(ents), chunk):
            b = C.Batch(ents[i:i + chunk])
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            lp = lg[b.ar, b.last]
            vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
        v = torch.cat(vals)
        out[fam] = (float(v.mean()), float((v > 0).float().mean()), len(ents))
    return out


def summarise(fams):
    return float(np.mean([fams[t][1] for t in TRAINED]))


# ---------------------------------------------------------------- tables

def setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS thal_run (arm TEXT, seed INT, step INT, ppl REAL, "
                "mean_acc REAL, rag_acc REAL, ind_acc REAL, ioi_acc REAL, fac_acc REAL, note TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS thal_fam (arm TEXT, seed INT, family TEXT, metric REAL, "
                "acc REAL, n INT, split TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS thal_step (arm TEXT, seed INT, step INT, task TEXT, "
                "ce REAL, kl REAL, l2 REAL, gn REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS thal_state (arm TEXT, seed INT, k TEXT, v REAL)")
    con.commit()


# ---------------------------------------------------------------- stages

def stage_smoke(tok, model, con):
    train, evalset = data(tok, con)
    log(f"[smoke] train sizes " + " ".join(f"{k}:{len(v)}" for k, v in train.items())
        + " | eval " + " ".join(f"{k}:{len(v)}" for k, v in evalset.items()))
    b = C.Batch(train["rag"][:16])
    base = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    p0 = S.ppl_eval(model, tok)

    for arm in ("thalamus", "static", "lora"):
        obj, params, teardown = build_arm(model, arm, seed=0, load=False)
        n = sum(x.numel() for x in params)
        with torch.no_grad():
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        gap = float((lg - base).abs().max())
        ppl = S.ppl_eval(model, tok)
        log(f"[smoke] {arm:9s} {n:6,d} params | identity max|dlogit| {gap:.3e} | "
            f"ppl {ppl:.6f} vs {p0:.6f}")
        teardown()
        del obj, params
    torch.cuda.empty_cache()

    # gradient check + timing on the router only
    obj, params, teardown = build_arm(model, "thalamus", seed=0, load=False)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    wiki_ppl, anchor = wiki_slices(tok)
    t0 = time.time()
    for step in range(12):
        task = TASKS[step % len(TASKS)]
        items = train[task][:BS[task]]
        bb = C.Batch(items)
        out = model(input_ids=bb.ids, attention_mask=bb.mask, use_cache=False)
        ce = F.cross_entropy(out.logits[bb.ar, bb.last].float(), bb.target)
        s = (step * 97) % (len(anchor) - 129)
        wid = torch.tensor([anchor[s:s + 128]], device="cuda")
        obj.enabled = False
        with torch.no_grad():
            base_lg = model(input_ids=wid, use_cache=False).logits.float()
        obj.enabled = True
        rl = model(input_ids=wid, use_cache=False).logits.float()
        p = F.log_softmax(rl[:, :-1], -1).reshape(-1, rl.shape[-1])
        q = F.softmax(base_lg[:, :-1], -1).reshape(-1, base_lg.shape[-1])
        kl = F.kl_div(p, q, reduction="sum") / p.shape[0]
        l2 = (obj.a.float() ** 2).mean()
        loss = ce + KL_W * kl + L2_W * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if step == 0:
            log(f"[smoke] step0 ce {ce.item():.4f} kl {kl.item():.5f} l2 {float(l2):.5f} "
                f"|gridfc1| {float(obj.fc1.weight.grad.norm()):.4f} "
                f"|gridfc2| {float(obj.fc2.weight.grad.norm()):.4f} gn {float(gn):.2f}")
            assert float(obj.fc2.weight.grad.norm()) > 0, "router output layer gets no gradient"
        opt.step()
    dt = (time.time() - t0) / 12
    log(f"[smoke] {dt:.2f} s/step -> 400 steps ~ {400*dt/60:.1f} min")
    # after 12 steps the router must already be non-identity
    with torch.no_grad():
        model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
        g = obj.g.detach()
    log(f"[smoke] gains after 12 steps: mean|log g| {float((g.log()).abs().mean()):.4f} "
        f"max {float(g.max()):.3f} min {float(g.min()):.3f}")
    teardown()


def train_arm(tok, model, con, arm, seed, steps, fresh=False):
    train, evalset = data(tok, con)
    _, anchor = wiki_slices(tok)
    obj, params, teardown = build_arm(model, arm, seed, load=not fresh)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    path = CKPT / f"thal_{arm}_{seed}.pt"
    start = 0
    if path.exists() and not fresh:
        ck = torch.load(path, map_location="cuda")
        obj.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        log(f"[{arm}/{seed}] resumed at {start}")
    model.train()
    rng = random.Random(1000 * seed + 17)
    t0 = time.time()
    for step in range(start, steps):
        task = TASKS[step % len(TASKS)]
        items = rng.sample(train[task], min(BS[task], len(train[task])))
        bb = C.Batch(items)
        out = model(input_ids=bb.ids, attention_mask=bb.mask, use_cache=False)
        ce = F.cross_entropy(out.logits[bb.ar, bb.last].float(), bb.target)
        s = rng.randrange(0, len(anchor) - 129)
        wid = torch.tensor([anchor[s:s + 128]], device="cuda")
        obj.enabled = False
        with torch.no_grad():
            base_lg = model(input_ids=wid, use_cache=False).logits.float()
        obj.enabled = True
        rl = model(input_ids=wid, use_cache=False).logits.float()
        p = F.log_softmax(rl[:, :-1], -1).reshape(-1, rl.shape[-1])
        q = F.softmax(base_lg[:, :-1], -1).reshape(-1, base_lg.shape[-1])
        kl = F.kl_div(p, q, reduction="sum") / p.shape[0]
        l2 = (obj.a.float() ** 2).mean() if getattr(obj, "a", None) is not None else torch.zeros((), device="cuda")
        loss = ce + KL_W * kl + L2_W * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            con.execute("INSERT INTO thal_step VALUES (?,?,?,?,?,?,?,?)",
                        (arm, seed, step, task, float(ce), float(kl), float(l2), float(gn)))
            con.commit()
            log(f"[{arm}/{seed}] {step:4d} {task:9s} ce {float(ce):.4f} kl {float(kl):.6f} "
                f"l2 {float(l2):.5f} gn {float(gn):.2f} | {time.time()-t0:.0f}s")
        if (step + 1) % 50 == 0:
            torch.save({"step": step + 1, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    torch.save({"step": steps, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    teardown()
    model.eval()
    log(f"[{arm}/{seed}] done {steps} steps in {time.time()-t0:.0f}s -> {path.name}")


def stage_eval(tok, model, con, arms, seed=0, keep=False):
    train, evalset = data(tok, con)
    if not keep:
        con.execute("DELETE FROM thal_run")
        con.execute("DELETE FROM thal_fam")
        con.commit()
        fams0 = eval_sets(model, evalset)
        ppl0 = S.ppl_eval(model, tok)
        _write(con, "base", seed, 0, ppl0, fams0)

        # reference: Part 10's best small fixed knob, evaluated on the same sets
        ref = G0.scale_head(model, 25, 5, 2.0)
        fams = eval_sets(model, evalset)
        ppl = S.ppl_eval(model, tok)
        ref.remove()
        _write(con, "ref_dial_x2", seed, 0, ppl, fams)

    for arm in arms:
        sd = seed
        con.execute("DELETE FROM thal_run WHERE arm=? AND seed=?", (arm, sd))
        con.execute("DELETE FROM thal_fam WHERE arm=? AND seed=?", (arm, sd))
        con.commit()
        obj, params, teardown = build_arm(model, arm, sd)
        fams = eval_sets(model, evalset)
        ppl = S.ppl_eval(model, tok)
        teardown()
        _write(con, arm, sd, -1, ppl, fams)
        torch.cuda.empty_cache()


def stage_paired(tok, model, con, arms, seed=0):
    """Per-item McNemar on the 150 held-out RAG memos (the only task with headroom)."""
    from scipy.stats import binomtest
    train, evalset = data(tok, con)
    ents = evalset["rag"]

    @torch.no_grad()
    def outcomes(evalset_one):
        ok = []
        for i in range(0, len(evalset_one), 16):
            b = C.Batch(evalset_one[i:i + 16])
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            lp = lg[b.ar, b.last]
            ok.append((lp[b.ar, b.target] - lp[b.ar, b.foil] > 0).cpu().numpy())
        return np.concatenate(ok)

    base = outcomes(ents)
    for arm in arms:
        obj, params, teardown = build_arm(model, arm, seed)
        out = outcomes(ents)
        teardown()
        gain = int((~base & out).sum())
        loss = int((base & ~out).sum())
        p = float(binomtest(gain, gain + loss, 0.5).pvalue) if gain + loss else 1.0
        log(f"[paired] {arm:9s} base {int(base.sum())}/150 -> {int(out.sum())}/150 | "
            f"gained {gain} lost {loss} | McNemar p {p:.2e}")
        con.execute("INSERT INTO thal_state VALUES (?,?,?,?)",
                    (arm, seed, "mcnemar_p", p))
        con.execute("INSERT INTO thal_state VALUES (?,?,?,?)",
                    (arm, seed, "rag_gained", float(gain)))
        con.execute("INSERT INTO thal_state VALUES (?,?,?,?)",
                    (arm, seed, "rag_lost", float(loss)))
    con.commit()


def _write(con, arm, seed, step, ppl, fams):
    m = summarise(fams)
    con.execute("INSERT INTO thal_run VALUES (?,?,?,?,?,?,?,?,?,?)",
                (arm, seed, step, float(ppl), m,
                 fams["rag"][1], fams["induction"][1], fams["ioi"][1], fams["factual"][1], ""))
    con.executemany("INSERT INTO thal_fam VALUES (?,?,?,?,?,?,?)",
                    [(arm, seed, f, v[0], v[1], v[2], "held" if f in TRAINED else "all")
                     for f, v in fams.items()])
    con.commit()
    log(f"[eval] {arm:12s} ppl {ppl:.4f} | mean acc {m:.3f} | rag {fams['rag'][1]:.3f} "
        f"ind {fams['induction'][1]:.3f} ioi {fams['ioi'][1]:.3f} fac {fams['factual'][1]:.3f} "
        f"| metric rag {fams['rag'][0]:+.3f} ind {fams['induction'][0]:+.3f} "
        f"ioi {fams['ioi'][0]:+.3f} fac {fams['factual'][0]:+.3f} "
        f"| override {fams['override'][1]:.3f} dup {fams['dup_suppress'][1]:.3f} "
        f"anton {fams['antonym'][1]:.3f} sv {fams['sv_agree'][1]:.3f}")


@torch.no_grad()
def capture(model, obj, evalset):
    """Answer-position gains, prompt-mean gains and within-prompt sd."""
    gs, gps, gsds, fams, ntok = [], [], [], [], []
    for fam, ents in evalset.items():
        for i in range(0, len(ents), 16):
            b = C.Batch(ents[i:i + 16])
            obj.g = None
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            if obj.g is None:
                raise SystemExit("router produced no gains")
            gg = obj.g.reshape(len(b.items), obj.g.shape[1], -1).float()  # (B,T,128)
            m = b.mask.unsqueeze(-1).float()
            gs.append(gg[b.ar, b.last].cpu())
            gps.append(((gg * m).sum(1) / m.sum(1)).cpu())
            mu = (gg * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
            var = (((gg - mu) ** 2) * m).sum(1) / m.sum(1)
            gsds.append(var.clamp_min(0).sqrt().cpu())
            fams += [fam] * len(b.items)
            ntok += [len(it["ids"]) for it in b.items]
    return (torch.cat(gs).numpy(), torch.cat(gps).numpy(), torch.cat(gsds).numpy(),
            np.array(fams), np.array(ntok))


def stage_gains(tok, model, con, arms, seed=0):
    train, evalset = data(tok, con)
    for arm in arms:
        obj, params, teardown = build_arm(model, arm, seed)
        g, gpos, gsd, fam, ntok = capture(model, obj, evalset)
        teardown()
        path = CKPT / f"thal_gains_{arm}_{seed}.npz"
        np.savez_compressed(path, g=g, gpos=gpos, gsd=gsd, fam=fam, ntok=ntok)
        log(f"[gains] {arm}: {g.shape} -> {path.name} | mean|log g| {np.abs(np.log(g)).mean():.4f} "
            f"| frac |log g|>0.1 {float((np.abs(np.log(g)) > 0.1).mean()):.3f}")
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- state analysis

def _pca_ratio(X):
    X = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    lam = s ** 2
    lam = lam / lam.sum()
    pr = (lam.sum() ** 2) / (lam ** 2).sum()
    return lam[:5], pr


def _kmeans(X, k, seed=0, iters=40, restarts=6):
    best = None
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        Cc = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            d = ((X[:, None, :] - Cc[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            for j in range(k):
                if (lab == j).any():
                    Cc[j] = X[lab == j].mean(0)
        inertia = float(((X - Cc[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab.copy())
    return best[1]


def _silhouette(X, lab):
    Dm = np.linalg.norm(X[:, None] - X[None], axis=-1)
    ks = np.unique(lab)
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        same[i] = False
        if same.sum() == 0:
            continue
        a = Dm[i][same].mean()
        b = min(Dm[i][lab == j].mean() for j in ks if j != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def stage_state(con, arm, seed=0):
    z = np.load(CKPT / f"thal_gains_{arm}_{seed}.npz", allow_pickle=False)
    g, fam, ntok = z["g"], z["fam"], z["ntok"]
    gpos, gsd = z["gpos"], z["gsd"]
    a = np.log(g)                                    # (N,128)
    ap = np.log(gpos)
    mu = a.mean(0)
    sd = a.std(0) + 1e-9
    Z = (a - mu) / sd
    lam, pr = _pca_ratio(Z)
    log(f"[state] {arm}: N {len(a)} dim {a.shape[1]} | mean|log g| {np.abs(a).mean():.4f} "
        f"| PC var {lam[0]:.3f} {lam[1]:.3f} {lam[2]:.3f} | participation ratio {pr:.1f}")
    cos = ((a * ap).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ap, axis=1) + 1e-9)).mean()
    log(f"[state] per-token check: cos(log g at answer, log g averaged over the prompt) {cos:.3f}; "
        f"within-prompt relative sd of g {float((gsd / g).mean()):.3f} vs between-item sd of log g "
        f"{float(a.std(0).mean()):.3f}")
    Zc = Z - Z.mean(0)
    U, Sv, _ = np.linalg.svd(Zc, full_matrices=False)
    pc1 = U[:, 0] * Sv[0]
    lc = float(np.corrcoef(pc1, np.log(ntok))[0, 1])
    log(f"[state] corr(PC1 gain score, log prompt length) {lc:+.3f}")

    def r2(X):
        beta, *_ = np.linalg.lstsq(X, pc1, rcond=None)
        pred = X @ beta
        return 1 - ((pc1 - pred) ** 2).sum() / ((pc1 - pc1.mean()) ** 2).sum()

    fams_all = sorted(set(fam.tolist()))
    X1 = np.column_stack([np.ones(len(pc1)), np.log(ntok)])
    Xf = np.column_stack([np.ones(len(pc1))] + [(fam == f).astype(float) for f in fams_all[1:]])
    log(f"[state] PC1 R2: log length {r2(X1):.3f} | task family {r2(Xf):.3f}")
    mr = fam == "rag"
    lcr = float(np.corrcoef(np.log(ntok[mr]), np.abs(a[mr]).mean(1))[0, 1])
    log(f"[state] within-RAG corr(log length, mean|log g|) {lcr:+.3f} (n={int(mr.sum())})")

    fams = np.unique(fam)
    # between-family share of variance, per head, then averaged
    tot = a.var(0)
    between = np.zeros_like(tot)
    for f in fams:
        m = a[fam == f].mean(0)
        between += (fam == f).mean() * (m - mu) ** 2
    eta = float((between / (tot + 1e-12)).mean())
    log(f"[state] between-family variance share (mean eta^2) {eta:.3f}")

    # k-means on a 500-item subsample, silhouette for k=2..4
    idx = np.random.default_rng(0).choice(len(Z), min(500, len(Z)), replace=False)
    Zs = Z[idx]
    for k in (2, 3, 4):
        lab = _kmeans(Zs, k, seed=k)
        log(f"[state] k={k} silhouette {_silhouette(Zs, lab):+.3f}")

    for name, (li, h) in {"L25H5": (25 - DOWN0, 5), "L26H0": (26 - DOWN0, 0),
                          "L24H1": (24 - DOWN0, 1), "L27H15": (27 - DOWN0, 15)}.items():
        j = li * H + h
        means = {f: float(g[fam == f, j].mean()) for f in fams_all}
        sd_ = float(g[:, j].std())
        log(f"[state] {name:7s} mean g over items {float(g[:, j].mean()):.3f} sd {sd_:.3f} | "
            + " ".join(f"{f}:{means[f]:.2f}" for f in fams_all))
    # where does the router actually move the most, between families?
    var = between / (tot + 1e-12)
    order = np.argsort(-var)[:8]
    byname = []
    for j in order:
        li, h = divmod(int(j), H)
        byname.append(f"L{li+DOWN0}H{h}({var[j]:.2f})")
    log("[state] most task-dependent heads: " + ", ".join(byname))

    rr = {f: float(g[fam == f, 85].mean()) for f in fams}
    con.executemany("INSERT INTO thal_state VALUES (?,?,?,?)",
                    [(arm, seed, k, v) for k, v in
                     [("pc1", float(lam[0])), ("pc2", float(lam[1])), ("eta2", eta),
                      ("pr", float(pr)), ("mean_abs_logg", float(np.abs(a).mean())),
                      ("answer_vs_prompt_cos", float(cos)), ("len_corr_pc1", lc),
                      ("within_prompt_rel_sd", float((gsd / g).mean())),
                      ("g_L25H5_rag", rr.get("rag", float("nan"))),
                      ("g_L25H5_induction", rr.get("induction", float("nan")))]])
    con.commit()


# ---------------------------------------------------------------- driver

def main():
    stage = C.next_arg("--stage") or "smoke"
    seed = int(C.next_arg("--seed") or 0)
    con = sqlite3.connect(str(C.DB))
    setup(con)
    tok, model = C.load_model()
    if stage == "smoke":
        stage_smoke(tok, model, con)
    elif stage == "train":
        arm = C.next_arg("--arm")
        if not arm:
            raise SystemExit("--arm thalamus|static|lora")
        steps = int(C.next_arg("--steps") or 400)
        train_arm(tok, model, con, arm, seed, steps, fresh=C.next_arg("--fresh") is not None)
    elif stage == "eval":
        arms = (C.next_arg("--arms") or "thalamus,static,lora").split(",")
        stage_eval(tok, model, con, arms, seed, keep=C.next_arg("--keep") is not None)
    elif stage == "gains":
        arms = (C.next_arg("--arms") or "thalamus").split(",")
        stage_gains(tok, model, con, arms, seed)
    elif stage == "paired":
        arms = (C.next_arg("--arms") or "thalamus,static,lora").split(",")
        stage_paired(tok, model, con, arms, seed)
    elif stage == "state":
        stage_state(con, C.next_arg("--arm") or "thalamus", seed)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    log(f"[thal] stage {stage} done")


if __name__ == "__main__":
    main()
