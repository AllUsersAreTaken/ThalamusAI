"""Level 16: Stage 2 of the dynamic fMRI -- key-tapped, length-controlled.

Three changes from Part 11, all forced by Part 12:

  tap     L6-L9 instead of L18-L20. Part 12 found every measured key peaks in
          L4-L9 (ioi/negation L4, factual/prev_token L6, arithmetic L7,
          override L9) and nothing peaks at L10-L11.
  gate    L10-L27 = 18 layers x 16 heads = 288 heads instead of 128.
  width   the bottle neck is 128, not 64: Part 12 showed the key is rank-128
          causally sufficient, and k=64 already loses ~0.10 held out.
          1024 -> 128 -> 288 = 168,352 parameters.
  length  every prompt is exactly 128 tokens, made by prepending neutral
          natural-text framing. No pad tokens, so the router cannot count pads;
          log(length) is constant by construction.

Everything else is Part 11's discipline: zero-init output (g = 1 exactly at
step 0), frozen checkpoint, mixed objective (RAG + induction/IOI/factual halves
+ wiki KL anchor on a slice disjoint from the perplexity slice), L2 on log-gains,
and a 288-scalar static control trained on the same data order.

Stages
  smoke   identity, parameter count, length assertion, base held-out accuracy
  train   --arm thalamus|static --seed 0 --steps 400   (resumable)
  eval    held-out accuracy/metric per arm, plus wiki ppl
  gains   answer-position gain vectors + per-prompt content length, saved npz
  state   spectrum, family R2, silhouette, named-head gains

Tables: thal2_run, thal2_fam, thal2_step, thal2_state

python harness/cx_thal2.py --stage smoke
python harness/cx_thal2.py --stage train --arm thalamus --steps 400
"""

from __future__ import annotations

import random
import sqlite3
import time

import numpy as np
import torch
import torch.nn.functional as F

import cx_common as C
import cx_atlas12 as A
import cx_surgft as S
from cx_rag import build as build_rag
from cx_thal import _pca_ratio, _kmeans, _silhouette

D, DH, H, L = C.D, C.DH, C.H, C.L
TAP = (6, 7, 8, 9)
GATE0, GATE1 = 10, L                    # gate band [GATE0, GATE1)
NGATE = (GATE1 - GATE0) * H              # default: 18 x 16 = 288
HID = 128
NLEN = 160                       # longest RAG memo is 140 tokens
BOUND = 1.2
LR = 1e-3
BS = {"rag": 6, "induction": 8, "ioi": 8, "factual": 8}
KL_W = 0.5
L2_W = 0.05
TASKS = ["rag", "induction", "ioi", "factual"]
TRAINED = ("rag", "induction", "ioi", "factual")
# --raw turns the length control off: same tap, gate, width, objective and steps,
# only the neutral prefix removed. It separates tap/gate from prompt format.
LENGTH_MATCH = True
CKPT = C.ROOT / "results/connectome"
ANCHOR = (40000, 52000)


def log(*a):
    C.log(*a)


# ---------------------------------------------------------------- neutral text

# Unrelated administrative prose. Tokenised once with a leading space; the
# prefix is built at the token-id level, so its length is exact by construction.
PHRASES = [
    "The archive holds shipping records from the coastal office.",
    "Most of the shelves were reorganised during the spring inventory.",
    "A clerk noted that the second delivery arrived earlier than expected.",
    "Quarterly summaries are kept in the cabinet beside the west window.",
    "The building has two stairwells and a narrow service corridor.",
    "Visitors sign the register at the front desk before proceeding.",
    "Storage boxes are labelled by year and by department.",
    "The maintenance schedule was printed on pale blue paper.",
    "Nothing in the room indicated when the collection had been moved.",
    "A short note in the margin explained the missing pages.",
    "The northern wing stays cooler throughout the summer months.",
    "Several folders were transferred to the basement last month.",
    "The index cards are arranged alphabetically by surname.",
    "Each crate carries a small tag with a handwritten number.",
    "The reading room closes at four on weekdays.",
    "An old map hangs above the photocopier.",
    "Staff meetings are held on the first Tuesday of the month.",
    "The shelves near the entrance hold recent acquisitions.",
    "Duplicate copies are stored in the annex across the yard.",
    "A folder of correspondence was found behind the ledger.",
    "The courier usually arrives before the morning shift ends.",
    "Labels on the lower shelves have faded over the years.",
    "The catalogue was updated after the summer break.",
    "Boxes are stacked no more than four high.",
    "A small cart is used to move heavy volumes.",
    "Note.",
    "Copy.",
    "Filed.",
    "Undated.",
    "Unmarked.",
    "Later.",
    "Misc.",
    "See above.",
    "No date.",
    # single tokens, so any remaining length is reachable exactly
    " Note", " Copy", " Filed", " Item", " Page", " Box", " Shelf",
    " Record", " Later", " Misc", " Clerk",
]


def phrase_table(tok):
    ids = [tok.encode(p if p.startswith(" ") else " " + p, add_special_tokens=False)
           for p in PHRASES]
    lens = [len(x) for x in ids]
    assert min(lens) == 1, "need a 1-token neutral phrase for exact lengths"
    return ids, lens


def prefix_ids(need, table, rng):
    """Min-phrase-count exact-token-length neutral prefix, randomised among ties."""
    ids, lens = table
    INF = 10 ** 6
    dp = [INF] * (need + 1)
    best = [[] for _ in range(need + 1)]
    dp[0] = 0
    for a in range(1, need + 1):
        cand = [(dp[a - l] + 1, i) for i, l in enumerate(lens) if l <= a and dp[a - l] + 1 <= dp[a]]
        if not cand:
            continue
        m = min(c[0] for c in cand)
        dp[a] = m
        best[a] = [i for c, i in cand if c == m]
    if dp[need] >= INF:
        raise SystemExit(f"no neutral prefix of exactly {need} tokens")
    out, a = [], need
    while a > 0:
        i = rng.choice(best[a])
        out.append(i)
        a -= lens[i]
    rng.shuffle(out)
    seq = []
    for i in out:
        seq += ids[i]
    assert len(seq) == need, (len(seq), need)
    return seq


def wrap(items, table, rng, tag=""):
    """Prefix each item so every prompt is exactly NLEN tokens; content at the end."""
    if not LENGTH_MATCH:
        return [dict(e, content_len=len(e["ids"])) for e in items]
    out = []
    for e in items:
        content = e["ids"]
        need = NLEN - len(content)
        if need < 0:
            raise SystemExit(f"{tag} content {len(content)} > {NLEN}")
        ids = prefix_ids(need, table, rng) + content
        assert len(ids) == NLEN
        out.append(dict(e, ids=ids, content_len=len(content)))
    return out


# ---------------------------------------------------------------- data

def data(tok, con, table):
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
    prng = {k: random.Random(100 + i) for i, k in enumerate(TASKS)}
    train = {k: wrap(v, table, prng[k], k) for k, v in dict(tr, rag=rag_tr).items()}
    erng = {f: random.Random(900 + i) for i, f in enumerate(A.FAMS + ["rag"])}
    evalset = {}
    for f in A.FAMS:
        if f in pairs:
            evalset[f] = wrap(ev[f] if f in ev else pairs[f], table, erng[f], f)
    evalset["rag"] = wrap(rag_ev, table, erng["rag"], "rag")
    return train, evalset


def wiki_slices(tok):
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(txt, add_special_tokens=False)
    return ids[:15360], ids[ANCHOR[0]:ANCHOR[1]]


# ---------------------------------------------------------------- router

class Thalamus2(torch.nn.Module):
    """Per-token log-gain router over the 288 heads of L10-L27, tap L6-L9."""

    def __init__(self, mode="dyn", hidden=None, seed=0):
        super().__init__()
        hidden = HID if hidden is None else hidden
        torch.manual_seed(seed)
        self.mode = mode
        self.fc1 = torch.nn.Linear(D, hidden)
        self.fc2 = torch.nn.Linear(hidden, NGATE)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)
        self.static = torch.nn.Parameter(torch.zeros(NGATE))
        self.g = self.a = None
        # Optional (B,T) 0/1 mask on positions: 0 means g = 1 exactly there, so the
        # hidden state, K/V and logits at that position are bit-identical to the
        # frozen model. Used by cx_prefill.py to gate the question only.
        self.mask = None
        self.buf = []
        self.enabled = True
        self.hs = []

    def params(self):
        if self.mode == "static":
            return [self.static]
        return list(self.fc1.parameters()) + list(self.fc2.parameters())

    def attach(self, model):
        for li in TAP:
            self.hs.append(model.model.layers[li].register_forward_pre_hook(
                self._make_pre(li), with_kwargs=True))
        for li in range(GATE0, GATE1):
            mod = model.model.layers[li].self_attn.o_proj
            self.hs.append(mod.register_forward_hook(self._make_write(li - GATE0, mod.weight)))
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
            if li == TAP[0]:
                self.buf = []
            self.buf.append(x)
            if li != TAP[-1]:
                return None
            xin = torch.stack(self.buf).mean(0)
            if self.mode == "dyn":
                a = self.fc2(torch.tanh(self.fc1(xin)))
            else:
                a = self.static.reshape(1, 1, NGATE).expand(xin.shape[0], xin.shape[1], NGATE)
            if self.mask is not None:
                a = a * self.mask.unsqueeze(-1).to(a.dtype)
            self.a = a.clamp(-BOUND, BOUND)
            self.g = torch.exp(self.a).view(xin.shape[0], xin.shape[1], GATE1 - GATE0, H)
            self.buf = []
            return None
        return hook

    def _make_write(self, gi, W):
        def hook(mod, inp, out):
            if self.g is None:
                return None
            w = inp[0]
            if w.dim() != 3:
                return None
            B, T, F_ = w.shape
            g = self.g[:, :, gi, :]
            wg = (w.view(B, T, H, DH) * g.unsqueeze(-1)).reshape(B, T, F_)
            return out + (wg - w) @ W.t()
        return hook


def build_arm(model, arm, seed, load=True):
    obj = Thalamus2(mode="static" if "static" in arm else "dyn", seed=seed).cuda()
    path = CKPT / f"thal2_{arm}_{seed}.pt"
    if load and path.exists():
        obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
    obj.attach(model)
    return obj, obj.params(), obj.detach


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


def setup(con):
    con.execute("CREATE TABLE IF NOT EXISTS thal2_run (arm TEXT, seed INT, step INT, ppl REAL, "
                "mean_acc REAL, rag_acc REAL, ind_acc REAL, ioi_acc REAL, fac_acc REAL, note TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS thal2_fam (arm TEXT, seed INT, family TEXT, metric REAL, "
                "acc REAL, n INT, split TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS thal2_step (arm TEXT, seed INT, step INT, task TEXT, "
                "ce REAL, kl REAL, l2 REAL, gn REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS thal2_state (arm TEXT, seed INT, k TEXT, v REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS thal2_attn (arm TEXT, layer INT, n INT, up REAL, st REAL, "
                "d_up REAL, d_st REAL, p_sign REAL)")
    con.commit()


def _write(con, arm, seed, step, ppl, fams, note=""):
    m = summarise(fams)
    con.execute("INSERT INTO thal2_run VALUES (?,?,?,?,?,?,?,?,?,?)",
                (arm, seed, step, float(ppl), m, fams["rag"][1], fams["induction"][1],
                 fams["ioi"][1], fams["factual"][1], note))
    con.executemany("INSERT INTO thal2_fam VALUES (?,?,?,?,?,?,?)",
                    [(arm, seed, f, v[0], v[1], v[2], "held" if f in TRAINED else "all")
                     for f, v in fams.items()])
    con.commit()
    log(f"[eval] {arm:9s} ppl {ppl:.4f} | mean {m:.3f} | rag {fams['rag'][1]:.3f} "
        f"(met {fams['rag'][0]:+.2f}) ind {fams['induction'][1]:.3f} ioi {fams['ioi'][1]:.3f} "
        f"fac {fams['factual'][1]:.3f} | override {fams['override'][1]:.3f} "
        f"dup {fams['dup_suppress'][1]:.3f} anton {fams['antonym'][1]:.3f}")


# ---------------------------------------------------------------- stages

def stage_smoke(tok, model, con):
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    lens = {len(e["ids"]) for v in train.values() for e in v} | \
           {len(e["ids"]) for v in evalset.values() for e in v}
    log(f"[smoke] train " + " ".join(f"{k}:{len(v)}" for k, v in train.items())
        + (f" | every prompt {NLEN} tokens" if LENGTH_MATCH else
           f" | raw: prompt lengths {min(lens)}-{max(lens)}"))
    if LENGTH_MATCH:
        assert lens == {NLEN}, lens
    clen = {k: np.mean([e["content_len"] for e in v]) for k, v in evalset.items()}
    log("[smoke] mean content tokens: " + " ".join(f"{k}:{v:.0f}" for k, v in clen.items()))
    # no EOS padding anywhere: C.Batch mask must be all ones
    b = C.Batch(evalset["rag"][:16])
    if LENGTH_MATCH:
        assert int(b.mask.sum()) == b.B * b.T, "length-matched batch still has padding"

    b0 = C.Batch(train["rag"][:16])
    with torch.no_grad():
        base = model(input_ids=b0.ids, attention_mask=b0.mask, use_cache=False).logits.float()
    p0 = S.ppl_eval(model, tok)
    fams = eval_sets(model, evalset)
    log(f"[smoke] base with neutral framing: rag acc {fams['rag'][1]:.3f} "
        f"(met {fams['rag'][0]:+.2f}) | factual {fams['factual'][1]:.3f} "
        f"induction {fams['induction'][1]:.3f} ioi {fams['ioi'][1]:.3f} | ppl {p0:.4f}")
    for arm in ("thalamus", "static"):
        obj, params, teardown = build_arm(model, arm, seed=0, load=False)
        n = sum(x.numel() for x in params)
        with torch.no_grad():
            lg = model(input_ids=b0.ids, attention_mask=b0.mask, use_cache=False).logits.float()
        gap = float((lg - base).abs().max())
        log(f"[smoke] {arm:9s} {n:7,d} params | identity max|dlogit| {gap:.3e}")
        teardown()
        del obj, params
    torch.cuda.empty_cache()


def train_arm(tok, model, con, arm, seed, steps, fresh=False):
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    _, anchor = wiki_slices(tok)
    obj, params, teardown = build_arm(model, arm, seed, load=not fresh)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    path = CKPT / f"thal2_{arm}_{seed}.pt"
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
        l2 = (obj.a.float() ** 2).mean() if obj.a is not None else torch.zeros((), device="cuda")
        loss = ce + KL_W * kl + L2_W * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            con.execute("INSERT INTO thal2_step VALUES (?,?,?,?,?,?,?,?)",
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
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    if not keep:
        con.execute("DELETE FROM thal2_run")
        con.execute("DELETE FROM thal2_fam")
        con.commit()
        _write(con, "base", seed, 0, S.ppl_eval(model, tok), eval_sets(model, evalset))
    for arm in arms:
        con.execute("DELETE FROM thal2_run WHERE arm=? AND seed=?", (arm, seed))
        con.execute("DELETE FROM thal2_fam WHERE arm=? AND seed=?", (arm, seed))
        con.commit()
        obj, params, teardown = build_arm(model, arm, seed)
        fams = eval_sets(model, evalset)
        ppl = S.ppl_eval(model, tok)
        teardown()
        _write(con, arm, seed, -1, ppl, fams)
        torch.cuda.empty_cache()


@torch.no_grad()
def capture(model, obj, evalset):
    gs, fams, ntok, clen = [], [], [], []
    for fam, ents in evalset.items():
        for i in range(0, len(ents), 16):
            b = C.Batch(ents[i:i + 16])
            obj.g = None
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            if obj.g is None:
                raise SystemExit("router produced no gains")
            gg = obj.g.reshape(len(b.items), obj.g.shape[1], -1).float()
            gs.append(gg[b.ar, b.last].cpu())
            fams += [fam] * len(b.items)
            ntok += [len(it["ids"]) for it in b.items]
            clen += [it["content_len"] for it in b.items]
    return (torch.cat(gs).numpy(), np.array(fams), np.array(ntok), np.array(clen))


def stage_gains(tok, model, con, arm="thalamus", seed=0):
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    obj, params, teardown = build_arm(model, arm, seed)
    g, fam, ntok, clen = capture(model, obj, evalset)
    teardown()
    path = CKPT / f"thal2_gains_{arm}_{seed}.npz"
    np.savez_compressed(path, g=g, fam=fam, ntok=ntok, clen=clen)
    if LENGTH_MATCH:
        assert set(ntok.tolist()) == {NLEN}
    log(f"[gains] {arm}: {g.shape} -> {path.name} | mean|log g| {np.abs(np.log(g)).mean():.4f} "
        f"| frac |log g|>0.1 {float((np.abs(np.log(g)) > 0.1).mean()):.3f} | "
        + (f"all ntok {NLEN}" if LENGTH_MATCH else f"raw ntok {int(ntok.min())}-{int(ntok.max())}"))


@torch.no_grad()
def stage_attn(tok, model, con, arm, seed=0, bs=4, layers=tuple(range(18, 28))):
    """Attention mass on the updated vs stale value token at the answer position.

    Late-layer attention (L18-L27) averaged over heads, summed over every position
    holding the updated value (target) and the stale value (foil). The arm's change
    in (updated - stale) is a direct readout of whether upstream gating moves
    attention off the stale claim.
    """
    from scipy.stats import binomtest
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    ents = evalset["rag"]
    con.execute("DELETE FROM thal2_attn WHERE arm=?", (arm,))
    con.commit()

    def collect():
        rows = []
        for i in range(0, len(ents), bs):
            b = C.Batch(ents[i:i + bs])
            o = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False,
                      output_attentions=True)
            for j, it in enumerate(b.items):
                last = int(b.last[j])
                up = [k for k, x in enumerate(it["ids"]) if x == it["target"]]
                st = [k for k, x in enumerate(it["ids"]) if x == it["foil"]]
                rec = {}
                for l in layers:
                    a = o.attentions[l][j, :, last, :].float().mean(0)
                    rec[l] = ((float(a[up].sum()), float(a[st].sum()))
                              if up and st else (float("nan"), float("nan")))
                rows.append(rec)
        return rows

    base = collect()
    obj, params, teardown = build_arm(model, arm, seed)
    got = collect()
    teardown()
    for l in layers:
        bu = np.array([r[l][0] for r in base])
        bs_ = np.array([r[l][1] for r in base])
        au = np.array([r[l][0] for r in got])
        as_ = np.array([r[l][1] for r in got])
        d = ((au - as_) - (bu - bs_))
        d = d[np.isfinite(d)]
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        p = float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0
        log(f"[attn] L{l:2d} base up {np.nanmean(bu):.3f} st {np.nanmean(bs_):.3f} | "
            f"arm up {np.nanmean(au):.3f} st {np.nanmean(as_):.3f} | "
            f"d(up-st) {d.mean():+.4f} sign +{pos}/-{neg} p {p:.1e}")
        con.execute("INSERT INTO thal2_attn VALUES (?,?,?,?,?,?,?,?)",
                    (arm, l, len(d), float(np.nanmean(bu)), float(np.nanmean(bs_)),
                     float(np.nanmean(au) - np.nanmean(bu)), float(np.nanmean(as_) - np.nanmean(bs_)), p))
    con.commit()


def stage_paired(tok, model, con, arm, seed=0):
    """Per-item McNemar on the 150 held-out RAG memos."""
    from scipy.stats import binomtest
    table = phrase_table(tok)
    train, evalset = data(tok, con, table)
    ents = evalset["rag"]

    @torch.no_grad()
    def outcomes():
        ok = []
        for i in range(0, len(ents), 16):
            b = C.Batch(ents[i:i + 16])
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            lp = lg[b.ar, b.last]
            ok.append((lp[b.ar, b.target] - lp[b.ar, b.foil] > 0).cpu().numpy())
        return np.concatenate(ok)

    base = outcomes()
    obj, params, teardown = build_arm(model, arm, seed)
    out = outcomes()
    teardown()
    gain = int((~base & out).sum())
    loss = int((base & ~out).sum())
    p = float(binomtest(gain, gain + loss, 0.5).pvalue) if gain + loss else 1.0
    log(f"[paired] {arm:9s} base {int(base.sum())}/150 -> {int(out.sum())}/150 | "
        f"gained {gain} lost {loss} | McNemar p {p:.2e}")
    con.executemany("INSERT INTO thal2_state VALUES (?,?,?,?)",
                    [(arm, seed, "mcnemar_p", p), (arm, seed, "rag_gained", float(gain)),
                     (arm, seed, "rag_lost", float(loss))])
    con.commit()


def stage_state(con, arm="thalamus", seed=0):
    z = np.load(CKPT / f"thal2_gains_{arm}_{seed}.npz")
    g, fam, ntok, clen = z["g"], z["fam"], z["ntok"], z["clen"]
    a = np.log(g)
    mu = a.mean(0)
    sd = a.std(0) + 1e-9
    Z = (a - mu) / sd
    lam, pr = _pca_ratio(Z)
    log(f"[state] {arm}: N {len(a)} dim {a.shape[1]} | mean|log g| {np.abs(a).mean():.4f} "
        f"| PC {lam[0]:.3f} {lam[1]:.3f} {lam[2]:.3f} | PR {pr:.1f}")
    fams_all = sorted(set(fam.tolist()))
    U, Sv, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc1 = U[:, 0] * Sv[0]

    def r2(X):
        beta, *_ = np.linalg.lstsq(X, pc1, rcond=None)
        return 1 - ((pc1 - X @ beta) ** 2).sum() / ((pc1 - pc1.mean()) ** 2).sum()

    Xf = np.column_stack([np.ones(len(pc1))] + [(fam == f).astype(float) for f in fams_all[1:]])
    Xc = np.column_stack([np.ones(len(pc1)), clen.astype(float)])
    Xl = np.column_stack([np.ones(len(pc1)), np.log(ntok.astype(float))])
    log(f"[state] ntok {int(ntok.min())}-{int(ntok.max())} | PC1 R2: log prompt length "
        f"{r2(Xl):.3f} | content length {r2(Xc):.3f} | task family {r2(Xf):.3f}")

    tot = a.var(0)
    between = np.zeros_like(tot)
    for f in fams_all:
        between += (fam == f).mean() * (a[fam == f].mean(0) - mu) ** 2
    eta = float((between / (tot + 1e-12)).mean())
    log(f"[state] between-family variance share {eta:.3f}")
    idx = np.random.default_rng(0).choice(len(Z), min(500, len(Z)), replace=False)
    for k in (2, 3, 4):
        lab = _kmeans(Z[idx], k, seed=k)
        log(f"[state] k={k} silhouette {_silhouette(Z[idx], lab):+.3f}")

    names = {"L25H5": (25, 5), "L26H0": (26, 0), "L24H1": (24, 1), "L27H15": (27, 15)}
    for name, (l, h) in names.items():
        if not (GATE0 <= l < GATE1):
            log(f"[state] {name:7s} not gated in this arm")
            continue
        j = (l - GATE0) * H + h
        means = {f: float(g[fam == f, j].mean()) for f in fams_all}
        log(f"[state] {name:7s} mean {float(g[:, j].mean()):.3f} sd {float(g[:, j].std()):.3f} | "
            + " ".join(f"{f}:{means[f]:.2f}" for f in fams_all))
    var = between / (tot + 1e-12)
    top = []
    for j in np.argsort(-var)[:10]:
        li, h = divmod(int(j), H)
        top.append(f"L{li+GATE0}H{h}({var[j]:.2f})")
    log("[state] most task-dependent heads: " + ", ".join(top))
    con.executemany("INSERT INTO thal2_state VALUES (?,?,?,?)",
                    [(arm, seed, k, v) for k, v in
                     [("pc1", float(lam[0])), ("pc2", float(lam[1])), ("pr", float(pr)),
                      ("eta2", eta), ("mean_abs_logg", float(np.abs(a).mean())),
                      ("r2_family", r2(Xf)), ("r2_content_len", r2(Xc)),
                      ("r2_prompt_len", r2(Xl))]])
    con.commit()


def main():
    global LENGTH_MATCH, TAP, GATE0, GATE1, NGATE, HID
    LENGTH_MATCH = C.next_arg("--raw") is None
    tap = C.next_arg("--tap")
    if tap:
        TAP = tuple(int(x) for x in tap.split(","))
    g0 = C.next_arg("--gate0")
    if g0:
        GATE0 = int(g0)
    g1 = C.next_arg("--gate1")
    if g1:
        GATE1 = int(g1)
    NGATE = (GATE1 - GATE0) * H
    hid = C.next_arg("--hid")
    if hid:
        HID = int(hid)
    stage = C.next_arg("--stage") or "smoke"
    seed = int(C.next_arg("--seed") or 0)
    con = sqlite3.connect(str(C.DB))
    setup(con)
    log(f"[cfg] tap {TAP} gate L{GATE0}-L{GATE1-1} ({NGATE} heads) hid {HID} "
        f"| length match {LENGTH_MATCH}")
    tok, model = C.load_model()
    if stage == "smoke":
        stage_smoke(tok, model, con)
    elif stage == "train":
        arm = C.next_arg("--arm") or "thalamus"
        steps = int(C.next_arg("--steps") or 400)
        train_arm(tok, model, con, arm, seed, steps, fresh=C.next_arg("--fresh") is not None)
    elif stage == "eval":
        arms = (C.next_arg("--arms") or "thalamus").split(",")
        stage_eval(tok, model, con, arms, seed, keep=C.next_arg("--keep") is not None)
    elif stage == "paired":
        stage_paired(tok, model, con, C.next_arg("--arm") or "thalamus", seed)
    elif stage == "attn":
        stage_attn(tok, model, con, C.next_arg("--arm") or "thalamus", seed)
    elif stage == "gains":
        stage_gains(tok, model, con, C.next_arg("--arm") or "thalamus", seed)
    elif stage == "state":
        stage_state(con, C.next_arg("--arm") or "thalamus", seed)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    log(f"[thal2] stage {stage} done")


if __name__ == "__main__":
    main()
