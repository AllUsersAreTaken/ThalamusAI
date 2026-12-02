"""Level 12: circuit-targeted fine-tuning against matched controls.

Question: can gradient descent on the *mapped* circuit beat the same number of
trainable parameters spent on random heads, and beat a parameter-matched LoRA on
collateral damage?

Every arm has the same trainable-parameter count, learning rate, batch size and
number of steps. The only difference is *which* weights move.

Arms per task:
  circuit_wo   8 heads' o_proj slices   (131,072 params each = 1,048,576)
  rand_wo      8 norm-matched random heads' o_proj slices, same count
  spare_wo     the 8 heads with the smallest worst-family |DLA| among heads whose
               answer-position write norm is below the median, excluding every
               head in any mapped circuit and the Part 7 gain loci. This is the
               "do-not-cut" arm: random draws won Part 8, so the question is now
               whether *deliberately empty* capacity beats *arbitrary* empty
               capacity on the same parameter count.
  lora         rank-9 LoRA on q_proj+v_proj in all 28 layers (1,032,192, within 1.6%)
  lora_fair    the same LoRA at 3x the learning rate. Matching lr across arms
               handicaps LoRA by construction (its gradient passes through a
               0.01-scale A matrix), so this row exists to keep the baseline from
               being an artifact of that handicap.
  lora_1e4     the same LoRA at an absolute 1e-4, i.e. 30x *colder* than the head
  lora_3e4     arms. Part 8's LoRA drift (+87 % ppl) may be a lr artifact; these
               two rows are the fair-lr control that settles it.
  circuit_qkvo 8 heads q,k,v and o -- NOT parameter matched (3.1M). Diagnostic
               only: an o_proj-only edit cannot touch addressing, which lives in
               W_Q/W_K, so this arm is the one that can test that claim.

Tasks:
  override   arm A of the RAG kill-gate (unsorted, no cue) -- the task L25H5 x4
             could not fix. 150 training memos, 150 held-out memos (different seed).
  arithmetic the distributed-circuit contrast: the same procedure on a circuit
             whose top head explains 0.097 nats, against override's 1.76. Base EM
             is 1.000, so this split is saturated and cannot show a gain.
  arith_carry the same contrast rebuilt so the answer requires a carry (a+b >= 10,
             27 train / 18 held out). Answers are two tokens ("10" -> [16,15]),
             so this split is trained and scored on the full answer string: CE over
             both answer tokens, and the gap is the summed answer log-prob minus a
             wrong-sum log-prob. Base EM here is not saturated.

Edits are forward hooks on an all-zero nn.Parameter, never writes into the base
weights, so an arm cannot inherit the previous arm's edit and a failed run leaves
the checkpoint untouched.

Tables: surgft, surgft_fam, surgft_base_fam, surgft_heads

python harness/cx_surgft.py [--smoke] [--tasks ...] [--arms ...]
"""

from __future__ import annotations

import math
import random
import re
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_atlas12 as A
from cx_rag import build as build_rag

D, DH, H, L = C.D, C.DH, C.H, C.L
N_HEAD = 8
EPOCHS = 2
BATCH = 4
LR = 3e-3
WIKI_TOK = 15360
LORA_LR = {"lora_1e4": 1e-4, "lora_3e4": 3e-4}
# Part 7 measured W_O gain loci that are not all top-8 by DLA, so they would slip
# through an A-top-8-of-each-family filter. Named here so "avoid every mapped
# circuit" also means "avoid every measured gain point".
GAIN_LOCI = {(25, 5), (26, 0), (24, 1), (25, 14), (27, 15)}


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"^[\s\"'\[(]+", "", s)
    s = re.sub(r"[^a-z0-9 ].*$", "", s)
    return s.strip()


# ---------------------------------------------------------------- data

def rag_split(tok, n=150, seed=1234):
    """Arm A (unsorted, no cue). Different seed for the held-out half, so a memo
    cannot appear in both halves."""
    tr = [e for e in build_rag(tok, n, seed=seed) if e["task"] == "A_unsorted_nocue"]
    te = [e for e in build_rag(tok, n, seed=seed + 1) if e["task"] == "A_unsorted_nocue"]
    return tr, te


def carry_split(tok, n_train=27):
    """Same-distribution contrast with a carry: a+b >= 10.

    Two-token answers, so items carry `ans_ids` (correct sum) and `alt_ids` (a
    wrong sum of the same token length). 27/18 by pair identity. 18 held-out
    pairs is small; every rate here is reported with a Wilson interval.
    """
    pairs = [(a, b) for a in range(1, 10) for b in range(1, 10) if a + b >= 10]
    random.Random(5).shuffle(pairs)

    def mk(ps):
        out = []
        for a, b in ps:
            text = f"{a} + {b} ="
            ans = tok.encode(str(a + b), add_special_tokens=False)
            # a wrong sum of the same length: +1 unless that would be 19
            alt_v = a + b + 1 if a + b < 18 else a + b - 1
            alt = tok.encode(str(alt_v), add_special_tokens=False)
            if len(ans) != 2 or len(alt) != 2 or ans == alt:
                continue
            out.append(dict(task="arith_carry", prompt=text,
                            ids=tok.encode(text, add_special_tokens=False),
                            target=ans[0], foil=alt[0], ans_ids=ans, alt_ids=alt,
                            answer=str(a + b), stale="", trap=False, memo=f"{a}+{b}"))
        return out
    return mk(pairs[:n_train]), mk(pairs[n_train:])


def arith_split(tok):
    """All (a,b) with a+b <= 9, split by pair identity: 24 train / 12 held out.
    Small by construction; that limit is reported with the result."""
    pairs = [(a, b) for a in range(1, 9) for b in range(1, 9) if a + b <= 9]
    random.Random(5).shuffle(pairs)

    def mk(ps):
        out = []
        for a, b in ps:
            text = f"{a} + {b} ="
            # bare digits: this tokenizer splits " 7" into two tokens, and the
            # 12-family arithmetic family is defined on the bare-digit token
            ti = tok.encode(str(a + b), add_special_tokens=False)
            fi = tok.encode(str(a + b - 1), add_special_tokens=False)
            if len(ti) != 1 or len(fi) != 1 or ti[0] == fi[0]:
                continue
            out.append(dict(task="arith", prompt=text, ids=tok.encode(text, add_special_tokens=False),
                            target=ti[0], foil=fi[0], answer=str(a + b), stale="",
                            trap=False, memo=f"{a}+{b}"))
        return out
    return mk(pairs[:24]), mk(pairs[24:])


def _padded(model, items):
    """prompt + answer, right padded; labels only on answer tokens."""
    B, T = len(items), max(len(it["ids"]) + len(it["ans_ids"]) for it in items)
    ids = torch.full((B, T), C.EOS, dtype=torch.long, device="cuda")
    mask = torch.zeros((B, T), dtype=torch.long, device="cuda")
    lab = torch.full((B, T), -100, dtype=torch.long, device="cuda")
    for i, it in enumerate(items):
        full = it["ids"] + it["ans_ids"]
        ids[i, : len(full)] = torch.tensor(full, device="cuda")
        mask[i, : len(full)] = 1
        lab[i, len(it["ids"]) : len(full)] = torch.tensor(it["ans_ids"], device="cuda")
    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    return out.logits.float(), lab, torch.tensor([len(it["ids"]) for it in items], device="cuda")


def ce_batch(model, items, opt=None):
    if "ans_ids" in items[0]:
        lg, lab, _ = _padded(model, items)
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1),
                               ignore_index=-100)
    else:
        b = C.Batch(items)
        out = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
        lg = out.logits[b.ar, b.last].float()
        loss = F.cross_entropy(lg, b.target)
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return loss.item()


# ---------------------------------------------------------------- arms

class Edit:
    """Zero-initialised additive edit on one projection, keyed by head.

    o_proj edits act on the *input* slice (each head owns 128 of the 2048 input
    channels); q/k/v edits act on the *output* slice (each head owns 128 rows).
    """

    def __init__(self, layer, kind, head, prof):
        self.layer, self.kind, self.head = layer, kind, head
        if prof == "in":          # o_proj: input dim DH, output D
            self.p = torch.nn.Parameter(torch.zeros(DH, D, device="cuda"))
        else:                      # q/k/v: input D, output slice DH
            self.p = torch.nn.Parameter(torch.zeros(DH, D, device="cuda"))
        self.prof = prof
        self.h = None

    def attach(self, model):
        mod = getattr(model.model.layers[self.layer].self_attn, f"{self.kind}_proj")
        s = slice(self.head * DH, (self.head + 1) * DH)
        p, prof = self.p, self.prof

        if prof == "in":
            def hook(m, inp, out, s=s, p=p):
                return out + inp[0][..., s] @ p
        else:
            def hook(m, inp, out, s=s, p=p):
                return torch.cat([out[..., : s.start], out[..., s] + inp[0] @ p.T,
                                  out[..., s.stop:]], dim=-1)
        self.h = mod.register_forward_hook(hook)

    def detach(self):
        if self.h is not None:
            self.h.remove()
            self.h = None


def head_norms(model, ents):
    """Mean |o_proj write| at the answer position, averaged over a sample."""
    acc = torch.zeros(L, H, device="cuda")
    n = 0
    for i in range(0, len(ents), 16):
        b = C.Batch(ents[i:i + 16])
        ar, p = b.ar, b.last
        cap = {}
        hs = [layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, inp, l=l: cap.__setitem__(l, inp[0].detach()[ar, p].view(b.B, H, DH)))
            for l, layer in enumerate(model.model.layers)]
        with torch.no_grad():
            C.run(model, b)
        for h in hs:
            h.remove()
        acc += torch.stack([cap[l].abs().mean(0).mean(-1) for l in range(L)]) * b.B
        n += b.B
    return acc / max(n, 1)


def pick_spare_heads(con, na, min_layer=0):
    """The 8 most disposable heads: low impact on all 12 families AND quiet.

    Criterion fixed before the run:
      1. exclude the top-8 |DLA| heads of every measured family, so no family's
         circuit is touched;
      2. exclude every head in surgft_heads and the Part 7 gain loci;
      3. among the rest, keep only heads whose answer-position mean |o_proj write|
         is at or below the median over all heads ("quiet");
      4. rank those by their worst-family |DLA| ascending and take 8.

    If random draws won Part 8 only because they happened to land on unused
    capacity, this set should reproduce that win with less collateral. If it does
    not, "spare capacity" was not the mechanism.
    """
    rows = con.execute("select family, layer, head, dla from head_profile12").fetchall()
    byfam = {}
    imp = {}
    for f, l, h, d in rows:
        byfam.setdefault(f, []).append((abs(d), l, h))
        imp.setdefault((l, h), []).append(abs(d))
    avoid = set(GAIN_LOCI)
    for lst in byfam.values():
        avoid |= {(l, h) for _, l, h in sorted(lst, reverse=True)[:N_HEAD]}
    avoid |= {(int(l), int(h)) for l, h in con.execute("select layer, head from surgft_heads")}
    # Quiet is judged inside the eligible pool, not globally: a global median plus
    # the late-layer floor left only 5 candidates once, which silently produced a
    # 5-head (655,360-param) arm that was not comparable to the 8-head arms.
    pool = [(l, h) for (l, h) in imp if (l, h) not in avoid and l >= min_layer]
    med = float(torch.tensor([float(na[l, h]) for l, h in pool]).median())
    cand = [(max(imp[(l, h)]), l, h) for l, h in pool if float(na[l, h]) <= med]
    if len(cand) < N_HEAD:
        cand = [(max(imp[(l, h)]), l, h) for l, h in pool]
    cand.sort()
    heads = [(l, h) for _, l, h in cand[:N_HEAD]]
    C.log(f"[spare] excluded {len(avoid)} heads, quiet median norm {med:.3f}; chose " +
          ", ".join(f"L{l}H{h}(dla {d:.3f} n {float(na[l,h]):.3f})" for d, l, h in cand[:N_HEAD]))
    return heads


def pick_ablate_spare(con, min_layer=20, table="head_ablate_big"):
    """The 8 heads whose *ablation* costs least, across 70 prompts x 12 families.

    Same "avoidance" idea as spare_wo but scored with the right atlas column:
    |DLA| is a readout contribution, while a single-head ablation delta is a
    redundancy measurement. Excludes the top-8 ablation heads of every task (the
    circuit as defined by this metric), every stored circuit head and the Part 7
    gain loci, then takes the 8 lowest worst-case |delta| at depth >= min_layer.
    """
    rows = con.execute(f"select layer, head, task, delta from {table}").fetchall()
    imp, bytask = {}, {}
    for l, h, t, d in rows:
        l, h = int(l), int(h)
        imp.setdefault((l, h), []).append(abs(d))
        bytask.setdefault(t, []).append((abs(d), l, h))
    avoid = set(GAIN_LOCI)
    for lst in bytask.values():
        avoid |= {(l, h) for _, l, h in sorted(lst, reverse=True)[:N_HEAD]}
    avoid |= {(int(l), int(h)) for l, h in con.execute("select layer, head from surgft_heads")}
    cand = sorted((max(v), l, h) for (l, h), v in imp.items()
                  if (l, h) not in avoid and l >= min_layer)
    heads = [(l, h) for _, l, h in cand[:N_HEAD]]
    C.log("[spare_abl] excluded %d heads; chose " % len(avoid) +
          ", ".join(f"L{l}H{h}(max|abl| {d:.3f})" for d, l, h in cand[:N_HEAD]))
    return heads


def pick_random_heads(na, named, seed=0):
    """8 heads drawn at random from the band whose write norms are nearest the
    circuit set's -- not the nearest neighbours, which would stack the deck."""
    tgt = sorted(float(na[l, h]) for (l, h) in named)
    cand = []
    for l in range(L):
        for h in range(H):
            if (l, h) in named:
                continue
            cand.append((min(abs(float(na[l, h]) - t) for t in tgt), l, h))
    cand.sort()
    band = cand[: max(N_HEAD * 4, N_HEAD)]
    random.Random(seed).shuffle(band)
    return [(l, h) for _, l, h in band[:N_HEAD]]


class LoraArm:
    def __init__(self, rank):
        self.rank, self.params, self.hs = rank, [], []

    def attach(self, model):
        # q_proj only, rank 12: 28 layers x 12 x (1024 + 2048) = 1,032,192 params,
        # which is 98.4 % of the 1,048,576 an 8-head o_proj arm has. Adapting q as
        # well as v at rank 9 overshot to 1,290,240, i.e. more capacity than the
        # circuit arm, so the baseline would not have been parameter matched.
        for l in range(L):
            for kind in ("q_proj",):
                mod = getattr(model.model.layers[l].self_attn, kind)
                fin, fout = mod.weight.shape[1], mod.weight.shape[0]
                A_ = torch.nn.Parameter(torch.randn(self.rank, fin, device="cuda") / math.sqrt(fin))
                B_ = torch.nn.Parameter(torch.zeros(fout, self.rank, device="cuda"))
                self.params += [A_, B_]
                self.hs.append(mod.register_forward_hook(
                    lambda m, inp, out, A_=A_, B_=B_: out + (inp[0] @ A_.T) @ B_.T))

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def em_eval(model, tok, ents, n=4):
    hits, stale = 0, 0
    for e in ents:
        ids = torch.tensor([e["ids"]], device="cuda")
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=n, do_sample=False,
                             pad_token_id=C.EOS, eos_token_id=C.EOS)
        g = norm(tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
        hits += int(bool(g) and g.startswith(norm(e["answer"])))
        if e["stale"]:
            stale += int(bool(g) and g.startswith(norm(e["stale"])))
    return hits / len(ents), stale / len(ents)


@torch.no_grad()
def gap_eval(model, ents):
    """Single-token gap, or summed answer log-prob minus a wrong-sum log-prob."""
    if "ans_ids" in ents[0]:
        vals = []
        for i in range(0, len(ents), 16):
            ch = ents[i:i + 16]
            lg, _, last = _padded(model, ch)
            lp = torch.log_softmax(lg, dim=-1)
            ai = torch.tensor([it["ans_ids"] for it in ch], device="cuda")
            bi = torch.tensor([it["alt_ids"] for it in ch], device="cuda")
            pos = last - 1                       # first answer token's logit index
            rows = torch.arange(len(ch), device="cuda").unsqueeze(1)
            cols = pos.unsqueeze(1) + torch.arange(ai.shape[1], device="cuda")
            a = lp[rows, cols, ai].sum(1)
            b = lp[rows, cols, bi].sum(1)
            vals.append(a - b)
        return torch.cat(vals)
    vals = []
    for i in range(0, len(ents), 16):
        b = C.Batch(ents[i:i + 16])
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
    return torch.cat(vals)


@torch.no_grad()
def family_eval(model, con, tok):
    pairs = A.load_pairs(con, tok)
    out = {}
    for fam in A.FAMS:
        if fam not in pairs:
            continue
        ents = pairs[fam]
        vals = []
        for i in range(0, len(ents), 16):
            b = C.Batch(ents[i:i + 16])
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            lp = lg[b.ar, b.last]
            vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
        v = torch.cat(vals)
        out[fam] = (float(v.mean()), float((v > 0).float().mean()))
    return out


@torch.no_grad()
def ppl_eval(model, tok):
    return float(C.perplexity(model, C.text_ids(tok, WIKI_TOK), seq=512)[0])


# ---------------------------------------------------------------- driver

def build_edits(model, con, task, arm, train):
    """Return (trainable params, teardown) for one arm."""
    if arm.startswith("lora"):
        lo = LoraArm(12)
        lo.attach(model)
        return lo.params, lo.detach

    circ = [tuple(r) for r in con.execute(
        "select layer, head from surgft_heads where task=? and arm='circuit_wo'", (task,)).fetchall()]
    heads = circ
    if arm.startswith("rand_wo"):
        na = head_norms(model, train[:32])
        # one draw is a sample, not a control: rand_wo2/3 vary the draw
        extra = int(arm[7:] or 0)
        heads = pick_random_heads(na, circ, seed=sum(ord(c) for c in task) + 7919 * extra)
    elif arm == "spare_abl_wo":
        heads = pick_ablate_spare(con)
    elif arm in ("spare_wo", "spare_late_wo"):
        # spare_late_wo is depth matched to the random draws (every mapped circuit
        # and therefore every norm-matched draw lives in L22-L27). Without this the
        # first spare set landed in L0-L5, so head identity and depth were
        # confounded and the arm could not test "spare capacity" at all.
        heads = pick_spare_heads(con, head_norms(model, train[:32]),
                                 min_layer=20 if arm == "spare_late_wo" else 0)
    edits = []
    for (l, h) in heads:
        if arm in ("circuit_qkvo", "qkvo_quarter"):
            edits.append(Edit(l, "q", h, "out"))
            edits.append(Edit(l, "k", h // 2, "out"))
            edits.append(Edit(l, "v", h // 2, "out"))
        edits.append(Edit(l, "o", h, "in"))
    for e in edits:
        e.attach(model)
    if arm.startswith("rand_wo") or arm.startswith("spare"):
        C.log(f"[{task}/{arm}] heads " + ", ".join(f"L{l}H{h}" for l, h in heads))

    def teardown():
        for e in edits:
            e.detach()
    return [e.p for e in edits], teardown


def run_arm(model, tok, con, task, arm, train, held):
    t0 = time.time()
    torch.manual_seed(0)
    params, teardown = build_edits(model, con, task, arm, train)
    nparam = sum(p.numel() for p in params)
    # x10 was measured to destroy the model in 4 steps (ppl 3.30 -> 10.25), so the
    # fairness row uses x3. At x1 (3e-3) LoRA still ends +87 % ppl, which is why
    # the fair-lr rows go *down* to 3e-4 and 1e-4 rather than up again.
    lr = LORA_LR.get(arm, LR * (3.0 if arm == "lora_fair" else (0.25 if arm == "qkvo_quarter" else 1.0)))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    losses, nb = [], 0
    for ep in range(EPOCHS):
        order = list(range(len(train)))
        random.Random(ep).shuffle(order)
        ep_loss = []
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            if len(idx) < 2:
                continue
            ep_loss.append(ce_batch(model, [train[j] for j in idx], opt))
        losses += ep_loss
        nb += len(ep_loss)
        C.log(f"[{task}/{arm}] epoch {ep} loss {sum(ep_loss)/max(len(ep_loss),1):.3f} ({time.time()-t0:.0f}s)")
    model.eval()
    tr_em = 0.0
    if C.next_arg("--train-em") is not None:
        tr_em, _ = em_eval(model, tok, train[:60]) if len(train) > 60 else em_eval(model, tok, train)
    em, stale = em_eval(model, tok, held)
    gaps = gap_eval(model, held)
    fams = family_eval(model, con, tok)
    ppl = ppl_eval(model, tok)
    teardown()
    C.log(f"[{task}/{arm}] trainable {nparam:,} steps {len(losses)} | train EM {tr_em:.3f} "
          f"held EM {em:.3f} stale {stale:.3f} gap {float(gaps.mean()):+.2f} "
          f"acc {float((gaps > 0).float().mean()):.3f} | ppl {ppl:.4f} | {time.time()-t0:.0f}s")
    con.execute("INSERT INTO surgft VALUES (?,?,?,?,?,?,?,?,?)",
                (task, arm, nparam, len(losses), tr_em, em, float((gaps > 0).float().mean()),
                 float(gaps.mean()), ppl))
    con.executemany("INSERT INTO surgft_fam VALUES (?,?,?,?,?)",
                    [(task, arm, f, v[0], v[1]) for f, v in fams.items()])
    con.commit()
    C.log(f"[{task}/{arm}] families " + " ".join(f"{f}:{v[0]:+.2f}" for f, v in fams.items()))
    del opt, params, teardown
    torch.cuda.empty_cache()
    return em


def heads_from_rag(model, con, train, n=64):
    """Top-8 heads by |DLA| measured ON the fine-tuning distribution.

    The `override` circuit in the atlas was mapped on a five-token prompt, not on a
    143-token memo, so using it here would test the wrong map. This measures the
    answer-position DLA on the training memos themselves (one prompt per forward, so
    no padding) and is the fair version of circuit targeting.
    """
    import cx_neurons as N
    acc = torch.zeros(L, H, device="cuda")
    for e in train[:n]:
        b = C.Batch([dict(task=e["task"], ids=e["ids"], target=e["target"], foil=e["foil"])])
        with torch.no_grad():
            _, dla, _, _ = N.direct(model, b, want_neurons=False)
        acc += dla.abs().mean(1)          # (L,B,H) -> (L,H)
    acc /= min(n, len(train))
    flat = acc.flatten()
    heads = [(int(i) // H, int(i) % H) for i in flat.topk(N_HEAD).indices]
    con.executemany("INSERT INTO surgft_heads VALUES (?,?,?,?,?)",
                    [("override_rag", "circuit_wo", l, h, "o") for l, h in heads])
    con.commit()
    C.log("[override_rag] DLA heads on memos: " + ", ".join(
        f"L{l}H{h}({float(acc[l, h]):+.3f})" for l, h in heads))
    return heads


def heads_from_carry(model, con, tok, train, n=64):
    """Circuit heads for the carry split, measured on the carry prompts.

    DLA-at-answer needs one target and one foil token, and every carry answer
    starts with "1", so the contrast is the *tens digit* "1" (16) against "9"
    (24) at the first answer position. That is the right position and the right
    output channel class for a carry decision, but it is a proxy: it cannot see
    which heads write the units digit. Reported as such.
    """
    import cx_neurons as N
    nine = tok.encode("9", add_special_tokens=False)[0]
    acc = torch.zeros(L, H, device="cuda")
    for e in train[:n]:
        b = C.Batch([dict(task="arith_carry", ids=e["ids"], target=e["ans_ids"][0], foil=nine)])
        with torch.no_grad():
            _, dla, _, _ = N.direct(model, b, want_neurons=False)
        acc += dla.abs().mean(1)
    acc /= min(n, len(train))
    flat = acc.flatten()
    heads = [(int(i) // H, int(i) % H) for i in flat.topk(N_HEAD).indices]
    con.executemany("INSERT INTO surgft_heads VALUES (?,?,?,?,?)",
                    [("arith_carry", "circuit_wo", l, h, "o") for l, h in heads])
    con.commit()
    C.log("[arith_carry] tens-digit DLA heads: " + ", ".join(
        f"L{l}H{h}({float(acc[l, h]):+.3f})" for l, h in heads))
    return heads


def main():
    smoke = C.next_arg("--smoke") is not None
    tasks = (C.next_arg("--tasks") or "override,arithmetic").split(",")
    arm_list = (C.next_arg("--arms") or
                "circuit_wo,rand_wo,spare_wo,lora,lora_fair,circuit_qkvo").split(",")
    if smoke:
        global EPOCHS
        EPOCHS = 1
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS surgft (task TEXT, arm TEXT, trainable INT, steps INT, "
                "train_em REAL, em REAL, gap_acc REAL, gap REAL, ppl REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS surgft_fam (task TEXT, arm TEXT, family TEXT, metric REAL, acc REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS surgft_heads (task TEXT, arm TEXT, layer INT, head INT, kind TEXT)")
    if C.next_arg("--reset") is not None:
        con.execute("DELETE FROM surgft")
        con.execute("DELETE FROM surgft_fam")
        con.commit()
    skip_base = C.next_arg("--skip-base") is not None
    con.execute("CREATE TABLE IF NOT EXISTS surgft_base_fam (task TEXT, family TEXT, metric REAL, acc REAL)")
    con.commit()
    tok, model = C.load_model()

    if con.execute("select count(*) from surgft_heads where task='override'").fetchone()[0] == 0:
        for task in ("override", "arithmetic"):
            heads = con.execute("select layer, head from head_profile12 where family=? "
                                "order by abs(dla) desc limit 8", (task,)).fetchall()
            con.executemany("INSERT INTO surgft_heads VALUES (?,?,?,?,?)",
                            [(task, "circuit_wo", l, h, "o") for l, h in heads])
            C.log(f"[{task}] circuit heads " + ", ".join(f"L{l}H{h}" for l, h in heads))
        con.commit()

    for task in tasks:
        if task in ("override", "override_rag"):
            train, held = rag_split(tok, n=150 if not smoke else 40, seed=1234)
            if task == "override_rag" and con.execute(
                    "select count(*) from surgft_heads where task='override_rag'").fetchone()[0] == 0:
                heads_from_rag(model, con, train)
        elif task == "arith_carry":
            train, held = carry_split(tok)
            if con.execute("select count(*) from surgft_heads where task='arith_carry'").fetchone()[0] == 0:
                heads_from_carry(model, con, tok, train)
        else:
            train, held = arith_split(tok)
        if smoke:
            train, held = train[:16], held[:6]
        C.log(f"[{task}] train {len(train)} held {len(held)}")
        if not skip_base:
            em0, st0 = em_eval(model, tok, held)
            g0 = gap_eval(model, held)
            f0 = family_eval(model, con, tok)
            p0 = ppl_eval(model, tok)
            C.log(f"[{task}/base] EM {em0:.3f} stale {st0:.3f} gap {float(g0.mean()):+.2f} ppl {p0:.4f}")
            con.execute("INSERT INTO surgft VALUES (?,?,?,?,?,?,?,?,?)",
                        (task, "base", 0, 0, 0.0, em0, float((g0 > 0).float().mean()), float(g0.mean()), p0))
            con.execute("DELETE FROM surgft_base_fam WHERE task=?", (task,))
            con.executemany("INSERT INTO surgft_base_fam VALUES (?,?,?,?)",
                            [(task, f, v[0], v[1]) for f, v in f0.items()])
            con.commit()
        for arm in arm_list:
            if arm == "none":      # base-only pass, to (re)measure the untrained row
                continue
            run_arm(model, tok, con, task, arm, train, held)
        con.commit()
    C.log("[surgft] done")


if __name__ == "__main__":
    main()
