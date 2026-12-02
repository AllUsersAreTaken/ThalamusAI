"""Part 20b: does query-only training close the RAG gap, or is the repair in the document?

Part 20 evaluated the full-prompt `ladder3` router with a query-only mask at test
time only: 145/150 (full gating) -> 128/150 (last 16 tokens) -> 110/150 (last 4) on
raw held-out conflict memos.  That is a train/test mismatch by construction, so it
bounds the price of query-only deployment but cannot say whether the missing 17 items
are a property of the mechanism or an artefact of training with every token gated.

This trains the identical router (tap L6-L9, gate L10-L17, width 128, 147,712
parameters) for the identical 400 steps, data order and seed, with the mask ON in
training: g = 1.0 on every document position, g(x) only on the last MASK tokens of
each training prompt and of the wiki KL anchor.  Then it re-runs the Part 20 ledger
with that router.

  recovered ~145/150   the gap was train/test mismatch; query-only is a real adapter
  stuck near ~128/150  the conflict repair needs document-token K/V rewrites

Also reports deployment ppl: the same 15,360-token slice scored with the mask on, so
112 of every 128 positions run at g = 1.

python harness/cx_ladderq.py [--steps 400]
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_thal2 as T2
import cx_surgft as S

MASK = 16
ARM = "ladder3q"


def configure():
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16


def batch_mask(b, n=MASK, device="cuda"):
    m = torch.zeros((b.B, b.T), device=device)
    for i in range(b.B):
        end = int(b.last[i]) + 1
        m[i, max(0, end - n):end] = 1.0
    return m


def anchor_mask(width, n=MASK, device="cuda"):
    m = torch.zeros((1, width), device=device)
    m[0, width - n:] = 1.0
    return m


def train(tok, model, con, steps):
    train_set, _ = T2.data(tok, con, T2.phrase_table(tok))
    _, anchor = T2.wiki_slices(tok)
    obj, params, teardown = T2.build_arm(model, ARM, 0, load=False)
    opt = torch.optim.AdamW(params, lr=T2.LR, weight_decay=0.0)
    path = T2.CKPT / f"thal2_{ARM}_0.pt"
    model.train()
    rng = random.Random(1000 * 0 + 17)          # the ladder3 data order
    t0 = time.time()
    for step in range(steps):
        task = T2.TASKS[step % len(T2.TASKS)]
        items = rng.sample(train_set[task], min(T2.BS[task], len(train_set[task])))
        bb = C.Batch(items)
        obj.mask = batch_mask(bb)
        out = model(input_ids=bb.ids, attention_mask=bb.mask, use_cache=False)
        ce = F.cross_entropy(out.logits[bb.ar, bb.last].float(), bb.target)
        s = rng.randrange(0, len(anchor) - 129)
        wid = torch.tensor([anchor[s:s + 128]], device="cuda")
        obj.enabled = False
        with torch.no_grad():
            base_lg = model(input_ids=wid, use_cache=False).logits.float()
        obj.enabled = True
        obj.mask = anchor_mask(128)
        rl = model(input_ids=wid, use_cache=False).logits.float()
        p = F.log_softmax(rl[:, :-1], -1).reshape(-1, rl.shape[-1])
        q = F.softmax(base_lg[:, :-1], -1).reshape(-1, base_lg.shape[-1])
        kl = F.kl_div(p, q, reduction="sum") / p.shape[0]
        l2 = (obj.a.float() ** 2).mean() if obj.a is not None else torch.zeros((), device="cuda")
        loss = ce + T2.KL_W * kl + T2.L2_W * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 40 == 0 or step == steps - 1:
            C.log(f"[{ARM}] {step:4d} {task:9s} ce {float(ce):.4f} kl {float(kl):.6f} "
                  f"l2 {float(l2):.5f} gn {float(gn):.2f} | {time.time()-t0:.0f}s")
        if (step + 1) % 100 == 0:
            torch.save({"step": step + 1, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    torch.save({"step": steps, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    teardown()
    model.eval()
    C.log(f"[{ARM}] trained {steps} steps in {time.time()-t0:.0f}s -> {path.name}")


def set_mask(obj, b, n):
    if n is None:
        obj.mask = None
        return
    m = torch.zeros((b.B, b.T), device=b.ids.device)
    for i in range(b.B):
        end = int(b.last[i]) + 1
        m[i, max(0, end - n):end] = 1.0
    obj.mask = m


@torch.no_grad()
def score(model, obj, ents, n, chunk=12):
    vals = []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        set_mask(obj, b, n)
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
    obj.mask = None
    v = torch.cat(vals)
    return float((v > 0).float().mean()), float(v.mean()), int(v.numel())


@torch.no_grad()
def ppl_slice(model, obj, ids, n, width=128):
    """NLL over the 15,360-token slice; n=None keeps full gating, n=k masks all but k."""
    total, count = 0.0, 0
    for s in range(0, len(ids) - width, width):
        w = torch.tensor([ids[s:s + width]], device="cuda")
        obj.mask = None if n is None else anchor_mask(width, n)
        lg = model(input_ids=w).logits.float()
        total += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                       w[:, 1:].reshape(-1), reduction="sum"))
        count += width - 1
    obj.mask = None
    return total / count


def main():
    steps = int(C.next_arg("--steps") or 400)
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    configure()
    con.execute("CREATE TABLE IF NOT EXISTS prefill_retrain (arm TEXT, span TEXT, n INT, acc REAL, "
                "metric REAL, note TEXT)")
    con.execute("DELETE FROM prefill_retrain")
    con.commit()

    if C.next_arg("--eval-only") is None:
        train(tok, model, con, steps)

    obj, params, teardown = T2.build_arm(model, ARM, 0)
    obj.eval()
    C.log(f"[{ARM}] loaded, params {sum(p.numel() for p in params):,}")

    T2.LENGTH_MATCH = False                       # raw memos, as Part 20 evaluated
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]

    for n in (None, 64, 32, 16, 8, 4, 1):
        acc, met, nn = score(model, obj, ents, n)
        label = "all" if n is None else str(n)
        C.log(f"[{ARM}] rag span={label:>3s} acc {acc:.3f} ({int(round(acc*nn))}/{nn}) metric {met:+.3f}")
        con.execute("INSERT INTO prefill_retrain VALUES (?,?,?,?,?,?)",
                    (ARM, label, nn, acc, met, "query-only trained"))
        con.commit()

    for fam in ("induction", "ioi", "factual"):
        acc, met, nn = score(model, obj, ev[fam], MASK)
        C.log(f"[{ARM}] {fam:9s} (masked eval) acc {acc:.3f} metric {met:+.3f} n={nn}")
        con.execute("INSERT INTO prefill_retrain VALUES (?,?,?,?,?,?)",
                    (ARM, fam, nn, acc, met, "masked eval"))

    ppl_ids = T2.wiki_slices(tok)[0]           # the perplexity slice, never the KL anchor
    obj.enabled = False
    p_base = ppl_slice(model, obj, ppl_ids, None)
    obj.enabled = True
    p_full = ppl_slice(model, obj, ppl_ids, None)
    p_mask = ppl_slice(model, obj, ppl_ids, MASK)
    C.log(f"[{ARM}] ppl base {p_base:.4f} | full gating {p_full:.4f} ({p_full/p_base-1:+.2%}) "
          f"| query-only {p_mask:.4f} ({p_mask/p_base-1:+.2%})")
    for k, v in (("ppl_base", p_base), ("ppl_full", p_full), ("ppl_masked", p_mask)):
        con.execute("INSERT INTO prefill_retrain VALUES (?,?,?,?,?,?)",
                    (ARM, k, len(ppl_ids), v, v / p_base - 1, "ppl"))
    con.commit()
    teardown()
    C.log(f"[{ARM}] done")


if __name__ == "__main__":
    main()
