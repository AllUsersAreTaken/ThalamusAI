"""Multi-skill thalamus: one L6-L9 -> L10-L17 router (147,712 params) trained
jointly on two different failure modes of frozen Qwen3-0.6B.

Skills that can be trained as next-token / answer-string CE in this harness:

  rag    conflict-supersession memos, 150 train / 150 held out, 1-token answer
  carry  a + b >= 10, 27 train / 18 held-out pairs, 2-token answer (CE over both)

Skills named in the request but NOT included, with reasons:
  codevar  the 12-family codevar task is a minimal-pair logit gap after
           "print(x)"; the target digit is not the model's next token, so it is
           not a trainable next-token objective. Training it would mean
           inventing a different task.
  source-monitored conflict  Part 10's task has no builder in this harness.

Arms (all tap L6-L9, gate L10-L17, width 128):
  multi   800 steps, alternating rag/carry (400 each)
  carry   400 steps, carry only          -- single-skill control for carry
  ladder3 the existing 400-step rag-only arm, read from thal2_ladder3_0.pt

Losses: CE on answer tokens + KL to the frozen model on a 128-token wiki slice
(same weights as cx_thal2) + L2 on the gains.

Tables: multi (arm, skill, n, acc, metric, ppl)

python harness/cx_multi.py [--train multi|carry] [--steps N]
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_rag as R
import cx_surgft as S
import cx_thal2 as T2

LR = 3e-3
KL_W = 1.0
L2_W = 1e-4
BS = 4


def answer_items(it):
    """(seq, labels_start, ans) for 1-token and 2-token items alike."""
    ans = it["ans_ids"] if "ans_ids" in it else [it["target"]]
    return it["ids"] + ans, len(it["ids"]), ans


def padded(items):
    B = len(items)
    seqs = [answer_items(it) for it in items]
    T = max(len(s) for s, _, _ in seqs)
    ids = torch.full((B, T), C.EOS, dtype=torch.long, device="cuda")
    mask = torch.zeros((B, T), dtype=torch.long, device="cuda")
    lab = torch.full((B, T), -100, dtype=torch.long, device="cuda")
    for i, (s, st, ans) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, device="cuda")
        mask[i, : len(s)] = 1
        lab[i, st : st + len(ans)] = torch.tensor(ans, device="cuda")
    return ids, mask, lab


def ce_mixed(model, items):
    ids, mask, lab = padded(items)
    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    lg = out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1])
    return F.cross_entropy(lg, lab[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def eval_skill(model, items, chunk=16):
    """Exact match under teacher forcing, plus the mean answer-token log-prob."""
    ok, nll, n = 0, 0.0, 0
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, _ = padded(sub)
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
        lp = F.log_softmax(out.logits.float(), -1)
        for k, (s, st, ans) in enumerate([answer_items(it) for it in sub]):
            good = True
            for j, a in enumerate(ans):
                pos = st + j - 1      # logits at pos predict token pos+1
                good &= int(out.logits[k, pos].argmax()) == a
                nll -= float(lp[k, pos, a])
                n += 1
            ok += int(good)
    return ok / len(items), nll / max(n, 1)


def train(tok, model, con, arm, steps, skills, seed=0):
    table = T2.phrase_table(tok)
    train_d, ev = T2.data(tok, con, table)
    rag_tr = train_d["rag"]
    carry_tr, carry_ev = S.carry_split(tok)
    anchor = T2.wiki_slices(tok)[1]
    sets = {"rag": rag_tr, "carry": carry_tr}

    obj, params, teardown = T2.build_arm(model, arm, seed, load=False)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    path = T2.CKPT / f"thal2_{arm}_{seed}.pt"
    model.train()
    rng = random.Random(31 + seed)
    t0 = time.time()
    for step in range(steps):
        task = skills[step % len(skills)]
        items = rng.sample(sets[task], min(BS, len(sets[task])))
        ce = ce_mixed(model, items)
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
        if step % 40 == 0 or step == steps - 1:
            C.log(f"[{arm}/{seed}] {step:4d} {task:6s} ce {float(ce):.4f} kl {float(kl):.6f} "
                  f"l2 {float(l2):.5f} gn {float(gn):.2f} | {time.time()-t0:.0f}s")
        if (step + 1) % 100 == 0:
            torch.save({"step": step + 1, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    torch.save({"step": steps, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    teardown()
    model.eval()
    C.log(f"[{arm}/{seed}] done {steps} steps in {time.time()-t0:.0f}s -> {path.name}")
    return ev["rag"], carry_ev


def report(con, arm, model, rag_ev, carry_ev, tok):
    ppl = S.ppl_eval(model, tok)
    for skill, ents in (("rag", rag_ev), ("carry", carry_ev)):
        acc, nll = eval_skill(model, ents)
        con.execute("INSERT INTO multi VALUES (?,?,?,?,?,?)", (arm, skill, len(ents), acc, nll, ppl))
        C.log(f"[multi] {arm:8s} {skill:6s} acc {acc:.3f} nll {nll:.4f} n={len(ents)} | ppl {ppl:.4f}")
    con.commit()


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS multi (arm TEXT, skill TEXT, n INT, acc REAL, metric REAL, ppl REAL)")
    for a in ("base", "multi", "carry"):
        con.execute("DELETE FROM multi WHERE arm=?", (a,))
    con.commit()
    T2.LENGTH_MATCH = False
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = 128
    steps = int(C.next_arg("--steps") or 800)
    arm = C.next_arg("--arm") or "multi"

    table = T2.phrase_table(tok)
    _, ev = T2.data(tok, con, table)
    _, carry_ev = S.carry_split(tok)
    report(con, "base", model, ev["rag"], carry_ev, tok)

    if arm == "multi":
        rag_ev, carry_ev = train(tok, model, con, "multi", steps, ("rag", "carry"))
    else:
        _, carry_ev = train(tok, model, con, "carry", steps, ("carry",))
        rag_ev = ev["rag"]
    obj, params, teardown = T2.build_arm(model, arm, 0)
    report(con, arm, model, rag_ev, carry_ev, tok)
    teardown()

    # the rag-only control is a separate checkpoint, already on disk
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    obj, params, teardown = T2.build_arm(model, "ladder3", 0)
    report(con, "ladder3", model, rag_ev, carry_ev, tok)
    teardown()
    C.log("[multi] done")


if __name__ == "__main__":
    main()
