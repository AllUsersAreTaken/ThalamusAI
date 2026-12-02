"""Real-benchmark multi-task thalamus: ARC-Challenge, SQuAD, GSM8K.

Data: data/_real/{arc,squad,gsm}_*.json (HF datasets-server rows, 300 each,
cached 2026-11-30). Rows 0-199 train, 200-299 eval; the two halves never mix.

Arms, all 147,712-ish trainable parameters and the same step budget:
  mid   tap L6-L9,  gate L10-L17, 128 heads, width 128   (147,712)
  late  tap L6-L9,  gate L20-L27, 128 heads, width 128   (147,712)
  full  tap L6-L9,  gate L10-L27, 288 heads, width 128   (168,352)
  lora  rank-6 q_proj LoRA on L20-L27                    (147,456)
  switch  mid L10-L17 or late L20-L27, one 2-way switch   (164,353)
          per prompt: the dead band is identity, never both

Training: answer-token CE (teacher forced) + KL to the frozen model on a
128-token wiki slice + L2 on the gains, tasks alternating per step.

Eval: exact match over all answer tokens under teacher forcing, plus the
fraction of answer tokens whose argmax is correct. This is a constrained
scoring protocol, not free generation -- a 0.6B model asked to write full
GSM8K reasoning would be scored very differently.

python harness/cx_real.py --arm mid --steps 360 --seed 0
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import cx_common as C
import cx_surgft as S
import cx_switch as SW
import cx_thal as T
import cx_thal2 as T2

REAL = C.ROOT / "data/_real"
LR = 3e-3
KL_W = 1.0
L2_W = 1e-4
BS = 2
TASKS = ("arc", "squad", "gsm")


def _rows(name):
    out = []
    for off in (0, 100, 200):
        p = REAL / f"{name}_{off}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        out += [r["row"] for r in d["rows"]]
    return out


def _cut(tok, text, n=150):
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[:n]) if len(ids) > n else text


def build(tok):
    items = {"arc": [], "squad": [], "gsm": []}
    for r in _rows("arc"):
        ch = r["choices"]
        opts = " ".join(f"{l}. {t}" for l, t in zip(ch["label"], ch["text"]))
        q = f"Question: {r['question']}\n{opts}\nAnswer:"
        items["arc"].append(dict(task="arc", prompt=q, ans=" " + r["answerKey"]))
    for r in _rows("squad"):
        a = r["answers"]["text"][0] if r["answers"]["text"] else ""
        if not a:
            continue
        q = f"Passage: {_cut(tok, r['context'])}\nQuestion: {r['question']}\nAnswer:"
        items["squad"].append(dict(task="squad", prompt=q, ans=" " + a))
    for r in _rows("gsm"):
        num = r["answer"].split("####")[-1].strip().replace(",", "")
        q = f"Question: {_cut(tok, r['question'], 120)}\nAnswer:"
        items["gsm"].append(dict(task="gsm", prompt=q, ans=" " + num))

    out = {}
    for t, ents in items.items():
        built = []
        for e in ents:
            aid = tok.encode(e["ans"], add_special_tokens=False)
            if not aid or len(aid) > 6:
                continue
            built.append(dict(task=t, ids=tok.encode(e["prompt"], add_special_tokens=False),
                              ans_ids=aid, prompt=e["prompt"]))
        out[t] = built
    return {t: (v[:200], v[200:300]) for t, v in out.items()}


def padded(items):
    seqs = [(it["ids"] + it["ans_ids"], len(it["ids"]), it["ans_ids"]) for it in items]
    B = len(items)
    T = max(len(s) for s, _, _ in seqs)
    ids = torch.full((B, T), C.EOS, dtype=torch.long, device="cuda")
    mask = torch.zeros((B, T), dtype=torch.long, device="cuda")
    lab = torch.full((B, T), -100, dtype=torch.long, device="cuda")
    for i, (s, st, ans) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, device="cuda")
        mask[i, : len(s)] = 1
        lab[i, st : st + len(ans)] = torch.tensor(ans, device="cuda")
    return ids, mask, lab


def ce(model, items):
    ids, mask, lab = padded(items)
    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    lg = out.logits[:, :-1].float().reshape(-1, out.logits.shape[-1])
    return F.cross_entropy(lg, lab[:, 1:].reshape(-1), ignore_index=-100)


@torch.no_grad()
def evaluate(model, items, chunk=8):
    em, tok_ok, tok_n = 0, 0, 0
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        ids, mask, _ = padded(sub)
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
        for k, it in enumerate(sub):
            st, ans = len(it["ids"]), it["ans_ids"]
            good = True
            for j, a in enumerate(ans):
                pred = int(out.logits[k, st + j - 1].argmax())
                good &= pred == a
                tok_ok += int(pred == a)
                tok_n += 1
            em += int(good)
    return em / len(items), tok_ok / max(tok_n, 1)


@torch.no_grad()
def route_stats(model, obj, items):
    """Prompt-level switch state: mean beta over prompt positions, fraction mid."""
    betas, mid = [], 0
    for i in range(0, len(items), 8):
        sub = items[i:i + 8]
        ids, mask, _ = padded(sub)
        model(input_ids=ids, attention_mask=mask, use_cache=False)
        b = obj.beta
        for k, it in enumerate(sub):
            st = len(it["ids"])
            v = float(b[k, :st].mean())
            betas.append(v)
            mid += int(v > 0.5)
    return mid / max(len(betas), 1), sum(betas) / max(len(betas), 1)


def build_arm(model, arm, seed, load=True):
    if arm in ("mid", "late", "full"):
        T2.TAP, T2.HID = (6, 7, 8, 9), 128
        T2.GATE0, T2.GATE1 = {"mid": (10, 18), "late": (20, 28), "full": (10, 28)}[arm]
        T2.NGATE = (T2.GATE1 - T2.GATE0) * 16
        return T2.build_arm(model, f"real_{arm}", seed, load=load)
    if arm == "switch":
        obj = SW.SwitchThalamus(seed=seed).cuda()
        path = T2.CKPT / f"thal2_real_switch_{seed}.pt"
        if load and path.exists():
            obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
        obj.attach(model)
        return obj, obj.params(), obj.detach
    obj = T.LoraLate(6)
    path = T2.CKPT / f"thal2_real_{arm}_{seed}.pt"
    if load and path.exists():
        obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
    obj.attach(model)
    return obj, obj.params(), obj.detach


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS real (arm TEXT, seed INT, task TEXT, split TEXT, n INT, "
                "em REAL, tok_acc REAL, ppl REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS real_route (arm TEXT, seed INT, task TEXT, split TEXT, "
                "n INT, frac_mid REAL, beta_mean REAL)")
    arm = C.next_arg("--arm") or "mid"
    seed = int(C.next_arg("--seed") or 0)
    steps = int(C.next_arg("--steps") or 360)
    d = build(tok)
    T2.LENGTH_MATCH = False

    con.execute("DELETE FROM real WHERE arm=? AND seed=? AND split='eval'", (arm, seed))
    obj, params, teardown = build_arm(model, arm, seed, load=False)
    obj.train()
    npar = sum(p.numel() for p in params)
    C.log(f"[real] arm {arm} seed {seed} params {npar:,} steps {steps}")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    path = T2.CKPT / f"thal2_real_{arm}_{seed}.pt"
    start = 0
    if path.exists() and C.next_arg("--fresh") is None:
        ck = torch.load(path, map_location="cuda")
        obj.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        C.log(f"[real] resumed at {start}")

    anchor = T2.wiki_slices(tok)[1]
    model.train()
    rng = random.Random(1000 * seed + 7)
    t0 = time.time()
    for step in range(start, steps):
        task = TASKS[step % 3]
        tr = d[task][0]
        items = rng.sample(tr, min(BS, len(tr)))
        loss_ce = ce(model, items)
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
        (loss_ce + KL_W * kl + L2_W * l2).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 30 == 0 or step == steps - 1:
            C.log(f"[real/{arm}/{seed}] {step:4d} {task:5s} ce {float(loss_ce):.4f} kl {float(kl):.6f} "
                  f"| {time.time()-t0:.0f}s")
        if (step + 1) % 120 == 0:
            torch.save({"step": step + 1, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    torch.save({"step": steps, "model": obj.state_dict(), "opt": opt.state_dict()}, path)
    teardown()
    model.eval()

    obj, params, teardown = build_arm(model, arm, seed)
    obj.eval()
    ppl = S.ppl_eval(model, tok)
    for task in TASKS:
        em, ta = evaluate(model, d[task][1])
        con.execute("INSERT INTO real VALUES (?,?,?,?,?,?,?,?)",
                    (arm, seed, task, "eval", len(d[task][1]), em, ta, ppl))
        C.log(f"[real] {arm}/{seed} {task:5s} EM {em:.3f} tok_acc {ta:.3f} n={len(d[task][1])} | ppl {ppl:.4f}")
        if arm == "switch":
            frac, bmu = route_stats(model, obj, d[task][1])
            con.execute("INSERT INTO real_route VALUES (?,?,?,?,?,?,?)",
                        (arm, seed, task, "eval", len(d[task][1]), frac, bmu))
            C.log(f"[real] switch route {task:5s} frac_mid {frac:.3f} mean beta {bmu:.3f}")
    con.commit()
    teardown()
    C.log("[real] done")


if __name__ == "__main__":
    main()
