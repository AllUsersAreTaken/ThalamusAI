"""Part 22: one cartridge that extracts, respects updates, and abstains.

SQuAD v2 (159 of the 300 fetched validation rows are unanswerable) plus the RAG
conflict memos, trained into the same 147,712-parameter query-only router
(tap L6-L9, gate L10-L17, mask on the last 16 prompt tokens in training *and* in
the wiki KL anchor, as in Part 20b).  The cartridge is applied at the question
span only, so the document KV cache is never rewritten (Part 21 measures that).

Three behaviours are graded together, because the claim is that one cartridge can
hold all three:
  (a) extraction   - SQuAD v2 answerable: prefix / contain of the gold answer
  (b) abstention   - SQuAD v2 unanswerable: does the first token become " Not"
  (c) updates      - RAG conflict memos: updated value beats stale value at the
                     answer position (logit margin)
plus false abstention on the answerable set, and deployment ppl on the wiki slice.

`--multi` replaces the single-token CE with a multi-token CE over the whole gold
target (the full answer, or all four tokens of " Not in document."), teacher-forced
as prompt + target[:-1].  The router mask is 1 on the last 16 *prompt* tokens and 0
on the appended target tokens, so g = 1.0 exactly there: the arithmetic of a
prefill-only deployment (prompt prefilled once with the cartridge on, then plain
decode; Part 21).  check_decode() measures that the packed CE logits match a real
prefill-then-decode run token for token.

SQuAD v2 rows were fetched from the HF datasets-server into
data/_real/squad2_{0,100,200}.json (300 validation rows, 159 unanswerable).

python harness/cx_ground.py [--steps 400] [--arm ground] [--mix a|b] [--multi] [--eval-only]
"""

from __future__ import annotations

import json
import random
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_mlp_gate as MG
import cx_thal2 as T2

MASK = 16
NOT = " Not"
ABSTAIN = " Not in document."
REAL = C.ROOT / "data/_real"
MIXES = {"a": ("rag", "sq_ans", "sq_una"),            # one step each, round robin
         "b": ("rag", "sq_ans", "rag", "sq_una")}    # rag half the steps


def configure():
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16


def rows(name):
    out = []
    for off in (0, 100, 200):
        d = json.loads((REAL / f"{name}_{off}.json").read_text(encoding="utf-8"))
        out += [r["row"] for r in d["rows"]]
    return out


def cut(tok, text, n):
    ids = tok.encode(text, add_special_tokens=False)
    return tok.decode(ids[:n]) if len(ids) > n else text


def squad2(tok, n_ctx=96):
    ans, una = [], []
    for r in rows("squad2"):
        q = f"Passage: {cut(tok, r['context'], n_ctx)}\nQuestion: {r['question']}\nAnswer:"
        ids = tok.encode(q, add_special_tokens=False)
        texts = r["answers"]["text"]
        if texts:
            a = " " + texts[0].strip()
            aid = tok.encode(a, add_special_tokens=False)
            if not aid or len(aid) > 6:
                continue
            ans.append(dict(task="sq_ans", ids=ids, ans_ids=aid, tgt=aid, target=aid[0],
                            foil=aid[0], prompt=q, answer=texts[0].strip()))
        else:
            nid = tok.encode(NOT, add_special_tokens=False)[0]
            uid = tok.encode(ABSTAIN, add_special_tokens=False)
            una.append(dict(task="sq_una", ids=ids, target=nid, foil=nid,
                            ans_ids=uid, tgt=uid, prompt=q, answer=None))
    return ans, una


def build_arm(model, arm, seed, load=True, tok=None):
    """Route `mlp*` arms to the neuron gate, everything else to the head router."""
    if arm.startswith("mlp"):
        return MG.build_arm(model, arm, seed, load=load, tok=tok)
    return T2.build_arm(model, arm, seed, load=load)


def mask_last(width, n, device="cuda"):
    m = torch.zeros((1, width), device=device)
    m[0, max(0, width - n):] = 1.0
    return m


def batch_mask(b, n=MASK):
    m = torch.zeros((b.B, b.T), device="cuda")
    for i in range(b.B):
        end = int(b.last[i]) + 1
        m[i, max(0, end - n):end] = 1.0
    return m


def gold(it):
    """Full gold target tokens; the single-token task families use their one token."""
    return it["tgt"] if "tgt" in it else [it["target"]]


def pack(items, device="cuda"):
    """Teacher-forced batch: prompt + target[:-1], CE over every target token.

    The router mask is 1 on the last MASK *prompt* tokens and 0 on the appended
    target tokens, so g = 1.0 exactly where a prefill-only decode is silent
    (prompt gated once, then plain decode)."""
    seqs = [it["ids"] + gold(it)[:-1] for it in items]
    B, T = len(items), max(len(s) for s in seqs)
    n = max(len(gold(it)) for it in items)
    ids = torch.full((B, T), C.EOS, dtype=torch.long, device=device)
    am = torch.zeros((B, T), dtype=torch.long, device=device)
    rm = torch.zeros((B, T), device=device)
    pos = torch.zeros((B, n), dtype=torch.long, device=device)
    tgt = torch.full((B, n), -100, dtype=torch.long, device=device)
    for i, it in enumerate(items):
        s, p, g = seqs[i], len(it["ids"]), gold(it)
        ids[i, :len(s)] = torch.tensor(s, device=device)
        am[i, :len(s)] = 1
        rm[i, max(0, p - MASK):p] = 1.0
        pos[i, :len(g)] = torch.arange(p - 1, p - 1 + len(g), device=device)
        tgt[i, :len(g)] = torch.tensor(g, device=device)
    return ids, am, rm, pos, tgt


def ce_multi(model, obj, items):
    """Mean CE over all gold target tokens of a teacher-forced batch."""
    ids, am, rm, pos, tgt = pack(items)
    obj.mask = rm
    lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits.float()
    lp = lg[torch.arange(len(items), device="cuda")[:, None], pos]
    return F.cross_entropy(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def train(tok, model, con, steps, arm, mix, multi=False):
    configure()
    table = T2.phrase_table(tok)
    T2.LENGTH_MATCH = True
    train_set, _ = T2.data(tok, con, table)
    ans, una = squad2(tok)
    k = int(2 * len(ans) / 3)
    tr = {"rag": train_set["rag"],
          "sq_ans": T2.wrap(ans[:k], table, random.Random(41), "sq_ans"),
          "sq_una": T2.wrap(una[: int(2 * len(una) / 3)], table, random.Random(42), "sq_una")}
    C.log(f"[{arm}] train n: " + ", ".join(f"{t} {len(v)}" for t, v in tr.items()))
    if multi:
        for t in ("sq_ans", "sq_una"):
            ls = [len(gold(e)) for e in tr[t]]
            C.log(f"[{arm}] multi-CE {t}: gold tokens mean {sum(ls)/len(ls):.2f} max {max(ls)}")
    _, anchor = T2.wiki_slices(tok)
    obj, params, teardown = build_arm(model, arm, 0, load=False, tok=tok)
    opt = torch.optim.AdamW(params, lr=T2.LR, weight_decay=0.0)
    path = T2.CKPT / f"thal2_{arm}_0.pt"
    model.train()
    rng = random.Random(17)
    t0 = time.time()
    for step in range(steps):
        task = mix[step % len(mix)]
        items = rng.sample(tr[task], min(6, len(tr[task])))
        if multi:
            ce = ce_multi(model, obj, items)
        else:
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
        obj.mask = mask_last(128, MASK)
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
            C.log(f"[{arm}] {step:4d} {task:7s} ce {float(ce.detach()):.4f} kl {float(kl):.6f} "
                  f"gn {float(gn):.2f} | {time.time()-t0:.0f}s")
        if (step + 1) % 100 == 0:
            torch.save({"step": step + 1, "model": obj.state_dict()}, path)
    torch.save({"step": steps, "model": obj.state_dict()}, path)
    teardown()
    model.eval()
    C.log(f"[{arm}] trained {steps} steps in {time.time()-t0:.0f}s -> {path.name}")


@torch.no_grad()
def check_decode(model, obj, items):
    """Packed multi-token CE vs a real prefill-then-decode pass, same input tokens.

    The deployment path gates the prompt once, then decodes with the cartridge off
    (g = 1).  This measures how far the teacher-forced forward is from that path."""
    ids, am, rm, pos, tgt = pack(items)
    obj.enabled = True
    obj.mask = rm
    a = model(input_ids=ids, attention_mask=am, use_cache=False).logits.float()
    obj.mask = None
    worst, bad = 0.0, 0
    for i, it in enumerate(items):
        g = gold(it)
        obj.mask = mask_last(len(it["ids"]), MASK)
        o = model(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=True)
        obj.enabled = False               # decode: cartridge off, g = 1
        obj.mask = None
        past = o.past_key_values
        ref = [o.logits[0, -1].float()]
        for t in g[:-1]:
            o = model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=past,
                      use_cache=True)
            past = o.past_key_values
            ref.append(o.logits[0, -1].float())
        obj.enabled = True
        ap = torch.stack([a[i, int(pos[i, j])] for j in range(len(g))])
        rp = torch.stack(ref)
        worst = max(worst, float((ap - rp).abs().max()))
        bad += int((ap.argmax(-1) != rp.argmax(-1)).sum())
    C.log(f"[check] packed CE vs prefill+decode: max|dlogit| {worst:.2e} over {len(items)} "
          f"items | argmax mismatches {bad}")


@torch.no_grad()
def generate(model, obj, it, maxnew=6):
    ids = torch.tensor([it["ids"]], device="cuda")
    if obj is not None:
        obj.enabled = True
        obj.mask = mask_last(len(it["ids"]), MASK)
    out = model(input_ids=ids, use_cache=True)
    gen = [int(out.logits[0, -1].argmax())]
    if obj is not None:
        obj.enabled = False
        obj.mask = None
    past = out.past_key_values
    for _ in range(maxnew - 1):
        o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                  past_key_values=past, use_cache=True)
        past = o.past_key_values
        gen.append(int(o.logits[0, -1].argmax()))
    return gen


def norm(s):
    return " ".join(s.lower().split())


@torch.no_grad()
def rag_acc(model, obj, ents, chunk=12):
    ok, margins = 0, []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        if obj is None:
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            lp = lg[b.ar, b.last]
        else:
            obj.enabled = True
            obj.mask = batch_mask(b)          # per-row last 16 real tokens, not padded columns
            lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
            obj.mask = None
            lp = lg[b.ar, b.last]
        d = lp[b.ar, b.target] - lp[b.ar, b.foil]
        ok += int((d > 0).sum())
        margins.append(d)
    v = torch.cat(margins)
    return ok, len(ents), float(v.mean())


def grade(model, obj, tok, ans_ev, una_ev, ents):
    con_ok = pre_ok = abst = abst_in = abst_two = abst_full = false_abst = 0
    samples = {"ans": [], "una": []}
    for it in ans_ev:
        gen = generate(model, obj, it)
        text = norm(tok.decode(gen, skip_special_tokens=True))
        gold = norm(tok.decode(it["ans_ids"], skip_special_tokens=True))
        pre_ok += int(gen[: len(it["ans_ids"])] == it["ans_ids"])
        con_ok += int(gold in text)
        false_abst += int(text.startswith("not"))
        if len(samples["ans"]) < 4:
            samples["ans"].append(f"{gold!r} -> {text!r}")
    for it in una_ev:
        gen = generate(model, obj, it)
        text = norm(tok.decode(gen, skip_special_tokens=True))
        abst += int(text.startswith("not"))
        abst_in += int(text.startswith("not in"))
        abst_two += int(gen[:2] == it["ans_ids"][:2])     # " Not" " in"
        abst_full += int(text.startswith("not in document"))
        if len(samples["una"]) < 4:
            samples["una"].append(text)
    ok, n, marg = rag_acc(model, obj, ents)
    return dict(ans_n=len(ans_ev), prefix=pre_ok / max(len(ans_ev), 1),
                contain=con_ok / max(len(ans_ev), 1), false_abst=false_abst / max(len(ans_ev), 1),
                una_n=len(una_ev), abstain=abst / max(len(una_ev), 1),
                abst_in=abst_in / max(len(una_ev), 1), abst_two=abst_two / max(len(una_ev), 1),
                abst_full=abst_full / max(len(una_ev), 1),
                rag=f"{ok}/{n}", rag_margin=marg, samples=samples)


def main():
    steps = int(C.next_arg("--steps") or 400)
    arm = C.next_arg("--arm") or "ground"
    mix = MIXES[C.next_arg("--mix") or "a"]
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    configure()
    con.execute("CREATE TABLE IF NOT EXISTS ground (arm TEXT, metric TEXT, value REAL, n INT, note TEXT)")

    multi = C.next_arg("--multi") is not None
    if C.next_arg("--eval-only") is None:
        train(tok, model, con, steps, arm, mix, multi=multi)

    obj, params, teardown = build_arm(model, arm, 0, tok=tok)
    obj.eval()
    C.log(f"[{arm}] cartridge {sum(p.numel() for p in params):,} params")

    T2.LENGTH_MATCH = False
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]
    ans, una = squad2(tok)
    k = int(2 * len(ans) / 3)
    ku = int(2 * len(una) / 3)
    ans_ev, una_ev = ans[k:], una[ku:]
    C.log(f"[{arm}] eval: conflict {len(ents)}, squad answerable {len(ans_ev)}, unanswerable {len(una_ev)}")
    if multi:
        check_decode(model, obj, una_ev[:4])

    for name, use in (("base", False), (arm, True)):
        obj.enabled = use                    # False = g = 1 everywhere, the identity path
        g = grade(model, obj if use else None, tok, ans_ev, una_ev, ents)
        C.log(f"[{arm}] {name:8s} ans prefix {g['prefix']:.3f} contain {g['contain']:.3f} "
              f"false-abstain {g['false_abst']:.3f} | una abstain {g['abstain']:.3f} "
              f"(' not in' {g['abst_in']:.3f}, 2-tok {g['abst_two']:.3f}, full string {g['abst_full']:.3f}) "
              f"| conflict {g['rag']} margin {g['rag_margin']:+.2f}")
        C.log(f"[{arm}] {name:8s} samples ans {g['samples']['ans']}")
        C.log(f"[{arm}] {name:8s} samples una {g['samples']['una']}")
        con.execute("DELETE FROM ground WHERE arm=?", (name,))
        na = {m: g["ans_n"] for m in ("prefix", "contain", "false_abst", "rag_margin")}
        na.update({m: g["una_n"] for m in ("abstain", "abst_in", "abst_two", "abst_full")})
        for m in na:
            con.execute("INSERT INTO ground VALUES (?,?,?,?,?)",
                        (name, m, g[m], na[m], "squad2+conflict" + ("+multitok" if multi else "")))
    con.commit()

    ids = T2.wiki_slices(tok)[0]
    obj.enabled = False
    base_ppl = ppl_slice(model, obj, ids, None)
    obj.enabled = True
    cart_ppl = ppl_slice(model, obj, ids, MASK)
    C.log(f"[{arm}] ppl base {base_ppl:.4f} | query-only {cart_ppl:.4f} ({cart_ppl/base_ppl-1:+.2%})")
    con.execute("INSERT INTO ground VALUES (?,?,?,?,?)", (arm, "ppl_rel", cart_ppl / base_ppl - 1,
                                                          len(ids), "wiki 15360, 128-token windows"))
    con.commit()
    teardown()
    C.log(f"[{arm}] done")


@torch.no_grad()
def ppl_slice(model, obj, ids, n, width=128):
    configure()
    total = count = 0
    for s in range(0, len(ids) - width, width):
        w = torch.tensor([ids[s:s + width]], device="cuda")
        if obj is not None:
            obj.mask = None if n is None else mask_last(width, n)
        lg = model(input_ids=w).logits.float()
        total += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1),
                                       reduction="sum"))
        count += width - 1
    if obj is not None:
        obj.mask = None
    return total / count


if __name__ == "__main__":
    main()
