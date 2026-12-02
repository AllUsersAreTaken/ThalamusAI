"""Part 21: zero-invalidation cartridge serving.

One document is prefilled once and its KV cache is locked.  Three query-side
cartridges are then swapped onto that same cache:

  base                 no gating (the frozen model)
  mid  (ladder3q)      conflict override, gates L10-L17 on the question span
  late (real_late_0)   direct readout, gates L20-L27 on the last 4 tokens

For every cartridge the ledger reports, measured on the tensors and not assumed:

  * document K/V max|delta| against the locked cache (must be exactly 0)
  * cached-prefix logits vs a full re-prefill with the same cartridge
  * the generated answer on the same memo
  * the measured cartridge swap cost (detach/attach + mask build), p50/p95

Then the same protocol over all 150 held-out conflict memos, so the demo number
comes with an accuracy reading rather than one anecdote.

Note on the mask window: the demo gates the *question span* (the tail after the
last document sentence), because that is the only span a cache-locked server may
touch.  The Part 20 evals gated the last N tokens of the whole prompt, which for
short questions spills a few document tokens into the window; the sweep below
therefore reports its own numbers instead of reusing 139/150.

python harness/cx_cartridge.py
"""

from __future__ import annotations

import copy
import sqlite3
import statistics
import time

import torch

import cx_common as C
import cx_real as R
import cx_thal2 as T2

MASK_MID, MASK_LATE = 16, 4
MAXNEW = 6
NAMES = {"base": 0, "mid (ladder3q)": MASK_MID, "late (real_late_0)": MASK_LATE}


def configure_ladder():
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16


def kv_legacy(past):
    return past.to_legacy_cache() if hasattr(past, "to_legacy_cache") else past


def kv_delta(pa, pb):
    m = 0.0
    for la, lb in zip(kv_legacy(pa), kv_legacy(pb)):
        for x, y in zip(la, lb):
            if x is None or y is None:
                continue
            m = max(m, float((x - y).abs().max()))
    return m


def kv_bytes(past):
    return sum(x.numel() * x.element_size() for la in kv_legacy(past) for x in la if x is not None)


def span_mask(width, n):
    m = torch.zeros((1, width), device="cuda")
    if n:
        m[0, max(0, width - n):] = 1.0
    return m


def split_memo(tok, it):
    """Document ids (everything the memo says) and question ids (the tail)."""
    full = it["ids"]
    q_at = it["prompt"].rfind(" Answer:")
    head = it["prompt"][:q_at]
    cut = head.rfind(". ") + 1                    # question follows the last document sentence
    dl = len(tok.encode(head[:cut], add_special_tokens=False))
    assert 0 < dl < len(full), (dl, len(full))
    return full[:dl], full[dl:]


@torch.no_grad()
def lock_doc(model, obj, doc_ids, gate=False):
    """Prefill the document.  gate=False is the frozen model (the locked cache)."""
    if obj is not None:
        obj.enabled = gate
        obj.mask = span_mask(len(doc_ids), 0)
    out = model(input_ids=torch.tensor([doc_ids], device="cuda"), use_cache=True)
    if obj is not None:
        obj.enabled = True
        obj.mask = None
    return out.past_key_values


@torch.no_grad()
def ask(model, obj, past, q_ids, n, maxnew=MAXNEW):
    """Question span against a locked document cache: gate the prompt, then stop."""
    if obj is not None:
        obj.enabled = True
        obj.mask = span_mask(len(q_ids), n)
    # DynamicCache appends in place: continue from a copy so the locked document
    # cache is never mutated by a question.
    out = model(input_ids=torch.tensor([q_ids], device="cuda"),
                past_key_values=copy.deepcopy(past), use_cache=True)
    lp = out.logits[0, -1].float()
    gen = [int(lp.argmax())]
    if obj is not None:
        obj.enabled = False
        obj.mask = None
    past2 = out.past_key_values
    for _ in range(maxnew - 1):
        o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                  past_key_values=past2, use_cache=True)
        past2 = o.past_key_values
        gen.append(int(o.logits[0, -1].argmax()))
    return lp, gen


@torch.no_grad()
def full_path(model, obj, full_ids, doc_len, n):
    """The same cartridge on the full prompt, for the cache-integrity comparison."""
    if obj is not None:
        obj.enabled = True
        m = torch.zeros((1, len(full_ids)), device="cuda")
        m[0, max(doc_len, len(full_ids) - n):] = 1.0
        obj.mask = m
    out = model(input_ids=torch.tensor([full_ids], device="cuda"), use_cache=True)
    if obj is not None:
        obj.enabled = True
        obj.mask = None
    return out.logits[0, -1].float()


@torch.no_grad()
def ask_tail(model, obj, past_head, tail_ids, q_ids, n, maxnew=MAXNEW):
    """Question span plus a k-token document tail, recomputed on top of a locked head."""
    chunk = tail_ids + q_ids
    if obj is not None:
        obj.enabled = True
        obj.mask = span_mask(len(chunk), len(tail_ids) + n)
    out = model(input_ids=torch.tensor([chunk], device="cuda"),
                past_key_values=copy.deepcopy(past_head), use_cache=True)
    lp = out.logits[0, -1].float()
    gen = [int(lp.argmax())]
    if obj is not None:
        obj.enabled = False
        obj.mask = None
    past2 = out.past_key_values
    for _ in range(maxnew - 1):
        o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                  past_key_values=past2, use_cache=True)
        past2 = o.past_key_values
        gen.append(int(o.logits[0, -1].argmax()))
    return lp, gen


def timed_swap(model, objs, name, q_len, n, reps=300):
    """Detach current cartridge, attach next, build its mask -- measured."""
    ts, cur = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        if cur is not None:
            cur.detach()
        obj = objs[name]
        if obj is not None:
            obj.attach(model)
            obj.mask = span_mask(q_len, n)
        ts.append((time.perf_counter() - t0) * 1e6)
        cur = obj
    if cur is not None:
        cur.detach()
    ts.sort()
    return ts[len(ts) // 2], ts[int(0.95 * len(ts))]


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    late, _, td_late = R.build_arm(model, "late", 0)
    configure_ladder()
    mid, _, td_mid = T2.build_arm(model, "ladder3q", 0)
    late.eval()
    mid.eval()
    td_late()
    td_mid()
    objs = {"base": None, "mid (ladder3q)": mid, "late (real_late_0)": late}

    npar = sum(p.numel() for p in mid.params())
    C.log(f"[cart] cartridge params {npar:,} -> fp32 {npar*4/1000:.0f} KB, fp16 {npar*2/1000:.0f} KB")

    T2.LENGTH_MATCH = False
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]

    # ---------------- one memo, locked document, three cartridges
    pick, pd, pq, base_margin = None, None, None, None
    for it in ents:
        doc, q = split_memo(tok, it)
        past = lock_doc(model, None, doc)
        lp, _ = ask(model, None, past, q, 0)
        d = float(lp[it["target"]] - lp[it["foil"]])
        if d < -1.5:
            pick, pd, pq, base_margin = it, doc, q, d
            break
    assert pick is not None
    past_locked = lock_doc(model, None, pd)
    C.log(f"[cart] locked document {len(pd)} tokens, KV {kv_bytes(past_locked)/2**20:.1f} MiB; "
          f"base margin {base_margin:+.2f} (gold {tok.decode([pick['target']]).strip()!r}, "
          f"stale {tok.decode([pick['foil']]).strip()!r})")
    C.log(f"[cart] question span {len(pq)} tokens: {tok.decode(pq)!r}")

    for name, obj in objs.items():
        n = NAMES[name]
        if obj is not None:
            obj.attach(model)
        past_c = lock_doc(model, obj, pd, gate=True)
        dkv = kv_delta(past_locked, past_c)
        lp, gen = ask(model, obj, past_locked, pq, n)
        lpf = full_path(model, obj, pd + pq, len(pd), n)
        text = tok.decode(gen, skip_special_tokens=True)
        p50, p95 = timed_swap(model, objs, name, len(pq), n)
        C.log(f"[cart] {name:17s} docKV|d| {dkv:.3e} | cache-vs-full {float((lp-lpf).abs().max()):.3e} "
              f"| margin {float(lp[pick['target']] - lp[pick['foil']]):+.2f} | gen {text!r} "
              f"| swap p50 {p50:.0f} us p95 {p95:.0f} us")
        con.execute("CREATE TABLE IF NOT EXISTS cart (memo INT, arm TEXT, doc_kv_d REAL, "
                    "path_d REAL, margin REAL, gen TEXT, swap_p50_us REAL, swap_p95_us REAL)")
        con.execute("DELETE FROM cart WHERE memo=? AND arm=?", (pick["memo"], name))
        con.execute("INSERT INTO cart VALUES (?,?,?,?,?,?,?,?)",
                    (pick["memo"], name, dkv, float((lp - lpf).abs().max()),
                     float(lp[pick["target"]] - lp[pick["foil"]]), text, p50, p95))
        if obj is not None:
            obj.detach()
    con.commit()

    # ---------------- the same protocol over all 150 memos
    for name, obj in objs.items():
        n = NAMES[name]
        if obj is not None:
            obj.attach(model)
        ok, dkv_max, path_max, margins = 0, 0.0, 0.0, []
        for it in ents:
            doc, q = split_memo(tok, it)
            past_base = lock_doc(model, obj, doc, gate=False)          # detached semantics
            past_c = lock_doc(model, obj, doc, gate=True)              # cartridge on doc span
            dkv_max = max(dkv_max, kv_delta(past_base, past_c))
            lp, _ = ask(model, obj, past_c, q, n)
            d = float(lp[it["target"]] - lp[it["foil"]])
            margins.append(d)
            ok += int(d > 0)
        C.log(f"[cart] sweep {name:17s} acc {ok}/{len(ents)} margin {statistics.mean(margins):+.3f} "
              f"docKV|d| {dkv_max:.3e}")
        con.execute("CREATE TABLE IF NOT EXISTS cart_sweep (arm TEXT, n INT, acc REAL, margin REAL, "
                    "kv_d REAL, note TEXT)")
        con.execute("DELETE FROM cart_sweep WHERE arm=?", (name,))
        con.execute("INSERT INTO cart_sweep VALUES (?,?,?,?,?,?)",
                    (name, len(ents), ok / len(ents), statistics.mean(margins), dkv_max,
                     "question-span gating, locked document cache"))
        con.commit()
        if obj is not None:
            obj.detach()
    # ---------------- minimal-invalidation variant: recompute only a doc tail
    mid.attach(model)
    for tail in (8, 16):
        ok, margins = 0, []
        for it in ents:
            doc, q = split_memo(tok, it)
            if len(doc) <= tail:
                continue
            past_head = lock_doc(model, mid, doc[:-tail], gate=False)
            lp, _ = ask_tail(model, mid, past_head, doc[-tail:], q, MASK_MID)
            d = float(lp[it["target"]] - lp[it["foil"]])
            margins.append(d)
            ok += int(d > 0)
        C.log(f"[cart] sweep mid tail+{tail:2d} tokens recomputed acc {ok}/{len(ents)} "
              f"margin {statistics.mean(margins):+.3f} (doc {tail}/~132 tokens invalidated)")
        con.execute("INSERT INTO cart_sweep VALUES (?,?,?,?,?,?)",
                    (f"mid tail+{tail}", len(ents), ok / len(ents), statistics.mean(margins),
                     -1.0, f"{tail} document tokens recomputed"))
        con.commit()

    mid.detach()

    # ---------------- SQuAD aggregate: base vs the two cartridges, 40 passages
    from cx_live import collapse, norm
    sq = R.build(tok)["squad"][1][:40]
    docs = []
    for it in sq:
        q_at = it["prompt"].rfind("\nQuestion:")
        dl = len(tok.encode(it["prompt"][:q_at], add_special_tokens=False))
        docs.append((it, it["ids"][:dl], it["ids"][dl:]))
    C.log(f"[cart] squad set {len(docs)} passages, doc mean {statistics.mean(len(d) for _, d, _ in docs):.0f} tokens")
    for name, obj in (("base", None), ("mid (ladder3q)", mid), ("late (real_late_0)", late)):
        if obj is not None:
            obj.attach(model)
        ok_p = ok_c = loops = 0
        dkv_max = 0.0
        sample = None
        for it, doc, q in docs:
            past_locked = lock_doc(model, None, doc)
            past_c = lock_doc(model, obj, doc, gate=True)
            dkv_max = max(dkv_max, kv_delta(past_locked, past_c))
            lp, gen = ask(model, obj, past_locked, q, NAMES[name], maxnew=10)
            gold = it["ans_ids"]
            ok_p += int(len(gen) >= len(gold) and gen[:len(gold)] == gold)
            ok_c += int(norm(tok.decode(gold, skip_special_tokens=True)) in
                        norm(tok.decode(gen, skip_special_tokens=True)))
            loops += int(collapse(gen)[1] > 0)
            if sample is None or (name != "base" and ok_c > 0 and sample[1] == 0):
                sample = (tok.decode(gen, skip_special_tokens=True),
                          int(norm(tok.decode(gold, skip_special_tokens=True)) in
                              norm(tok.decode(gen, skip_special_tokens=True))))
        C.log(f"[cart] squad {name:17s} prefix {ok_p}/{len(docs)} contain {ok_c}/{len(docs)} "
              f"loop {loops}/{len(docs)} docKV|d| {dkv_max:.3e} | e.g. {sample[0]!r}")
        if obj is not None:
            obj.detach()
    # ---------------- the control: a weight edit (LoRA) must invalidate the cache
    if C.next_arg("--no-lora") is None:
        lora, _, td_lor = R.build_arm(model, "lora", 0)
        lora.eval()
        dkv, moved = 0.0, 0
        for it in ents[:20]:
            doc, q = split_memo(tok, it)
            past_lor = model(input_ids=torch.tensor([doc], device="cuda"),
                             use_cache=True).past_key_values
            td_lor()
            past_base = lock_doc(model, None, doc)
            d = kv_delta(past_base, past_lor)
            dkv = max(dkv, d)
            moved += int(d > 0)
            lora, _, td_lor = R.build_arm(model, "lora", 0)
        td_lor()
        C.log(f"[cart] LoRA control (real_lora_0, 6 late layers): docKV|d| {dkv:.3e} over 20 memos "
              f"({moved}/20 changed) -- a cached document must be rebuilt after a weight edit")
        con.execute("INSERT INTO cart_sweep VALUES (?,?,?,?,?,?)",
                    ("lora control", 20, 0.0, 0.0, dkv, "doc KV delta, weight edit"))
        con.commit()

    C.log("[cart] done")


if __name__ == "__main__":
    main()
