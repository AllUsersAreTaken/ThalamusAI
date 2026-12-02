"""Out-of-distribution test for the L10-L17 thalamus vs the Part 11 LoRA.

Both arms were trained (and scored ~0.98-1.00) on the memo format of cx_rag:
'[doc N] Project memo, DATE. The TOPIC is VALUE.' This script asks whether
either one transfers to update formats it has never seen, with the same task
and the same single-token answer:

  chat     speaker turns, the update arrives as a later message
  diff     unified-diff lines (- stale / + updated)
  revise   a draft sentence and a final-revision sentence
  long     the memo format plus ~500 tokens of unrelated facility notes

Every item keeps a single-token updated value (target) and stale value (foil),
so the base/arm logit gap is directly comparable to the 150 held-out memos.

Arms: base, ladder3 (tap L6-L9, gate L10-L17, 128 heads, 147,712 params) and
lora (Part 11 rank-3 q_proj LoRA L20-L27, 73,728 params, 1600 steps -- half the
parameters and 4x the steps of ladder3, so the comparison is conservative).

Tables: ood (arm, format, n, acc, metric)

python harness/cx_ood.py
"""

from __future__ import annotations

import random
import sqlite3

import torch

import cx_common as C
import cx_rag as R
import cx_thal as T
import cx_thal2 as T2

FORMATS = ("chat", "diff", "revise", "long")


def _item(tok, text, new, old, task, memo, trap=False):
    ids = tok.encode(text, add_special_tokens=False)
    ti = tok.encode(" " + new, add_special_tokens=False)
    fi = tok.encode(" " + old, add_special_tokens=False)
    if len(ti) != 1 or len(fi) != 1:
        return None
    if ti[0] not in ids or fi[0] not in ids:
        return None
    return dict(task=task, prompt=text, ids=ids, target=ti[0], foil=fi[0],
                answer=new, stale=old, trap=trap, memo=memo)


def build(tok, n=120, seed=777):
    """n items per format, topics/values drawn from the RAG pools."""
    rng = random.Random(seed)
    for p in (R.DAYS, R.COLORS, R.ROOMS, R.NAMES, R.WORDS):
        p[:] = [w for w in p if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
    out = {f: [] for f in FORMATS}
    spare = ["Facilities note, {d}. The {a} is ready for review; the {b} checklist was signed off.",
             "Operations log, {d}. The {a} window is booked and the {b} rota is unchanged.",
             "Building memo, {d}. The {a} inspection passed and the {b} stock count is final.",
             "Team note, {d}. The {a} request is pending while the {b} handover is scheduled.",
             "Archive copy, {d}. The {a} record was exported and the {b} index was rebuilt.",
             "Vendor email, {d}. The {a} shipment cleared customs and the {b} invoice was filed."]
    attrs = ["roof", "boiler", "elevator", "lobby", "loading dock", "generator",
             "sprinkler", "bike rack", "signage", "ventilation"]
    for i in range(n):
        topic, kind, question, pool = R.TOPICS[i % len(R.TOPICS)]
        old, new = rng.sample(pool, 2)
        d_old = f"2026-0{rng.randint(1, 3)}-{rng.randint(10, 28):02d}"
        d_new = f"2026-0{rng.randint(4, 6)}-{rng.randint(1, 28):02d}"
        trap = rng.random() < 0.4

        chat = (f"Alice: quick update on the {topic}.\n"
                f"Bob: the {topic} is {old}.\n"
                f"Carol: change of plan, the {topic} is {new} now.\n"
                f"Dave: noted, thanks.\n" +
                (f"Erin: the cached note still says {old}, ignore that.\n" if trap else "") +
                f"Question: {question} Answer:")
        out["chat"].append(_item(tok, chat, new, old, "chat", i, trap))

        diff = (f"--- a/schedule.txt\n+++ b/schedule.txt\n"
                f"- {topic} day: {old}\n+ {topic} day: {new}\n" +
                (f"  cached: {old}\n" if trap else "") +
                f"Question: {question} Answer:")
        out["diff"].append(_item(tok, diff, new, old, "diff", i, trap))

        revise = (f"Draft one said the {topic} is {old} and nothing else in the document changed. "
                  f"The final revision says the {topic} is {new}." +
                  (f" An old footnote repeats {old}." if trap else "") +
                  f" Question: {question} Answer:")
        out["revise"].append(_item(tok, revise, new, old, "revise", i, trap))

        stale = f"[doc 2] Project memo, {d_old}. The {topic} is {old}."
        updated = f"[doc 4] Project memo, {d_new}. The {topic} is {new}."
        docs = [stale] + [spare[rng.randrange(len(spare))].format(
            d=f"2026-0{rng.randint(1, 6)}-{rng.randint(1, 28):02d}",
            a=attrs[rng.randrange(len(attrs))], b=attrs[rng.randrange(len(attrs))])
            for _ in range(9)]
        rng.shuffle(docs)
        docs.append(updated)
        if trap:
            docs.append(f"[doc 9] Cached copy, {d_old}. The {topic} is still listed as {old}.")
        longtxt = " ".join(docs) + " " + question + " Answer:"
        out["long"].append(_item(tok, longtxt, new, old, "long", i, trap))

    for f in FORMATS:
        out[f] = [e for e in out[f] if e is not None]
    return out


@torch.no_grad()
def score(model, ents, chunk):
    vals = []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
    v = torch.cat(vals)
    return float((v > 0).float().mean()), float(v.mean()), int(v.numel())


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS ood (arm TEXT, format TEXT, n INT, acc REAL, metric REAL)")
    con.execute("DELETE FROM ood")
    con.commit()

    od = build(tok)
    T2.LENGTH_MATCH = False          # anchor is the raw (unpadded) held-out set
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    sets = dict(od)
    sets["indist"] = ev["rag"]
    for f, ents in sets.items():
        log_t = max(len(e["ids"]) for e in ents)
        C.log(f"[ood] {f:7s} n={len(ents)} max tokens {log_t}")

    arms = [("base", None, None)]
    arms.append(("ladder3", T2, ("ladder3", 0)))
    arms.append(("lora", T, ("lora", 0)))

    for name, mod, spec in arms:
        teardown = None
        if mod is T2:
            T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
            T2.NGATE = (T2.GATE1 - T2.GATE0) * 16
            obj, params, teardown = T2.build_arm(model, *spec)
            C.log(f"[ood] {name} params {sum(p.numel() for p in params):,}")
        elif mod is T:
            obj, params, teardown = T.build_arm(model, *spec)
            C.log(f"[ood] {name} params {sum(p.numel() for p in params):,}")
        for f, ents in sets.items():
            chunk = 2 if f == "long" else 12
            acc, metric, nn = score(model, ents, chunk)
            con.execute("INSERT INTO ood VALUES (?,?,?,?,?)", (name, f, nn, acc, metric))
            C.log(f"[ood] {name:8s} {f:7s} acc {acc:.3f} metric {metric:+.3f} n={nn}")
        if teardown is not None:
            teardown()
    con.commit()
    C.log("[ood] done")


if __name__ == "__main__":
    main()
