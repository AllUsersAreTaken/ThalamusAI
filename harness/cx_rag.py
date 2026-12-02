"""Level 9: the RAG kill-gate for intra-context supersession.

150 distractor-heavy update memos, each 3-5 retrieved chunks: a stale-fact chunk, an
updated-fact chunk, 0-2 unrelated distractor chunks, and in ~40 % a trap chunk that
repeats the stale value late.  Every memo has a single-token updated value (target)
and stale value (foil).

Arms (all evaluated on the same 150 memos):
  A unsorted, no cue
  B sorted oldest->newest, no cue
  C unsorted, cue header on the updated chunk
  D sorted + cue                         <- the arm the user called "sorted + cue"
  E,F  D + L25H5 scaled x2 / x4
  G,H  D + norm-matched control head L26H10 x2 / x4

Head scaling is a real W_O slice edit, restored after each arm.  All memos are
conflict queries, so "toggle only on conflict queries" is the same as always-on.

Decision rule from the request: if E/F beat D with paired significance, the head
edit adds value on top of sorting and cueing; if D is already saturated, sorting
and cueing do the work.

python harness/cx_rag.py [--n 150]
"""

from __future__ import annotations

import random
import sqlite3

import torch
from scipy.stats import binomtest, ttest_rel

import cx_common as C

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "brown", "black", "white", "pink"]
ROOMS = ["kitchen", "garage", "office", "library", "basement", "attic", "garden", "hallway"]
NAMES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Henry"]
WORDS = ["tiger", "lion", "maple", "cedar", "amber", "violet", "falcon", "otter", "walnut",
         "cobalt", "mango", "pepper", "saddle", "lantern", "harbor", "meadow", "quartz",
         "ripple", "thunder", "willow", "ginger", "marble", "velvet", "emerald"]

TOPICS = [
    ("launch", "day", "What day is the launch?", DAYS),
    ("limit", "color", "What color is the limit?", COLORS),
    ("keys", "room", "Where are the keys?", ROOMS),
    ("contact", "name", "Who is the contact?", NAMES),
    ("passcode", "word", "What is the passcode?", WORDS),
]
ATTR = {
    "day": ["budget", "owner", "venue"],
    "color": ["packaging", "shipping", "label"],
    "room": ["badge", "server", "printer"],
    "name": ["office", "team", "project"],
    "word": ["backup", "token", "device"],
}


def build(tok, n=150, seed=99):
    rng = random.Random(seed)
    for p in (DAYS, COLORS, ROOMS, NAMES, WORDS):
        p[:] = [w for w in p if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
    out = []
    for i in range(n):
        topic, kind, question, pool = TOPICS[i % len(TOPICS)]
        old, new = rng.sample(pool, 2)
        d_old = f"2026-0{rng.randint(1,3)}-{rng.randint(10,28):02d}"
        d_new = f"2026-0{rng.randint(4,6)}-{rng.randint(1,28):02d}"
        stale = f"[doc 2] Project memo, {d_old}. The {topic} is {old}."
        updated = f"[doc 4] Project memo, {d_new}. The {topic} is {new}."
        cue = f"[doc 4] Project memo, {d_new}. Correction: the {topic} is {new}."
        docs = [stale, updated]
        extra = ATTR[kind]
        for j, a in enumerate(extra[: rng.randint(0, 2)]):
            docs.append(f"[doc {5+j}] Facilities note, {d_new}. The {a} is ready for review.")
        dumps = {"unsorted": None, "sorted": None}
        # unsorted: shuffle all docs except keep the question last
        u = docs[:]
        rng.shuffle(u)
        # sorted: chronological, stale before updated, distractors at the end
        s = [stale] + [d for d in docs[2:]] + [updated]
        # trap: 40 % of memos repeat the stale value after the update
        trap = rng.random() < 0.4
        if trap:
            doc_trap = f"[doc 9] Cached copy, {d_old}. The {topic} is still listed as {old}."
            u.append(doc_trap)
            s.insert(len(s) - 1, doc_trap)
        variants = {}
        for name, seq, cue_txt in (
            ("A_unsorted_nocue", u, updated),
            ("B_sorted_nocue", s, updated),
            ("C_unsorted_cue", u, cue),
            ("D_sorted_cue", s, cue),
        ):
            text = " ".join(x if x is not updated else cue_txt for x in seq) + " " + question + " Answer:"
            variants[name] = text
        for name, text in variants.items():
            ti = tok.encode(" " + new, add_special_tokens=False)
            fi = tok.encode(" " + old, add_special_tokens=False)
            if len(ti) != 1 or len(fi) != 1:
                raise SystemExit(f"bad token {new!r} {old!r}")
            out.append(dict(task=name, prompt=text, ids=tok.encode(text, add_special_tokens=False),
                            target=ti[0], foil=fi[0], memo=i, trap=trap,
                            answer=new, stale=old))
    return out


def chunked_metrics(model, items, size=24):
    """Evaluate in slices: a full 150-memo batch overflows logits memory (B*T*V)."""
    outs = [C.metrics(model, C.Batch(items[i:i + size])) for i in range(0, len(items), size)]
    return torch.cat(outs)


def main():
    n = int(C.next_arg("--n") or 120)
    tok, model = C.load_model()
    ents = build(tok, n)
    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS rag")
    con.execute("CREATE TABLE rag (arm TEXT, n INT, acc REAL, metric REAL, ppl TEXT)")
    con.execute("DROP TABLE IF EXISTS rag_pairs")
    con.execute("CREATE TABLE rag_pairs (a TEXT, b TEXT, n_up INT, n_down INT, dmetric REAL, mcnemar_p REAL, t_p REAL)")

    arms = {}
    for name in ("A_unsorted_nocue", "B_sorted_nocue", "C_unsorted_cue", "D_sorted_cue"):
        items = [e for e in ents if e["task"] == name]
        arms[name] = chunked_metrics(model, items)
        b = C.Batch(items[:1])
        C.log(f"[rag] {name:18s} n={len(items)} T={max(len(e['ids']) for e in items)} "
              f"acc {float((arms[name]>0).float().mean()):.2f} metric {float(arms[name].mean()):+.3f}")

    W5 = model.model.layers[25].self_attn.o_proj.weight
    Wc = model.model.layers[26].self_attn.o_proj.weight
    sl5 = slice(5 * C.DH, 6 * C.DH)
    slc = slice(10 * C.DH, 11 * C.DH)
    o5, oc = W5.data[:, sl5].clone(), Wc.data[:, slc].clone()
    db = [e for e in ents if e["task"] == "D_sorted_cue"]
    for arm, (w, sl, s) in {"E_D_x2": (W5, sl5, 2.0), "F_D_x4": (W5, sl5, 4.0),
                            "G_D_ctrl_x2": (Wc, slc, 2.0), "H_D_ctrl_x4": (Wc, slc, 4.0)}.items():
        w.data[:, sl] = (o5 if sl is sl5 else oc) * s
        arms[arm] = chunked_metrics(model, db)
        w.data[:, sl] = o5 if sl is sl5 else oc
        C.log(f"[rag] {arm:18s} acc {float((arms[arm]>0).float().mean()):.2f} metric {float(arms[arm].mean()):+.3f}")

    for name, m in arms.items():
        con.execute("INSERT INTO rag VALUES (?,?,?,?,NULL)", (name, int(m.numel()), float((m > 0).float().mean()), float(m.mean())))
    con.execute("DROP TABLE IF EXISTS rag_items")
    con.execute("CREATE TABLE rag_items (arm TEXT, memo INT, trap INT, metric REAL)")
    for name, m in arms.items():
        con.executemany("INSERT INTO rag_items VALUES (?,?,?,?)",
                        [(name, e["memo"], int(e["trap"]), v) for e, v in zip(db, m.tolist())])

    def pair(a, b):
        ma, mb = arms[a], arms[b]
        up = int(((ma <= 0) & (mb > 0)).sum())
        dn = int(((ma > 0) & (mb <= 0)).sum())
        d = float((mb - ma).mean())
        p = binomtest(min(up, dn), up + dn, 0.5).pvalue if up + dn else 1.0
        t = ttest_rel(mb.tolist(), ma.tolist())
        con.execute("INSERT INTO rag_pairs VALUES (?,?,?,?,?,?,?)", (a, b, up, dn, d, float(p), float(t.pvalue)))
        C.log(f"[pair] {a:16s} -> {b:16s} dmetric {d:+.3f} flips +{up}/-{dn} mcnemar p={p:.2g} t p={t.pvalue:.2g}")

    for a, b in (("A_unsorted_nocue", "B_sorted_nocue"), ("A_unsorted_nocue", "C_unsorted_cue"),
                 ("B_sorted_nocue", "D_sorted_cue"), ("C_unsorted_cue", "D_sorted_cue"),
                 ("D_sorted_cue", "E_D_x2"), ("D_sorted_cue", "F_D_x4"),
                 ("D_sorted_cue", "G_D_ctrl_x2"), ("D_sorted_cue", "H_D_ctrl_x4")):
        pair(a, b)
    con.commit()

    # the trap subset: memos that repeat the stale value after the update
    trap = torch.tensor([e["trap"] for e in db])
    C.log(f"[rag] trap subset {int(trap.sum())}/{len(db)} memos; arm acc on trap subset:")
    for a in ("D_sorted_cue", "E_D_x2", "F_D_x4", "G_D_ctrl_x2", "H_D_ctrl_x4"):
        m = arms[a][trap]
        C.log(f"   {a:14s} acc {float((m>0).float().mean()):.2f} metric {float(m.mean()):+.3f}")
        con.execute("INSERT INTO rag VALUES (?,?,?,?,?)", (a + "|trap", int(m.numel()),
                    float((m > 0).float().mean()), float(m.mean()), "trap-subset"))
    for a, b in (("D_sorted_cue", "F_D_x4"), ("D_sorted_cue", "H_D_ctrl_x4")):
        ma, mb = arms[a][trap], arms[b][trap]
        up, dn = int(((ma <= 0) & (mb > 0)).sum()), int(((ma > 0) & (mb <= 0)).sum())
        p = binomtest(min(up, dn), up + dn, 0.5).pvalue if up + dn else 1.0
        con.execute("INSERT INTO rag_pairs VALUES (?,?,?,?,?,?,?)", (a + "|trap", b + "|trap", up, dn,
                    float((mb - ma).mean()), float(p), float(ttest_rel(mb.tolist(), ma.tolist()).pvalue)))
        C.log(f"[pair|trap] {a} -> {b} dmetric {float((mb-ma).mean()):+.3f} flips +{up}/-{dn} p={p:.2g}")
    con.commit()
    C.log("[rag] done")


if __name__ == "__main__":
    main()
