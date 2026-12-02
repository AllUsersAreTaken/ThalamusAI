"""Part 41: does avoiding the keep-out heads cut collateral on a real edit?

Parts 39-40 measured a keep-out property on perplexity alone: the axis 0/1/3
poles cost 1.5-4.5 nats more than layer-matched heads, axis 2's do not. That is
an atlas statement until it changes the price of an edit someone would actually
run.

`cx_surgft.py` is that edit: 8 heads' o_proj slices trained on 150 RAG memos,
scored on 150 held-out memos (EM + gap accuracy), on 12 behaviour families and
on wiki perplexity, every arm with the same parameter count, lr, batch and steps.
This harness runs the same trainer with three head-selection policies:

  keepout   8 heads from layers 19-27, EXCLUDING all 144 heads of the axis
            0/1/3 poles (six poles x 24), 3 draws
  layer     the same 8 layers as the matched keepout draw, any head in them
            (keep-out heads allowed), 3 draws  -- the control
  keepin    8 heads drawn FROM the 144 keep-out heads, 1 draw -- the positive
            prediction that editing them is expensive

Nothing in cx_surgft.py is modified; its Edit, trainer and evaluators are
imported, so the arm definition is identical apart from which heads move.

python harness/cx_keepout.py --stage heads
python harness/cx_keepout.py --smoke
python harness/cx_keepout.py --arms keepout,layer,keepin --draws 3
python harness/cx_keepout.py --stage report
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
import cx_surgft as S

KEEP_AXES = ((0, "neg"), (0, "pos"), (1, "neg"), (1, "pos"), (3, "neg"), (3, "pos"))
BAND = (19, 27)
NHEAD = 8
TASK = "override"
POLICY_SEED = {"keepout": 7000, "layer": 7500, "keepin": 6000}


def keepout_set(con):
    s = set()
    for ax, pol in KEEP_AXES:
        tab = "spec_pole3" if ax == 3 else "spec_pole"
        s |= {(int(l), int(h)) for l, h in con.execute(
            f"select layer,head from {tab} where axis=? and pole=? order by load limit 24",
            (ax, pol))}
    return s


def layers_for(draw):
    """The 8 layers both the keepout and layer arms use for this draw."""
    return random.Random(9000 + draw).sample(range(BAND[0], BAND[1] + 1), NHEAD)


def heads_for(con, arm, draw):
    ko = keepout_set(con)
    if arm == "keepin":
        return random.Random(POLICY_SEED["keepin"] + draw).sample(sorted(ko), NHEAD)
    rng = random.Random(POLICY_SEED[arm] + draw)
    out = []
    for l in layers_for(draw):
        pool = [(l, h) for h in range(C.H) if not (arm == "keepout" and (l, h) in ko)]
        out.append(rng.choice(pool))
    return out


def run_arm(model, tok, con, arm, draw, train, held, em=True):
    heads = heads_for(con, arm, draw)
    t0 = time.time()
    torch.manual_seed(0)
    edits = [S.Edit(l, "o", h, "in") for l, h in heads]
    for e in edits:
        e.attach(model)
    params = [e.p for e in edits]
    C.log(f"[ko/{arm}{draw}] heads " + ", ".join(f"L{l}H{h}" for l, h in heads))
    opt = torch.optim.AdamW(params, lr=S.LR, weight_decay=0.0)
    model.train()
    nsteps = 0
    losses = []
    for ep in range(S.EPOCHS):
        order = list(range(len(train)))
        random.Random(ep).shuffle(order)
        ep_loss = []
        for i in range(0, len(order), S.BATCH):
            idx = order[i:i + S.BATCH]
            if len(idx) < 2:
                continue
            ep_loss.append(S.ce_batch(model, [train[j] for j in idx], opt))
            nsteps += 1
        losses += ep_loss
        C.log(f"[ko/{arm}{draw}] epoch {ep} loss {sum(ep_loss)/max(len(ep_loss),1):.3f} "
              f"({time.time()-t0:.0f}s)")
    model.eval()
    held_em = S.em_eval(model, tok, held)[0] if em else float("nan")
    gaps = S.gap_eval(model, held)
    fams = S.family_eval(model, con, tok)
    ppl = S.ppl_eval(model, tok)
    nparam = sum(p.numel() for p in params)
    for e in edits:
        e.detach()
    del opt, params
    torch.cuda.empty_cache()
    C.log(f"[ko/{arm}{draw}] EM {held_em:.3f} gap_acc {float((gaps>0).float().mean()):.3f} "
          f"gap {float(gaps.mean()):+.2f} ppl {ppl:.4f} | {time.time()-t0:.0f}s")
    con.execute("INSERT INTO keepout_arms VALUES (?,?,?,?,?,?,?,?,?,?)",
                (TASK, arm, draw, len(heads), nparam,
                 nsteps, held_em, float((gaps > 0).float().mean()), float(gaps.mean()), ppl))
    con.execute("DELETE FROM keepout_heads WHERE task=? AND arm=? AND draw=?", (TASK, arm, draw))
    con.executemany("INSERT INTO keepout_heads VALUES (?,?,?,?,?)",
                    [(TASK, arm, draw, l, h) for l, h in heads])
    con.execute("DELETE FROM keepout_fam WHERE task=? AND arm=? AND draw=?", (TASK, arm, draw))
    con.executemany("INSERT INTO keepout_fam VALUES (?,?,?,?,?)",
                    [(TASK, arm, draw, f, v[0]) for f, v in fams.items()])
    con.commit()
    C.log(f"[ko/{arm}{draw}] families " + " ".join(f"{f}:{v[0]:+.2f}" for f, v in fams.items()))
    return held_em, ppl


def main():
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS keepout_arms (task TEXT, arm TEXT, draw INT, "
                "nheads INT, nparam INT, steps INT, em REAL, gap_acc REAL, gap REAL, ppl REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS keepout_heads (task TEXT, arm TEXT, draw INT, "
                "layer INT, head INT)")
    con.execute("CREATE TABLE IF NOT EXISTS keepout_fam (task TEXT, arm TEXT, draw INT, "
                "family TEXT, metric REAL)")
    con.execute("CREATE TABLE IF NOT EXISTS keepout_base (task TEXT, em REAL, gap_acc REAL, "
                "gap REAL, ppl REAL)")
    con.commit()

    if C.next_arg("--stage") == "heads":
        ko = keepout_set(con)
        C.log(f"[ko] keep-out {len(ko)} heads")
        for arm in ("keepout", "layer", "keepin"):
            for d in range(1, 4):
                C.log(f"[ko] {arm}{d}: " + ", ".join(f"L{l}H{h}" for l, h in heads_for(con, arm, d)))
        return

    if C.next_arg("--stage") == "report":
        report(con)
        return

    smoke = C.next_arg("--smoke") is not None
    global TASK
    TASK = "override_smoke" if smoke else "override"
    arms = (C.next_arg("--arms") or "keepout,layer,keepin").split(",")
    draws = int(C.next_arg("--draws") or 3)
    em = C.next_arg("--no-em") is None
    tok, model = C.load_model()
    train, held = S.rag_split(tok, n=150 if not smoke else 40, seed=1234)
    if smoke:
        train, held = train[:16], held[:6]
    C.log(f"[ko] train {len(train)} held {len(held)} arms {arms} draws {draws} em {em}")

    if con.execute("select count(*) from keepout_base where task=?", (TASK,)).fetchone()[0] == 0:
        em0 = S.em_eval(model, tok, held)[0] if em else float("nan")
        g0 = S.gap_eval(model, held)
        p0 = S.ppl_eval(model, tok)
        C.log(f"[ko/base] EM {em0:.3f} gap_acc {float((g0>0).float().mean()):.3f} "
              f"gap {float(g0.mean()):+.2f} ppl {p0:.4f}")
        con.execute("INSERT INTO keepout_base VALUES (?,?,?,?,?)",
                    (TASK, em0, float((g0 > 0).float().mean()), float(g0.mean()), p0))
        con.commit()
    for arm in arms:
        for d in range(1, draws + 1):
            run_arm(model, tok, con, arm, d, train, held, em=em)
    report(con)


def report(con):
    b = con.execute("select em,gap_acc,ppl from keepout_base where task=?", (TASK,)).fetchone()
    C.log(f"[rep] base EM {b[0]:.3f} gap_acc {b[1]:.3f} ppl {b[2]:.4f}")
    for arm, draw, npar, steps, em, ga, gap, ppl in con.execute(
            "select arm,draw,nparam,steps,em,gap_acc,gap,ppl from keepout_arms "
            "where task=? order by arm,draw", (TASK,)):
        C.log(f"[rep] {arm:8s} d{draw}: EM {em:.3f} gap_acc {ga:.3f} gap {gap:+.2f} "
              f"ppl {ppl:.4f} ({100*(ppl/b[2]-1):+.2f}% vs base) params {npar:,} steps {steps}")
    for arm in ("keepout", "layer", "keepin"):
        rs = [r for r in con.execute(
            "select em,gap_acc,ppl from keepout_arms where task=? and arm=? order by draw",
            (TASK, arm))]
        if not rs:
            continue
        C.log(f"[rep] {arm:8s} mean over {len(rs)}: EM {sum(r[0] for r in rs)/len(rs):.3f} "
              f"gap_acc {sum(r[1] for r in rs)/len(rs):.3f} "
              f"ppl {sum(r[2] for r in rs)/len(rs):.4f}")


if __name__ == "__main__":
    main()
