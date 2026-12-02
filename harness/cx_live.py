"""Part 19b: live token-by-token gating during greedy decoding.

Every earlier eval was teacher forced: the model scored an answer that was
already in its input.  This script runs the router *inside* the decode loop, so
g(x) is recomputed from the token the model actually produced, and asks the two
questions teacher forcing cannot:

  trajectory   what does the gate do while the model writes?
  collapse     does live gating change what comes out -- answer prefix, entropy,
               repetition, degenerate token runs?

Protocol: greedy, no sampling, max_new tokens from the same eval prompts as
cx_real (rows 200-299, never trained on).  Per step it records the mean |log g|
over all gated heads, the per-band means, the named Part 7/18 loci (L24H1, L25H5,
L26H0, L27H15) and, for the switch arm, beta.  For `switch` the prompt-level
decision is taken once and frozen for the decode, which is the whole point of the
2-way switch.

  base     frozen checkpoint, no hooks
  mid      L10-L17 gain router (Part 17)
  late     L20-L27 gain router (Part 18)
  full     L10-L27 gain router (Part 18, the compounding arm)
  switch   exclusive mid/late per prompt (Part 19)

Gate modes (Part 19c, zero retraining).  --gate-mode live is the Part 19 run;
first gates the prompt and the first generated token, then sets g = 1.0 for every
later token, so the model after token 0 is exactly the frozen checkpoint.  If a
loop-rich arm stops looping under `first`, the loops were produced by gain
feedback on self-generated tokens rather than by the weights themselves.  off is
the identity control (g = 1.0 everywhere): it must reproduce the base model
token for token, which is what makes the two claims checkable.

Caveat on "thinking": this is the *base* Qwen3-0.6B checkpoint, not the
Instruct model.  It was not trained to emit  thinking blocks; --template only
wraps the prompt in the chat template so the model gets the chance.  Whatever it
actually emits is reported as emitted, not as reasoning.

python harness/cx_live.py --arm late --task gsm --n 20
"""

from __future__ import annotations

import json
import sqlite3
import time

import torch

import cx_common as C
import cx_real as R

NAMED = (("L24H1", 24, 1), ("L25H5", 25, 5), ("L26H0", 26, 0), ("L27H15", 27, 15))
MAXNEW = 16


def gidx(arm, l, h):
    if arm == "mid":
        return (l - 10) * 16 + h if 10 <= l < 18 else None
    if arm == "late":
        return (l - 20) * 16 + h if 20 <= l < 28 else None
    if arm == "full":
        return (l - 10) * 16 + h if 10 <= l < 28 else None
    if arm == "switch":
        if 10 <= l < 18:
            return (l - 10) * 16 + h
        if 20 <= l < 28:
            return 128 + (l - 20) * 16 + h
    return None


def norm(s):
    return " ".join(s.lower().split())


def collapse(ids):
    """Repeat share of 4-grams, whether any 3-gram occurs 3+ times, longest run."""
    if len(ids) < 4:
        return 0.0, 0.0, float(len(ids))
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    rep = 1.0 - len(set(grams)) / len(grams)
    tri = {}
    for i in range(len(ids) - 2):
        t = tuple(ids[i:i + 3])
        tri[t] = tri.get(t, 0) + 1
    loop = float(max(tri.values()) >= 3)
    run = best = 1
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return rep, loop, float(best)


@torch.no_grad()
def run_item(model, tok, obj, arm, it, max_new, verbose=False, gate_mode="live",
             mask_last=0):
    ids = torch.tensor([it["ids"]], device="cuda")
    if arm == "switch":
        obj.freeze_from(model, ids)
    if obj is not None:
        obj.enabled = gate_mode != "off"
        obj.mask = None
    past = None
    cur = ids
    gen, steps, prompt = [], [], {}
    for step in range(max_new):
        inp = cur if past is None else cur[:, -1:]
        if step == 0 and mask_last and obj is not None:
            m = torch.zeros((1, inp.shape[1]), device="cuda")
            m[0, max(0, inp.shape[1] - mask_last):] = 1.0
            obj.mask = m
        out = model(input_ids=inp, use_cache=True, past_key_values=past)
        past = out.past_key_values
        if step == 0 and obj is not None and obj.a is not None:
            ap = obj.a[0]
            prompt = {"absg": float(ap.abs().mean()),
                      "beta": float(obj.beta[0].mean()) if arm == "switch" else None}
        lg = out.logits[0, -1].float()
        p = torch.softmax(lg, -1)
        ent = float(-(p * torch.log(p + 1e-12)).sum())
        nxt = int(lg.argmax())
        rec = {"t": step, "ent": ent}
        if obj is not None and obj.a is not None:
            a = obj.a[0, -1]
            rec["absg"] = float(a.abs().mean())
            rec["mid"] = float(a[:128].abs().mean()) if arm in ("mid", "switch") else None
            rec["late"] = float(a[-128:].abs().mean()) if arm in ("late", "switch") else None
            rec["beta"] = float(obj.beta[0, -1]) if arm == "switch" else None
            rec["heads"] = {}
            for name, l, h in NAMED:
                j = gidx(arm, l, h)
                if j is not None:
                    rec["heads"][name] = float(a[j])
        steps.append(rec)
        gen.append(nxt)
        cur = torch.tensor([[nxt]], device="cuda")
        if step == 0 and gate_mode == "first" and obj is not None:
            obj.enabled = False
            obj.mask = None
        if nxt == C.EOS:
            break
    text = tok.decode(gen, skip_special_tokens=True)
    gold = it["ans_ids"]
    prefix = len(gen) >= len(gold) and gen[:len(gold)] == gold
    rep, loop, run = collapse(gen)
    res = dict(task=it["task"], n=len(gen), text=text, gen=list(gen), prefix=int(prefix),
               contain=int(norm(tok.decode(gold, skip_special_tokens=True)) in norm(text)),
               ent=sum(s["ent"] for s in steps[:6]) / min(6, len(steps)),
               rep4=rep, loop=loop, run=run,
               absg0=steps[0].get("absg", 0.0),
               absg=sum(s.get("absg", 0.0) for s in steps) / len(steps),
               beta=sum(s["beta"] for s in steps if s.get("beta") is not None) / max(
                   1, sum(1 for s in steps if s.get("beta") is not None)),
               eos=int(gen[-1] == C.EOS), prompt=prompt, steps=steps)
    if verbose:
        pre = (f" | prompt mean|a| {prompt['absg']:.4f}" if prompt else "")
        C.log(f"[live] {arm:6s} gold {tok.decode(gold)!r} gen {text!r}{pre}")
        for s in steps[:8]:
            extra = (f" beta {s['beta']:.2f}" if s.get("beta") is not None else "")
            C.log(f"[live]   t{s['t']:02d} ent {s['ent']:.2f} mean|a| {s.get('absg', 0):.4f}{extra}")
    return res


def main():
    tok, model = C.load_model()
    arm = C.next_arg("--arm") or "late"
    task = C.next_arg("--task") or "gsm"
    seed = int(C.next_arg("--seed") or 0)
    n = int(C.next_arg("--n") or 20)
    max_new = int(C.next_arg("--max-new") or MAXNEW)
    gate_mode = C.next_arg("--gate-mode") or "live"
    assert gate_mode in ("live", "first", "off"), gate_mode
    mask_last = int(C.next_arg("--mask-last") or 0)
    tmpl = C.next_arg("--template") is not None
    d = R.build(tok)
    ents = d[task][1]
    if tmpl:
        for e in ents:
            txt = tok.apply_chat_template([{"role": "user", "content": e["prompt"]}],
                                          tokenize=False, add_generation_prompt=True)
            e["ids"] = tok.encode(txt, add_special_tokens=False)[-512:]
    ents = ents[:n]

    obj = params = teardown = None
    if arm != "base":
        obj, params, teardown = R.build_arm(model, arm, seed)
        obj.eval()
    model.eval()
    t0 = time.time()
    rows = [run_item(model, tok, obj, arm, it, max_new, verbose=(i == 0), gate_mode=gate_mode,
                     mask_last=mask_last)
            for i, it in enumerate(ents)]
    if teardown:
        teardown()
    agg = {k: sum(r[k] for r in rows) / len(rows) for k in
           ("prefix", "contain", "ent", "rep4", "loop", "run", "absg", "beta", "eos")}
    agg["p_absg"] = sum(r["prompt"].get("absg", 0.0) for r in rows) / len(rows)
    agg["absg0"] = sum(r["absg0"] for r in rows) / len(rows)
    C.log(f"[live] {arm}/{seed} {task}{' tmpl' if tmpl else ''} gate {gate_mode} n={len(rows)} "
          f"prefix {agg['prefix']:.3f} contain {agg['contain']:.3f} | ent {agg['ent']:.2f} "
          f"rep4 {agg['rep4']:.3f} loop {agg['loop']:.3f} maxrun {agg['run']:.1f} eos {agg['eos']:.3f} "
          f"| mean|a| prompt {agg['p_absg']:.3f} decode {agg['absg']:.3f}"
          + (f" beta {agg['beta']:.2f}" if arm == "switch" else "")
          + f" | {time.time()-t0:.0f}s")
    suffix = "" if gate_mode == "live" else f"_gate{gate_mode}"
    if mask_last:
        suffix += f"_m{mask_last}"
    out = C.ROOT / "logs" / f"cx_live_{arm}_{task}_s{seed}{'_tmpl' if tmpl else ''}{suffix}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"arm": arm, "seed": seed, "task": task, "n": len(rows),
                               "template": tmpl, "gate": gate_mode, "agg": agg, "rows": rows}, indent=1))
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS live_gate (gate TEXT, arm TEXT, seed INT, task TEXT, "
                "template INT, n INT, prefix REAL, contain REAL, loop REAL, maxrun REAL, rep4 REAL, "
                "absg0 REAL, absg REAL, eos REAL)")
    con.execute("DELETE FROM live_gate WHERE gate=? AND arm=? AND seed=? AND task=? AND template=?",
                (gate_mode, arm, seed, task, int(tmpl)))
    con.execute("INSERT INTO live_gate VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (gate_mode, arm, seed, task, int(tmpl), len(rows), agg["prefix"], agg["contain"],
                 agg["loop"], agg["run"], agg["rep4"], agg["absg0"], agg["absg"], agg["eos"]))
    con.commit()
    C.log(f"[live] -> {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
