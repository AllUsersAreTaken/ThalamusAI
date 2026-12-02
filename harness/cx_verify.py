"""Minimal-pair arithmetic verification on frozen Qwen3-0.6B.

Part 23 found that looping L10-L17 onto itself cannot help.  The Validation Gap
(EMNLP 2025, arXiv:2502.11771) suggests why: in small LLMs the arithmetic is
finished in the higher layers while the error check is driven by consistency
heads in the lower-to-middle layers, so a middle-band loop feeds the checker
nothing it did not already have.  Their fix is the opposite direction of write --
late-layer state back into the earlier residual stream.

This harness runs the three questions that come before any training, on this
model, with no weights touched:

  1. Is there a gap at all?  A balanced minimal-pair probe: "a + b = c" with c
     either exact or off by 1-9, then "Is this correct? Answer:" and the yes/no
     read at the next token.  If base accuracy is at chance there is nothing to
     interpret, and the run is void.
  2. Where does the check become decodable?  Logit lens on the yes/no margin at
     every layer.  Decodable early => the check is upstream of computation,
     which is the premise.  Decodable only at the last layers => the premise
     does not hold for 0.6B and backward injection has nothing to repair.
  3. Does a backward write move it?  Replace/blend the last-position hidden
     state entering layer dst with the *clean* state from layer src, sweep
     src x dst x gamma, and control with a norm-matched random vector.

The patch is last-position only, so the prompt encoding is untouched and the
intervention is exactly "the checker sees a later state than it otherwise would".
gamma = 0 is the identity and is asserted bit-exact, as in Part 23.

  python harness/cx_verify.py --smoke
  python harness/cx_verify.py --n 200
  python harness/cx_verify.py --n 200 --src 20,27 --dst 10,14 --gamma 0.5,1
"""

from __future__ import annotations

import json
import random
import sqlite3
import time

import torch

import cx_common as C

NL = 28  # decoder layers in Qwen3-0.6B


def _fwd(model, ids, cap=(), dst=None, new_last=None):
    """Frozen forward.  If new_last is given, replace hidden[:, -1:] entering layer dst."""
    layers = model.model.layers
    hs, handles = {}, []
    if new_last is not None:
        target = layers[dst] if dst < NL else model.model.norm

        def pre(mod, args, kwargs):
            a = list(args)
            h = a[0] if a else kwargs["hidden_states"]
            h2 = torch.cat([h[:, :-1, :], new_last.to(h.dtype)], dim=1)
            if a:
                a[0] = h2
            else:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = h2
            return tuple(a), kwargs

        handles.append(target.register_forward_pre_hook(pre, with_kwargs=True))
    for i in sorted(set(cap)):
        def hook(mod, args, kwargs, out, i=i):
            hs[i] = out[0] if isinstance(out, tuple) else out
            return None

        handles.append(layers[i].register_forward_hook(hook, with_kwargs=True))
    try:
        out = model(input_ids=ids, attention_mask=None, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return out.logits.float(), hs


# In-context format demonstration.  Without it the 0.6B model answers "No" to
# everything (base 0.500, true 0.300 / false 0.700, no layer decodes the answer),
# so the probe measures nothing.  Exemplar numbers differ from the probe's.
SHOTS = [(3, 5, 8, True), (7, 6, 12, False), (9, 4, 13, True), (8, 8, 17, False)]


def _prefix(tok, shots):
    if shots <= 0:
        return []
    parts = [f"{a} + {b} = {c}\nIs this correct? Answer: {'Yes' if ok else 'No'}\n\n"
             for a, b, c, ok in SHOTS[:shots]]
    return tok.encode("".join(parts), add_special_tokens=False)


def build_pairs(tok, n=200, seed=0, shots=4, digits=2):
    """Balanced true/false arithmetic statements, minimal pairs (off by 1-9)."""
    yes_ids = tok.encode(" Yes", add_special_tokens=False)
    no_ids = tok.encode(" No", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise SystemExit(f"need single-token yes/no, got {yes_ids} {no_ids}")
    yes, no = yes_ids[0], no_ids[0]
    pre = _prefix(tok, shots)
    g = random.Random(seed)
    items = []
    lo, hi = (1, 9) if digits == 1 else (10, 99)
    for i in range(n):
        a, b = g.randint(lo, hi), g.randint(lo, hi)
        s = a + b
        wrong = i % 2 == 1
        c = s
        if wrong:
            m = 3 if digits == 1 else 9
            opts = [d for d in range(-m, m + 1) if d and s + d >= 1]
            c = s + g.choice(opts)
        text = f"{a} + {b} = {c}\nIs this correct? Answer:"
        items.append(dict(ids=pre + tok.encode(text, add_special_tokens=False),
                          gold=no if wrong else yes,
                          wrong=int(wrong), a=a, b=b, c=c, s=s, text=text))
    return items, yes, no


def _mcnemar(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


@torch.no_grad()
def run_all(model, items, yes, no, srcs, dsts, gammas):
    lens = {l: [] for l in range(NL)}
    base, rows, exact = [], [], []
    t0 = time.time()
    for it in items:
        ids = torch.tensor([it["ids"]], device="cuda")
        lg, hs = _fwd(model, ids, cap=tuple(range(NL)))
        m_final = float(lg[0, -1, yes] - lg[0, -1, no])
        pred = yes if m_final > 0 else no
        base.append(dict(ok=int(pred == it["gold"]), wrong=it["wrong"], margin=m_final))

        # logit lens: does the yes/no decision exist at layer l already?
        for l in range(NL):
            h = model.model.norm(hs[l][:, -1:, :])
            lgl = model.lm_head(h)
            lens[l].append(float(lgl[0, 0, yes] - lgl[0, 0, no]))

        rows.append(dict(it=it, hs=hs, lg=lg))

    n = len(items)
    out = dict(n=n, base=base, lens={l: v for l, v in lens.items()})
    C.log(f"[verify] n={n} base acc {sum(b['ok'] for b in base) / n:.3f} "
          f"| true-stmt acc {sum(b['ok'] for b in base if not b['wrong']) / max(1, sum(1 for b in base if not b['wrong'])):.3f} "
          f"| false-stmt acc {sum(b['ok'] for b in base if b['wrong']) / max(1, sum(1 for b in base if b['wrong'])):.3f} "
          f"| mean margin {sum(b['margin'] for b in base) / n:+.3f} ({time.time() - t0:.0f}s)")

    # where is the decision?  accuracy of argmax margin per layer
    C.log("[verify] logit lens (yes/no margin, argmax accuracy):")
    for l in range(NL):
        v = lens[l]
        ok = sum(1 for x, it in zip(v, items) if (yes if x > 0 else no) == it["gold"])
        C.log(f"[verify]   L{l:02d} acc {ok / n:.3f} margin {sum(v) / n:+7.3f}")

    # backward write sweep
    patch = []
    for src in srcs:
        for dst in dsts:
            for gam in gammas:
                patch.append(dict(key=f"L{src}->L{dst}@{gam:g}", src=src, dst=dst, gamma=gam,
                                  kind="back"))
    for dst in dsts:
        patch.append(dict(key=f"rand->L{dst}", src=srcs[-1], dst=dst, gamma=1.0, kind="rand"))
    patch.append(dict(key="identity", src=srcs[-1], dst=dsts[0], gamma=0.0, kind="back"))

    res = []
    for cfg in patch:
        accs, gains, reln = [], [], []
        for r in rows:
            it, hs = r["it"], r["hs"]
            last = hs[cfg["dst"] - 1][:, -1:, :]
            srcv = hs[cfg["src"]][:, -1:, :]
            if cfg["kind"] == "rand":
                g = torch.Generator(device="cpu").manual_seed(4242)
                v = torch.randn(srcv.shape, generator=g).to(srcv.device)
                v = v * ((srcv - last).norm() / v.norm().clamp_min(1e-12))
                new = last + v
            else:
                new = last + cfg["gamma"] * (srcv - last)
            reln.append(float((new - last).norm() / last.norm().clamp_min(1e-12)))
            ids = torch.tensor([it["ids"]], device="cuda")
            lg, _ = _fwd(model, ids, dst=cfg["dst"], new_last=new,
                         cap=((cfg["dst"] - 1,) if cfg["gamma"] else ()))
            m = float(lg[0, -1, yes] - lg[0, -1, no])
            pred = yes if m > 0 else no
            accs.append(int(pred == it["gold"]))
            gains.append(m)
            if cfg["gamma"] == 0.0:
                exact.append(float((lg - r["lg"]).abs().max()))
        b = sum(1 for x, y in zip(base, accs) if not x["ok"] and y)
        c_ = sum(1 for x, y in zip(base, accs) if x["ok"] and not y)
        acc = sum(accs) / n
        tr = sum(1 for x, y in zip(base, accs) if not x["wrong"] and y) / max(1, sum(1 for x in base if not x["wrong"]))
        fa = sum(1 for x, y in zip(base, accs) if x["wrong"] and y) / max(1, sum(1 for x in base if x["wrong"]))
        opts = [dict(task=it["text"][:40], arm=cfg["key"], n=n, acc=acc, acc_true=tr, acc_false=fa,
                     margin=sum(gains) / n, reln=sum(reln) / n, bp=b, bn=c_, p=_mcnemar(b, c_))
                for it in items[:0]]
        out.setdefault("rows", []).extend(opts)
        C.log(f"[verify] {cfg['key']:16s} acc {acc:.3f} (+{b} -{c_} p {_mcnemar(b, c_):.2f}) "
              f"true {tr:.3f} false {fa:.3f} margin {sum(gains) / n:+7.3f} "
              f"rel|d| {sum(reln) / n:.3f}")

    if exact:
        C.log(f"[verify] identity gamma=0 (must be 0): max|dlogit| {max(exact):.3e}")
    out["exact_max"] = max(exact) if exact else None
    out["base_acc"] = sum(b["ok"] for b in base) / n
    return out


@torch.no_grad()
def add_probe(model, tok, items, n=100):
    """Sanity confound: can this model add the operands at all?  Free generation."""
    ok = 0
    for it in items[:n]:
        a, b, s = it["a"], it["b"], it["s"]
        cur = torch.tensor([tok.encode(f"{a} + {b} =", add_special_tokens=False)],
                           device="cuda")
        gen = []
        for _ in range(3):
            lg, _ = _fwd(model, cur)
            nx = int(lg[0, -1].argmax())
            gen.append(nx)
            cur = torch.cat([cur, torch.tensor([[nx]], device="cuda")], 1)
        txt = tok.decode(gen, skip_special_tokens=True).strip()
        ok += int(txt.startswith(str(s)))
    return ok / min(n, len(items))


def main():
    tok, model = C.load_model()
    n = int(C.next_arg("--n") or 200)
    if C.next_arg("--smoke") is not None:
        n = 20
    srcs = [int(x) for x in (C.next_arg("--src") or "20,27").split(",")]
    dsts = [int(x) for x in (C.next_arg("--dst") or "10,14").split(",")]
    gammas = [float(x) for x in (C.next_arg("--gamma") or "0.5,1").split(",")]
    shots = int(C.next_arg("--shots") if C.next_arg("--shots") not in (None, "") else 4)
    digits = int(C.next_arg("--digits") or 2)
    nopatch = C.next_arg("--no-patch") is not None
    if nopatch:
        srcs = [27]
        dsts = [10]
        gammas = []
    items, yes, no = build_pairs(tok, n=n, shots=shots, digits=digits)
    model.eval()
    if C.next_arg("--addprobe") is not None:
        acc = add_probe(model, tok, items, n=n)
        C.log(f"[verify] addprobe digits={digits} n={n} free-gen acc {acc:.3f}")
        return
    C.log(f"[verify] yes={yes} no={no} n={n} shots={shots} digits={digits} "
          f"src={srcs} dst={dsts} gamma={gammas}")
    out = run_all(model, items, yes, no, srcs, dsts, gammas)
    out["yes"], out["no"] = yes, no
    out.pop("rows", None)
    tag = f"n{n}_s{shots}_d{digits}" + ("_np" if nopatch else "") \
        + ("_smoke" if C.next_arg("--smoke") is not None else "")
    p = C.ROOT / "logs" / f"cx_verify_{tag}.json"
    p.write_text(json.dumps(out, indent=1))
    C.log(f"[verify] -> {p.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
