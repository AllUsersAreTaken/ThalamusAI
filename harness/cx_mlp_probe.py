"""Paper-2 feasibility probe: the MLP half of the block, measured, not assumed.

Parts 13-22 trained only attention-side control surfaces (head scalars applied
in `o_proj`). Every claim about the other half -- 86,016 SwiGLU neurons -- has
been an architectural assertion, including the one that matters for the
serving demo: that a query-only MLP intervention is prefix-KV-safe. This script
converts that into a measurement and does the arithmetic that decides whether
the follow-on is affordable.

Three things, no training:

  1. geometry   exact parameter shares read off the loaded checkpoint: the four
                attention matrices vs the three SwiGLU matrices per block, and
                the neuron count derived from the weights, not from the docs.
  2. kv safety  apply a NONZERO intervention to every MLP write in L18-L27 on
                the query span only, then compare document K/V against the clean
                run. The complementary mask (intervention on the document span)
                runs as a positive control, so a hook that silently does nothing
                cannot pass the test. Two intervention kinds: a multiplicative
                neuron gain (the router's own shape, exp(a)) and an additive
                low-rank-ish shift (the "dynamic MLP bias" shape).
  3. budget     how many neuron scalars a router costs at the Part 21/22 size,
                against the 288 head scalars the same budget bought in Part 20.

Run:
  cd harness && PYTHONPATH=. ../.venv/Scripts/python.exe -u cx_mlp_probe.py
"""

from __future__ import annotations

import time

import torch

import cx_common as C

BAND = tuple(range(18, 28))       # the gate band the trained routers used
QSPAN = 16                        # query tokens the Part 22 mask covered
GAIN = 1.3                        # multiplicative neuron gain
SHIFT_REL = 0.5                   # additive shift, in units of mean |MLP write|
device = "cuda"


def log(*a):
    C.log(*a)


# ------------------------------------------------------------------ geometry

def geometry(model):
    """Exact parameter counts per block component, from the checkpoint."""
    named = dict(model.named_parameters())
    tot = sum(p.numel() for p in named.values())
    emb = sum(v.numel() for k, v in named.items() if k.startswith("model.embed_tokens"))
    head = sum(v.numel() for k, v in named.items() if k.startswith("lm_head"))
    attn = sum(v.numel() for k, v in named.items()
               if any(k.endswith(s) for s in (".q_proj.weight", ".k_proj.weight",
                                              ".v_proj.weight", ".o_proj.weight")))
    mlp = sum(v.numel() for k, v in named.items()
              if any(k.endswith(s) for s in (".gate_proj.weight", ".up_proj.weight",
                                             ".down_proj.weight")))
    norm = tot - emb - head - attn - mlp
    nl, i = model.config.num_hidden_layers, model.config.intermediate_size
    h, dh = model.config.num_attention_heads, model.config.head_dim
    log(f"[geom] total {tot:,} | layers {nl} d {model.config.hidden_size} "
        f"| {h} q / {model.config.num_key_value_heads} kv heads x {dh} -> {nl * h} heads "
        f"| intermediate {i} -> {nl * i} neurons")
    log(f"[geom] embed {emb:,} | lm_head {head:,}{' (tied)' if head == 0 else ''} "
        f"| attention {attn:,} ({100 * attn / tot:.1f}% total) "
        f"| swiglu {mlp:,} ({100 * mlp / tot:.1f}% total) | norms {norm:,}")
    body = tot - emb - head
    log(f"[geom] body (total - embed - head) {body:,} | swiglu {100 * mlp / body:.1f}% of body "
        f"| attention {100 * attn / body:.1f}% of body")
    log(f"[geom] per block: swiglu {mlp // nl:,} = 3 x {model.config.hidden_size} x {i} "
        f"| attention {attn // nl:,}")
    return dict(tot=tot, body=body, mlp=mlp, attn=attn, neurons=nl * i, heads=nl * h)


def budget():
    """Router params = d*h + h + h*N + N; solve N for two reference totals."""
    d = C.D
    log("[budget] router = Linear(d,h) + Linear(h,N) -> params = d*h + h + h*N + N")
    log("[budget]    h      N     params   neurons covered   heads covered (of 448)")
    for h in (32, 64, 128, 256):
        for target in (147_712, 168_352):
            n = int((target - d * h - h) / (h + 1))
            if n < 1:
                continue
            params = d * h + h + h * n + n
            frac = 100 * n / (C.L * C.H)
            cover = f"{frac:5.1f}%" if frac <= 100 else "  n/a"
            log(f"[budget] {h:4d} {n:6d} {params:9,d}   {100 * n / (C.L * C.I):5.2f}% of {C.L * C.I}"
                f"        {cover}")
    log("[budget] the Part 20 thalamus (168,352) bought 288 head scalars = 64% of all heads")
    for label, n in (("all 448 heads", C.L * C.H), ("all 86,016 neurons", C.L * C.I)):
        p = d * 128 + 128 + 128 * n + n
        log(f"[budget] dense per-scalar gating of {label} at h=128: {p:,} params "
            f"({p / 147_712:.1f}x the cartridge)")


# ------------------------------------------------------------------ K/V plumbing

def kv_layers(past):
    """(k, v) per layer, across transformers' tuple / Cache / DynamicCache layouts."""
    if past is None:
        return []
    if hasattr(past, "to_legacy_cache"):
        try:
            past = past.to_legacy_cache()
        except Exception:
            pass
    if hasattr(past, "layers"):
        return [(getattr(x, "keys", None), getattr(x, "values", None)) for x in past.layers]
    if isinstance(past, (list, tuple)) and past and isinstance(past[0], (list, tuple)):
        return [(t[0], t[1]) for t in past]
    return []


def build_prompt(tok, n_doc=110):
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    doc = tok.encode(txt, add_special_tokens=False)[:n_doc]
    q = tok.encode("\nQuestion: According to the passage, who reorganised the shelves during "
                   "the spring inventory, and what did the clerk note about the second "
                   "delivery?\nAnswer:", add_special_tokens=False)
    assert len(q) >= QSPAN, f"question span {len(q)} < gate span {QSPAN}"
    return torch.tensor([doc + q], device=device), len(doc), len(q)


def band_handles(model, fn):
    return [model.model.layers[li].mlp.down_proj.register_forward_hook(fn(li)) for li in BAND]


def measure_writes(model, ids):
    """Mean |down_proj write| per banded layer, to scale the additive shift."""
    seen = {}

    def mk(li):
        def f(mod, inp, out):
            seen[li] = float(out.abs().mean())
            return None
        return f

    hs = band_handles(model, mk)
    with torch.no_grad():
        model(input_ids=ids, use_cache=True)
    for h in hs:
        h.remove()
    return seen


def intervene(model, ids, kind, mask, shifts=None):
    """mask: (T,) 0/1. kind 'gain' scales the write, 'shift' adds a vector."""
    def mk(li):
        def f(mod, inp, out):
            if out.dim() != 3:
                return None
            m = mask.view(1, -1, 1).to(out.dtype)
            if kind == "gain":
                return out * (1.0 + (GAIN - 1.0) * m)
            return out + shifts[li].view(1, 1, -1) * m
        return f

    hs = band_handles(model, mk)
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=True)
    for h in hs:
        h.remove()
    return o


def max_abs(a, b, sl):
    return float((a[:, :, sl].float() - b[:, :, sl].float()).abs().max())


def kv_safety(model, ids, ndoc, nq):
    T = ids.shape[1]
    locked = T - QSPAN                  # the prefix the gate must never touch
    if nq < QSPAN:
        raise SystemExit(f"question span {nq} < gate span {QSPAN}: the gate would reach into the document")
    log(f"[kv] prompt {T} tokens = {ndoc} document + {nq} question; gate span = last "
        f"{QSPAN} prompt tokens (positions {locked}-{T - 1}), entirely inside the question; "
        f"locked prefix = positions 0-{locked - 1} (all {ndoc} document tokens + "
        f"{locked - ndoc} question tokens); intervened layers L{BAND[0]}-L{BAND[-1]}")
    qmask = torch.zeros(T, device=device)
    qmask[locked:] = 1.0
    dmask = torch.zeros(T, device=device)
    dmask[:locked] = 1.0
    assert float(qmask[:locked].sum()) == 0.0 and float(dmask[locked:].sum()) == 0.0

    base = intervene(model, ids, "gain", torch.zeros(T, device=device))
    kb = kv_layers(base.past_key_values)
    again = intervene(model, ids, "gain", torch.zeros(T, device=device))
    log(f"[kv] repeat determinism (all-zero mask): doc-K max|d| "
        f"{max(max_abs(a[0], b[0], slice(0, locked)) for a, b in zip(kb, kv_layers(again.past_key_values))):.3e}")
    log(f"[kv] zero-mask logits max|d| vs clean: "
        f"{float((base.logits - again.logits).abs().max()):.3e}")

    wmean = measure_writes(model, ids)
    g = torch.Generator(device="cpu").manual_seed(0)
    shifts = {}
    for li in BAND:
        v = torch.randn(C.D, generator=g).to(device)
        shifts[li] = v / v.norm() * (SHIFT_REL * wmean[li])
    log(f"[kv] mean |MLP write| per banded layer {min(wmean.values()):.3f}-{max(wmean.values()):.3f}; "
        f"additive shift norm = {SHIFT_REL} x that")

    for kind in ("gain", "shift"):
        for label, mask in (("query-only", qmask), ("document (control)", dmask)):
            got = intervene(model, ids, kind, mask, shifts)
            kg = kv_layers(got.past_key_values)
            dk = [max_abs(a[0], b[0], slice(0, locked)) for a, b in zip(kg, kb)]
            dv = [max_abs(a[1], b[1], slice(0, locked)) for a, b in zip(kg, kb)]
            ddoc = float((got.logits[:, :locked].float() - base.logits[:, :locked].float()).abs().max())
            dq = float((got.logits[:, locked:].float() - base.logits[:, locked:].float()).abs().max())
            first = next((li for li, x in enumerate(dk) if x > 0), None)
            log(f"[kv] {kind:5s} {label:19s} doc-K max|d| {max(dk):.3e} doc-V max|d| {max(dv):.3e}"
                f" | first layer with any change {first} | doc logits max|d| {ddoc:.3e}"
                f" | query logits max|d| {dq:.3e}")


def main():
    t0 = time.time()
    tok, model = C.load_model()
    geometry(model)
    budget()
    ids, ndoc, nq = build_prompt(tok)
    kv_safety(model, ids, ndoc, nq)
    log(f"[mlp] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
