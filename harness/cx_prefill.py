"""Part 20: query-only gating -- is the RAG gain usable without touching the document cache?

The 147,712-parameter `ladder3` router (tap L6-L9, gate L10-L17) took held-out
retrieval-with-conflict from 64/150 to 150/150 gating every prompt token.  A
deployment that reuses a document's KV cache cannot gate document tokens: any
gain there changes that document's K/V, so the cache is only valid for the gains
that wrote it.  That is the LoRA problem (W_Q/W_K/W_V changed for every document
token -> full recompute per adapter).

Query-only gating applies g = 1.0 on every document position and g(x) only on the
last N prompt tokens.  At g = 1 the write hook adds exactly zero (`(w*1 - w) @ W`
is a zero matmul), so document hidden states, K/V and logits are bit-identical to
the frozen model -- the document cache is shareable across all queries.

Three measurements, no retraining, one checkpoint:

  acc    held-out RAG (150) for N = all, 32, 16, 8, 4, 1, and base
  exact  max |base - query-only| on document logits and on cached K/V, per layer
  span   how many prompt tokens the question actually occupies

python harness/cx_prefill.py
"""

from __future__ import annotations

import sqlite3
import time

import torch

import cx_common as C
import cx_thal2 as T2

CHUNK = 12
NS = (None, 64, 32, 16, 8, 4, 1)


def build(model):
    T2.TAP, T2.GATE0, T2.GATE1, T2.HID = (6, 7, 8, 9), 10, 18, 128
    T2.NGATE = (T2.GATE1 - T2.GATE0) * 16
    T2.LENGTH_MATCH = False           # raw held-out set, as cx_ood.py evaluates it
    obj, params, teardown = T2.build_arm(model, "ladder3", 0)
    obj.eval()
    C.log(f"[prefill] ladder3 params {sum(p.numel() for p in params):,} "
          f"tap {T2.TAP} gate {T2.GATE0}-{T2.GATE1 - 1} ngate {T2.NGATE}")
    return obj, teardown


def set_mask(obj, b, n):
    """g = 1 everywhere except the last n real tokens of each row (n=None: all)."""
    B, T = b.ids.shape
    m = torch.zeros((B, T), device=b.ids.device)
    for i in range(B):
        end = int(b.last[i]) + 1
        m[i, 0 if n is None else max(0, end - n):end] = 1.0
    obj.mask = m
    return m


@torch.no_grad()
def score(model, obj, ents, n, chunk=CHUNK):
    vals = []
    for i in range(0, len(ents), chunk):
        b = C.Batch(ents[i:i + chunk])
        if obj is not None:
            set_mask(obj, b, n)
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        vals.append(lp[b.ar, b.target] - lp[b.ar, b.foil])
    v = torch.cat(vals)
    return float((v > 0).float().mean()), float(v.mean()), int(v.numel())


def legacy(past):
    return past.to_legacy_cache() if hasattr(past, "to_legacy_cache") else past


def n_layers(past):
    return len(past.layers) if hasattr(past, "layers") else len(past)


def layer_kv(past, i):
    """(k, v) for layer i across transformers' tuple, Cache and DynamicCache layouts."""
    if hasattr(past, "layers"):
        lay = past.layers[i]
        return lay.keys, lay.values
    e = past[i]
    if hasattr(e, "keys"):
        return e.keys, e.values
    return e[0], e[1]


@torch.no_grad()
def exact(model, obj, ents, n=4, k=8):
    """Document positions must be bit-identical; the gated tail must not be."""
    b = C.Batch(ents[:k])
    obj.mask = None
    obj.enabled = False                 # true base: no hook edit at all
    base = model(input_ids=b.ids, attention_mask=b.mask, use_cache=True)
    obj.enabled = True
    set_mask(obj, b, n)
    gate = model(input_ids=b.ids, attention_mask=b.mask, use_cache=True)
    obj.mask = None
    ends = [int(x) for x in b.last]
    doc = min(ends) - n + 1                    # positions [0, doc) are ungated in every row
    dlg = (base.logits[:, :doc].float() - gate.logits[:, :doc].float()).abs().max().item()
    qlg = (base.logits[:, doc:].float() - gate.logits[:, doc:].float()).abs().max().item()
    pb, pg = legacy(base.past_key_values), legacy(gate.past_key_values)
    qkv = 0.0
    worst = 0.0
    for i in range(n_layers(pb)):
        kb, vb = layer_kv(pb, i)
        kg, vg = layer_kv(pg, i)
        d = max((kb[:, :, :doc] - kg[:, :, :doc]).abs().max().item(),
                (vb[:, :, :doc] - vg[:, :, :doc]).abs().max().item())
        worst = max(worst, d)
        q = max((kb[:, :, doc:] - kg[:, :, doc:]).abs().max().item(),
                (vb[:, :, doc:] - vg[:, :, doc:]).abs().max().item())
        qkv = max(qkv, q)
    same_logits = (base.logits[:, :doc] == gate.logits[:, :doc]).all().item()
    C.log(f"[prefill] exact n={n} rows={k} doc_positions={doc} "
          f"| doc logits max|Δ| {dlg:.3e} bitexact={same_logits} "
          f"| doc K/V max|Δ| {worst:.3e} | tail K/V max|Δ| {qkv:.3e} "
          f"| tail logits max|Δ| {qlg:.3e}")
    return dlg, worst, qkv, qlg


def main():
    tok, model = C.load_model()
    con = sqlite3.connect(str(C.DB))
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ents = ev["rag"]
    lens = [len(e["ids"]) for e in ents]
    C.log(f"[prefill] rag held-out n={len(ents)} tokens {min(lens)}-{max(lens)} "
          f"mean {sum(lens)/len(lens):.0f}")
    C.log(f"[prefill] tail of one memo (last 20 tok): {tok.decode(ents[0]['ids'][-20:])!r}")
    C.log(f"[prefill] head of one memo (first 20 tok): {tok.decode(ents[0]['ids'][:20])!r}")

    con.execute("CREATE TABLE IF NOT EXISTS prefill (arm TEXT, mask INT, n INT, acc REAL, "
                "metric REAL, note TEXT)")
    con.execute("DELETE FROM prefill")
    con.commit()

    acc0, met0, nn = score(model, None, ents, None)
    C.log(f"[prefill] base        acc {acc0:.3f} ({int(round(acc0*nn))}/{nn}) metric {met0:+.3f}")
    con.execute("INSERT INTO prefill VALUES (?,?,?,?,?,?)",
                ("base", -1, nn, acc0, met0, "no hooks"))

    obj, teardown = build(model)
    t0 = time.time()
    for n in NS:
        acc, met, nn = score(model, obj, ents, n)
        label = "all" if n is None else str(n)
        C.log(f"[prefill] query-only N={label:>3s} acc {acc:.3f} ({int(round(acc*nn))}/{nn}) "
              f"metric {met:+.3f}")
        con.execute("INSERT INTO prefill VALUES (?,?,?,?,?,?)",
                    ("ladder3", -1 if n is None else n, nn, acc, met, "query-only"))
        con.commit()
    C.log(f"[prefill] {len(NS)} conditions in {time.time()-t0:.0f}s")

    for n in (16, 8, 4):
        exact(model, obj, ents, n=n)
    teardown()
    con.commit()
    C.log("[prefill] done")


if __name__ == "__main__":
    main()
