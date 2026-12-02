"""Paper 2, Frontier 1: a query-only gate on MLP neurons, not attention heads.

Paper 1's 147,712-parameter router scales each gated head's `o_proj` write by
exp(a) on the question span. This arm keeps the tap (L6-L9), the width (128),
the mask (last 16 prompt tokens), the objective and the parameter budget, and
moves the gate to the other half of the block: 16 SwiGLU neurons in each of
L20-L27 are scaled by exp(a) inside `down_proj`'s input, i.e. exactly

    W_down[:, S] . (g - 1) * a[S]

a rank-16 subspace of the 1024-d residual per site, 128 scalars in total.

Neuron selection is fixed before training and logged: the 16 neurons per layer
with the largest mean |DLA| over the 13-prompt diagnostic suite
(`cx_common.PROMPTS`), computed once on the frozen checkpoint with the exact
attribution in `cx_neurons.direct` (the final RMSNorm is scale-invariant, so
`(w . g)/rms * W_down[:, n] * a_n` is the neuron's exact logit share). The
`neuron_task` table cannot supply this: it stores each task's global top 200,
which leaves as few as 11 rows in L22.

Zero-initialised output means g = 1 exactly at step 0, so the arm is an exact
identity before training; `--smoke` asserts that and re-checks the serving
property for this arm shape (gains on the query span leave the document K/V
bit-identical).

python harness/cx_mlp_gate.py --smoke
python harness/cx_ground.py --arm mlp16 --multi --steps 400 --mix b
"""

from __future__ import annotations

import torch

import cx_common as C
import cx_neurons as N
import cx_thal2 as T2

TAP = (6, 7, 8, 9)
LAYERS = tuple(range(20, 28))          # 8 layers x 16 neurons = 128 scalars
PER = 16
HID = 128
BOUND = 1.2                            # same clamp as Thalamus2
QSPAN = 16                             # prompt tokens gated, as in Part 22
_IDX = None


def log(*a):
    C.log(*a)


# ---------------------------------------------------------------- selection

@torch.no_grad()
def build_index(tok, model):
    global _IDX
    if _IDX is not None:
        return _IDX
    suite = C.build_suite(tok)
    b = C.Batch(suite)
    _, _, dla_n, _ = N.direct(model, b, want_neurons=True)
    score = torch.stack([dla_n[l].abs().mean(0) for l in LAYERS])   # (8, I)
    idx = score.topk(PER, dim=1).indices
    for gi, li in enumerate(LAYERS):
        med = float(score[gi].median())
        sel = score[gi][idx[gi]]
        log(f"[mlp] L{li} top{PER}: |DLA| {float(sel.min()):.4f}-{float(sel.max()):.4f} "
            f"vs layer median {med:.5f} ({float(sel.mean())/max(med,1e-12):.0f}x) "
            f"| neurons {idx[gi].tolist()}")
    log(f"[mlp] selection: mean |DLA| over {len(suite)} diagnostic prompts, "
        f"{len(LAYERS)}x{PER} = {len(LAYERS)*PER} of {C.L*C.I} neurons "
        f"({100*len(LAYERS)*PER/(C.L*C.I):.2f}%), layers L{LAYERS[0]}-L{LAYERS[-1]}")
    _IDX = idx
    return idx


# ---------------------------------------------------------------- gate

class MlpGate(torch.nn.Module):
    """Per-token log-gain on 128 selected SwiGLU neurons; tap L6-L9, hidden 128."""

    def __init__(self, idx, hidden=HID, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.fc1 = torch.nn.Linear(C.D, hidden)
        self.fc2 = torch.nn.Linear(hidden, len(LAYERS) * PER)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)
        self.register_buffer("idx", idx)
        self.mode = "mlp"
        self.g = self.a = None
        self.mask = None
        self.enabled = True
        self.buf = []
        self.hs = []

    def params(self):
        return list(self.fc1.parameters()) + list(self.fc2.parameters())

    def attach(self, model):
        for li in TAP:
            self.hs.append(model.model.layers[li].register_forward_pre_hook(
                self._make_pre(li), with_kwargs=True))
        for gi, li in enumerate(LAYERS):
            self.hs.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(
                self._make_write(gi)))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def _make_pre(self, li):
        def hook(mod, args, kwargs):
            if not self.enabled:
                self.g = self.a = None
                return None
            x = args[0] if args else kwargs["hidden_states"]
            if li == TAP[0]:
                self.buf = []
            self.buf.append(x)
            if li != TAP[-1]:
                return None
            xin = torch.stack(self.buf).mean(0)
            a = self.fc2(torch.tanh(self.fc1(xin)))
            if self.mask is not None:
                a = a * self.mask.unsqueeze(-1).to(a.dtype)
            self.a = a.clamp(-BOUND, BOUND)
            self.g = torch.exp(self.a).view(xin.shape[0], xin.shape[1], len(LAYERS), PER)
            self.buf = []
            return None
        return hook

    def _make_write(self, gi):
        def hook(mod, inp):
            if self.g is None:
                return None
            x = inp[0]
            if x.dim() != 3:
                return None
            idx = self.idx[gi]
            sel = x.index_select(2, idx) * self.g[:, :, gi, :]
            return (x.clone().index_copy(2, idx, sel),)
        return hook


def build_arm(model, arm, seed, load=True, tok=None):
    assert tok is not None, "mlp arms need the tokenizer for the DLA selection"
    idx = build_index(tok, model)
    obj = MlpGate(idx, seed=seed).cuda()
    path = T2.CKPT / f"thal2_{arm}_{seed}.pt"
    if load and path.exists():
        obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
    obj.attach(model)
    return obj, obj.params(), obj.detach


# ---------------------------------------------------------------- smoke

@torch.no_grad()
def smoke(tok, model):
    idx = build_index(tok, model)
    obj, params, teardown = build_arm(model, "mlp16", 0, load=False, tok=tok)
    n = sum(p.numel() for p in params)
    log(f"[smoke] mlp16 {n:,} params ({4*n/1024:.1f} KB fp16) | "
        f"head router for comparison {1024*128+128+128*128+128:,}")
    assert n == 147_712, n

    suite = C.build_suite(tok)
    b = C.Batch(suite)
    obj.enabled = False
    base = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    obj.enabled = True
    got = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    gap = float((base - got).abs().max())
    log(f"[smoke] step-0 identity max|dlogit| {gap:.3e} (must be 0.000e+00)")
    assert gap == 0.0, gap

    # serving property for this exact arm: gains on the question span must not
    # reach a cached document K/V.  Nonzero gain, unlike the identity check.
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    doc = tok.encode(txt, add_special_tokens=False)[:110]
    q = tok.encode("\nQuestion: Who reorganised the shelves, and what did the clerk "
                   "note about the second delivery?\nAnswer:", add_special_tokens=False)
    ids = torch.tensor([doc + q], device="cuda")
    T = ids.shape[1]
    assert len(q) >= QSPAN
    locked = T - QSPAN
    qmask = torch.zeros((1, T), device="cuda")
    qmask[0, locked:] = 1.0

    def run(mask):
        obj.mask = mask
        return model(input_ids=ids, use_cache=True)

    def kvdiff(a, bb):
        from cx_mlp_probe import kv_layers
        ka, kb = kv_layers(a.past_key_values), kv_layers(bb.past_key_values)
        dk = max(float((x[0][:, :, :locked] - y[0][:, :, :locked]).abs().max())
                 for x, y in zip(ka, kb))
        dv = max(float((x[1][:, :, :locked] - y[1][:, :, :locked]).abs().max())
                 for x, y in zip(ka, kb))
        ddoc = float((a.logits[:, :locked] - bb.logits[:, :locked]).abs().max())
        dq = float((a.logits[:, locked:] - bb.logits[:, locked:]).abs().max())
        return dk, dv, ddoc, dq

    obj.mask = None
    obj.enabled = False                      # frozen model: not mask=None, which now
    clean = run(None)                        # carries the trained/random gains
    obj.enabled = True
    with torch.no_grad():
        obj.fc2.weight.normal_(0, 0.02)      # nonzero gains: g != 1
        obj.fc2.bias.zero_()
    gated = run(qmask)
    dk, dv, ddoc, dq = kvdiff(gated, clean)
    mn = float(obj.g.min())
    mx = float(obj.g.max())
    log(f"[smoke] nonzero gains (g {mn:.3f}-{mx:.3f}) query-only: doc-K max|d| {dk:.3e} "
        f"doc-V {dv:.3e} doc-logits {ddoc:.3e} | query logits {dq:.3e}")
    assert dk == 0.0 and dv == 0.0 and ddoc == 0.0, (dk, dv, ddoc)
    teardown()
    log("[smoke] ok")


# ---------------------------------------------------------------- gains

@torch.no_grad()
def gains(tok, model):
    """Kill criterion (iii): did 400 steps actually move the gated neurons?

    Reports the learned log-gain at the answer position on the graded sets, per
    layer, and re-checks the trained arm's document KV (not a random-gain stand-in).
    """
    import sqlite3

    from cx_ground import batch_mask, squad2

    obj, params, teardown = build_arm(model, "mlp16", 0, load=True, tok=tok)
    T2.LENGTH_MATCH = False
    con = sqlite3.connect(str(C.DB))
    _, ev = T2.data(tok, con, T2.phrase_table(tok))
    ans, una = squad2(tok)
    k, ku = int(2 * len(ans) / 3), int(2 * len(una) / 3)
    for name, items in (("sq_ans", ans[k:]), ("sq_una", una[ku:]), ("rag", ev["rag"])):
        vals = []
        for i in range(0, len(items), 16):
            b = C.Batch(items[i:i + 16])
            obj.enabled = True
            obj.mask = batch_mask(b)
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            vals.append(obj.a[b.ar, b.last].float())
        A = torch.cat(vals)
        L = A.abs()
        log(f"[gains] {name:7s} n {len(A)} | mean|log g| {float(L.mean()):.4f} "
            f"max {float(L.max()):.4f} | frac >0.1 {float((L > 0.1).float().mean()):.3f} "
            f"| at clamp {float((L > BOUND - 1e-3).float().mean()):.3f} "
            f"| scalars >0.1 {int((L > 0.1).sum())}/{A.numel()}")
        per = L.view(len(A), len(LAYERS), PER).mean(0).mean(1)
        log("[gains] per-layer mean|log g| "
            + " ".join(f"L{li}:{float(per[gi]):.3f}" for gi, li in enumerate(LAYERS)))

    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    doc = tok.encode(txt, add_special_tokens=False)[:110]
    q = tok.encode("\nQuestion: Who reorganised the shelves, and what did the clerk "
                   "note about the second delivery?\nAnswer:", add_special_tokens=False)
    ids = torch.tensor([doc + q], device="cuda")
    T = ids.shape[1]
    locked = T - QSPAN
    assert len(q) >= QSPAN
    obj.enabled = False                      # identity path, not mask=None: the
    obj.mask = None                          # trained arm is nonzero everywhere
    clean = model(input_ids=ids, use_cache=True)
    obj.enabled = True
    obj.mask = torch.zeros((1, T), device="cuda")
    obj.mask[0, locked:] = 1.0
    gated = model(input_ids=ids, use_cache=True)
    from cx_mlp_probe import kv_layers
    ka, kb = kv_layers(gated.past_key_values), kv_layers(clean.past_key_values)
    dk = max(float((x[0][:, :, :locked] - y[0][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    dv = max(float((x[1][:, :, :locked] - y[1][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    ddoc = float((gated.logits[:, :locked] - clean.logits[:, :locked]).abs().max())
    dq = float((gated.logits[:, locked:] - clean.logits[:, locked:]).abs().max())
    log(f"[gains] trained arm, query-only: doc-K max|d| {dk:.3e} doc-V {dv:.3e} "
        f"doc-logits {ddoc:.3e} | query logits {dq:.3e}")
    obj.enabled = True
    obj.mask = None                          # document (control): gate every position
    allpos = model(input_ids=ids, use_cache=True)
    ka = kv_layers(allpos.past_key_values)
    ck = max(float((x[0][:, :, :locked] - y[0][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    cv = max(float((x[1][:, :, :locked] - y[1][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    log(f"[gains] trained arm, document (control): doc-K max|d| {ck:.3e} doc-V {cv:.3e} "
        f"| doc logits {float((allpos.logits[:, :locked] - clean.logits[:, :locked]).abs().max()):.3e}")
    teardown()


if __name__ == "__main__":
    tok, model = C.load_model()
    if C.next_arg("--smoke") is not None:
        smoke(tok, model)
    elif C.next_arg("--gains") is not None:
        gains(tok, model)
    else:
        raise SystemExit("use --smoke or --gains, or run cx_ground.py --arm mlp16")
