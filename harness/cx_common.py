"""Shared plumbing for the Qwen3-0.6B connectome atlas.

Everything is measured on the frozen public checkpoint. Nothing is trained.
One sqlite file (results/connectome/qwen3-0.6b.db) holds every level, so a
single query can join weights-space, head-level and neuron-level evidence.

Hardware: one RTX 4060 8 GB. Numbers here are specific to this machine.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
SNAP = Path(
    os.environ.get(
        "QWEN3_SNAP",
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
    )
)
DB = ROOT / "results/connectome/qwen3-0.6b.db"
WIKI = ROOT / "data/_corpus_wiki_eval.txt"

# Architecture (config.json of Qwen3-0.6B)
L, H, KVH, D, DH, I, V = 28, 16, 8, 1024, 128, 3072, 151936
EOS = 151643

# Diagnostic suite. Every entry must end right before the measured token, and
# target/foil must each be a single token (asserted in build_suite).
# task, prompt, target, foil, what the pair probes
PROMPTS = [
    ("induction", "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy", " dog", " cat"),
    ("induction", "alpha beta gamma delta alpha beta gamma delta alpha beta", " gamma", " delta"),
    ("prev_token", "one two three four five six seven", " six", " five"),
    ("prev_token", "red green blue yellow red green blue", " green", " blue"),
    ("dup_suppress", "The key is tiger. The key is tiger. The key is", " tiger", " lion"),
    ("syntax", "if (a and (b or c", ")", "]"),
    ("syntax", "def f(x):\n    return [x, (x", ")", "]"),
    ("factual", "The capital of France is", " Paris", " London"),
    ("factual", "The largest planet in the solar system is", " Jupiter", " Saturn"),
    ("arithmetic", "3 + 4 =", "7", "8"),
    ("arithmetic", "9 - 2 =", "7", "6"),
    ("override", "The meeting is on Tuesday. Correction: the meeting is on Friday. Question: What day is the meeting? Answer:", " Friday", " Tuesday"),
    ("override", "The passcode is amber. Note: the passcode is violet. The passcode is", " violet", " amber"),
]


def log(*a):
    print(*a, flush=True)


def load_model(dtype=torch.float32, device="cuda", attn="eager"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(SNAP))
    model = AutoModelForCausalLM.from_pretrained(str(SNAP), dtype=dtype, attn_implementation=attn)
    model = model.to(device).eval()
    model.requires_grad_(False)
    # transformers 5 may enable layer checkpointing by default; its first forward
    # runs under no_grad and would strip every captured activation of its graph.
    if getattr(model, "is_gradient_checkpointing", False):
        model.gradient_checkpointing_disable()
        log("[load] gradient checkpointing disabled")
    log(f"[load] {SNAP.name} dtype={dtype} attn={attn} ckpt={getattr(model,'is_gradient_checkpointing',None)} in {time.time()-t0:.1f}s")
    return tok, model


def load_weights(dtype=torch.float32, device="cuda"):
    from safetensors.torch import load_file

    t0 = time.time()
    sd = load_file(str(SNAP / "model.safetensors"))
    sd = {k: v.to(device=device, dtype=dtype) for k, v in sd.items()}
    log(f"[load] weights {len(sd)} tensors {time.time()-t0:.1f}s")
    return sd


def build_suite(tok):
    out = []
    for task, prompt, target, foil in PROMPTS:
        ti = tok.encode(target, add_special_tokens=False)
        fi = tok.encode(foil, add_special_tokens=False)
        if len(ti) != 1 or len(fi) != 1 or ti[0] == fi[0]:
            raise SystemExit(f"bad target/foil {task!r} {target!r}->{ti} {foil!r}->{fi}")
        ids = tok.encode(prompt, add_special_tokens=False)
        out.append(dict(task=task, prompt=prompt, ids=ids, target=ti[0], foil=fi[0]))
    return out


class Batch:
    """Right-padded batch of identical-length-checked prompts."""

    def __init__(self, suite, idx=None, device="cuda"):
        items = suite if idx is None else [suite[i] for i in idx]
        self.items = items
        self.B = len(items)
        T = max(len(it["ids"]) for it in items)
        self.T = T
        self.len = torch.tensor([len(it["ids"]) for it in items])
        self.ids = torch.full((self.B, T), EOS, dtype=torch.long, device=device)
        self.mask = torch.zeros((self.B, T), dtype=torch.long, device=device)
        for i, it in enumerate(items):
            self.ids[i, : len(it["ids"])] = torch.tensor(it["ids"], device=device)
            self.mask[i, : len(it["ids"])] = 1
        self.last = self.len.to(device) - 1
        self.target = torch.tensor([it["target"] for it in items], device=device)
        self.foil = torch.tensor([it["foil"] for it in items], device=device)
        self.task = [it["task"] for it in items]
        self.ar = torch.arange(self.B, device=device)

    def metric(self, logits):
        lp = logits[self.ar, self.last]
        return lp[self.ar, self.target] - lp[self.ar, self.foil]


def run(model, batch, **kw):
    return model(input_ids=batch.ids, attention_mask=batch.mask, use_cache=False, **kw)


def run_grad(model, batch, **kw):
    """Forward with a differentiable embedding leaf, so intermediate grads exist.

    Params stay frozen; only the embedding matrix requires grad, which keeps the
    graph alive without materialising parameter gradients.
    """
    emb = model.model.embed_tokens(batch.ids).detach().requires_grad_(True)
    return model(inputs_embeds=emb, attention_mask=batch.mask, use_cache=False, **kw)


@torch.no_grad()
def metrics(model, batch):
    return batch.metric(run(model, batch).logits.float())


def task_table(batch, values):
    """Aggregate per-prompt values into {task: [values]} preserving order."""
    out = {}
    for t, v in zip(batch.task, values.tolist() if torch.is_tensor(values) else values):
        out.setdefault(t, []).append(v)
    return out


def db_open(path=DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    return con


def db_set(con, k, v):
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, json.dumps(v)))


def fresh_table(con, name, cols):
    con.execute(f"DROP TABLE IF EXISTS {name}")
    con.execute(f"CREATE TABLE {name} ({cols})")


def text_ids(tok, n=2048):
    txt = WIKI.read_text(encoding="utf-8", errors="ignore")
    return tok.encode(txt, add_special_tokens=False)[:n]


@torch.no_grad()
def perplexity(model, ids, seq=512, dtype=torch.float32):
    """Sum NLL and token count over non-overlapping chunks of `seq`."""
    total, ntok = 0.0, 0
    for s in range(0, len(ids) - seq, seq):
        x = torch.tensor([ids[s : s + seq]], device="cuda")
        logits = model(input_ids=x, use_cache=False).logits.float()
        lp = logits[0, :-1]
        tgt = x[0, 1:]
        nll = -torch.log_softmax(lp, dim=-1)[torch.arange(len(tgt)), tgt].sum()
        total += float(nll)
        ntok += len(tgt)
    return total / ntok, ntok


def next_arg(label):
    """Value after `label`, "" for a bare flag, None if the label is absent."""
    argv = sys.argv[1:]
    if label not in argv:
        return None
    i = argv.index(label)
    return argv[i + 1] if i + 1 < len(argv) else ""
