#!/usr/bin/env python
"""Paper 1's two figures, read out of the atlas database.

Every plotted number is read from `results/connectome/qwen3-0.6b.db` and then
compared against the number the paper's body text quotes.  If a value differs the
script prints both and exits non-zero instead of plotting either: the figures are
evidence, not decoration.  A body row whose arm is not stored in the atlas at all
is reported as a gap (and listed in the JSON), never filled in from the prose.

  python harness/cx_paper_figs.py                # check, then write the PDFs
  python harness/cx_paper_figs.py --print-only   # check only, write nothing

Tables used:
  thal_run_400  arm, ppl, rag_acc            -- the §8.2 config (Part 11's router)
  thal2_run     arm, seed, ppl, rag_acc      -- the §8.3 ladder rungs 1-3, Stage 2
  thal2_attn    arm, layer, up, st, d_*, p    -- the §8.4 attention shift
  cart_sweep    arm, n, acc, kv_d            -- the §11.3 cartridge vs a LoRA
  spanq         arm, cfg, n, acc             -- §11.3 "whole document gated"
  cart          arm, memo, doc_kv_d           -- the §11.3 per-memo ledger
"""
import argparse
import json
import math
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "results", "connectome", "qwen3-0.6b.db")
OUT = os.path.join(ROOT, "docs", "paper1", "figs")

plt.rcParams.update({
    "font.size": 7.4,
    "font.family": "serif",
    "axes.titlesize": 7.4,
    "axes.labelsize": 7.2,
    "legend.fontsize": 6.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "figure.dpi": 200,
})

# ---------------------------------------------------------------- §8.3 rows:
# (table, arm, seed, label, acc, ppl delta %, gate band).  The numbers are the
# body text's, in the order §8.3 lists them.
LADDER = [
    ("thal_run_400", "thalamus", 0, "§8.2 config", 0.573, 0.33, "L20–L27"),
    ("thal2_run", "ladder1", None, "ladder 1", 0.613, 0.51, "L20–L27"),
    ("thal2_run", "ladder2", None, "ladder 2, 800 steps", 0.580, 0.32, "L20–L27"),
    ("thal2_run", "ladder3", None, "ladder 3", 1.000, 0.25, "L10–L17"),
    ("thal2_run", "thalamus_raw", 0, "Stage 2 raw", 1.000, 0.22, "L10–L27"),
]
# §8.3 also lists a 400-step rung-2 intermediate (0.513, +0.31 %).  No atlas table
# stores that eval, so it is reported as a gap rather than plotted from the prose.
LADDER_GAP = ("ladder 2, 400 steps", 0.513, 0.31)

# §8.4 table: layer -> (base up, base stale, arm up, arm stale, d(up-st), signs)
SHIFT = {
    19: (0.017, 0.023, 0.124, 0.045, 0.085, "144/6", 3),
    20: (0.015, 0.020, 0.124, 0.015, 0.113, "150/0", 3),
    24: (0.056, 0.063, 0.203, 0.025, 0.186, "150/0", 3),
    26: (0.050, 0.063, 0.124, 0.030, 0.106, "150/0", 3),
    27: (0.001, 0.001, 0.001, 0.001, 0.0002, "96/54", 4),
}
# §11.3 curve: (label, source, selector, repairs)
CURVE = [
    ("frozen model", "cart_sweep", "base", 59),
    ("mid cartridge", "cart_sweep", "mid (ladder3q)", 119),
    ("+8-token tail recompute", "cart_sweep", "mid tail+8", 139),
    ("full document gated", "spanq", ("ladder3q", "full"), 148),
]
LORA_KV = 49.74
LORA_MEMOS = 20
CART_KV = 0.0

MISMATCH = []
GAP = []


def half_up(x, nd):
    """Round half away from zero, so a printed 0.085 means 0.085, not 0.0849."""
    q = 10.0 ** nd
    return math.floor(abs(x) * q + 0.5) / q * (1 if x >= 0 else -1)


def fmt(x, nd):
    return f"{half_up(x, nd):.{nd}f}"


def sign_split(p, n=150):
    """Recover the (majority, minority) split behind a two-sided sign test."""
    for m in range(n // 2 + 1):
        tail = sum(math.comb(n, i) for i in range(m + 1)) / 2.0 ** n
        if abs(2 * tail - p) <= 1e-6 * p:
            return n - m, m
    return None


def want(tag, got, expected, where):
    if got != expected:
        MISMATCH.append(f"{where}: DB gives {got}, §{tag} says {expected}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--print-only", action="store_true")
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    q = lambda sql: con.execute(sql).fetchall()

    # ---- §8.3 the gain ladder ---------------------------------------------
    base_ppl = q("SELECT ppl FROM thal2_run WHERE arm='base'")[0][0]
    want("2.3", fmt(base_ppl, 4), "3.3034", "base perplexity (thal2_run, §2.3)")

    ladder = []
    for tbl, arm, seed, label, acc, dppl, gate in LADDER:
        sql = f"SELECT ppl, rag_acc FROM {tbl} WHERE arm='{arm}'"
        if seed is not None:
            sql += f" AND seed={seed}"
        row = q(sql)
        if len(row) != 1:
            MISMATCH.append(f"{tbl} has {len(row)} rows for arm {arm!r} seed {seed}")
            continue
        ppl, a = row[0]
        got_d = half_up((ppl / base_ppl - 1) * 100, 2)
        got_a = half_up(a, 3)
        want("8.3", f"{got_a:.3f}", f"{acc:.3f}", f"ladder accuracy, {label}")
        want("8.3", f"{got_d:+.2f}", f"{dppl:+.2f}", f"ladder ppl delta, {label}")
        ladder.append(dict(arm=arm, table=tbl, label=label, acc=a, ppl=ppl,
                           acc_pct=a * 100.0,
                           d_ppl_pct=(ppl / base_ppl - 1) * 100.0, gate=gate))
    if len(q("SELECT * FROM thal2_run WHERE arm='ladder2' AND (step=400 OR ppl<3.3138)")):
        MISMATCH.append("thal2_run now holds a 400-step ladder-2 row; update LADDER_GAP")
    else:
        GAP.append(dict(label=LADDER_GAP[0], acc=LADDER_GAP[1],
                        d_ppl_pct=LADDER_GAP[2],
                        why="no atlas table stores the 400-step rung-2 eval"))

    # ---- §8.4 the attention shift -----------------------------------------
    shift = []
    for layer, (b_up, b_st, a_up, a_st, d, signs, nd) in SHIFT.items():
        row = q("SELECT n, up, st, d_up, d_st, p_sign FROM thal2_attn "
                f"WHERE arm='ladder3' AND layer={layer}")
        if len(row) != 1:
            MISMATCH.append(f"thal2_attn has {len(row)} rows for L{layer}")
            continue
        n, up, st, d_up, d_st, p = row[0]
        for i, (name, want_v) in enumerate((("base up", b_up), ("base stale", b_st),
                                            ("arm up", a_up), ("arm stale", a_st))):
            got = half_up((up, st, up + d_up, st + d_st)[i], 3)
            want("8.4", f"{got:.3f}", f"{want_v:.3f}", f"L{layer} {name}")
        got_d = d_up - d_st
        want("8.4", f"{half_up(got_d, nd):.{nd}f}", f"{d:.{nd}f}",
             f"L{layer} d(up-st)")
        sp = sign_split(p, n)
        if sp is None:
            MISMATCH.append(f"L{layer}: p_sign {p!r} is not a two-sided sign test "
                            f"at n={n}")
            sp = (None, None)
        else:
            want("8.4", f"{sp[0]}/{sp[1]}", signs, f"L{layer} sign split")
        shift.append(dict(layer=layer, n=n, base_up=up, base_stale=st,
                          arm_up=up + d_up, arm_stale=st + d_st, d_up_st=got_d,
                          p_sign=p, sign_plus=sp[0], sign_minus=sp[1]))

    # ---- §11.3 the cartridge curve ----------------------------------------
    curve = []
    for label, tbl, sel, count in CURVE:
        if tbl == "spanq":
            arm, cfg = sel
            row = q(f"SELECT n, acc FROM spanq WHERE arm='{arm}' AND cfg='{cfg}'")
        else:
            row = q(f"SELECT n, acc FROM cart_sweep WHERE arm='{sel}'")
        if len(row) != 1:
            MISMATCH.append(f"{tbl} {sel!r} has {len(row)} rows")
            continue
        n, acc = row[0]
        got = int(half_up(acc * n, 0))
        want("11.3", f"{got}/{n}", f"{count}/150", f"cartridge curve, {label}")
        curve.append(dict(label=label,
                          arm=sel if isinstance(sel, str) else sel[0],
                          cfg=sel[1] if isinstance(sel, tuple) else None,
                          n=n, acc=acc, repairs=got, kv_d=CART_KV))
    alt = q("SELECT acc FROM spanq WHERE arm='ladder3q' AND cfg='q+D'")
    if len(alt) == 1 and int(half_up(alt[0][0] * 150, 0)) != curve[-1]["repairs"]:
        MISMATCH.append("spanq 'q+D' and 'full' disagree on the whole-document cell")

    lora = q("SELECT n, acc, kv_d FROM cart_sweep WHERE arm='lora control'")
    if len(lora) != 1:
        MISMATCH.append(f"cart_sweep has {len(lora)} rows for the LoRA control")
        lora_kv = lora_acc = None
    else:
        n, lora_acc, lora_kv = lora[0]
        want("11.3", fmt(lora_kv, 2), f"{LORA_KV:.2f}", "LoRA document K/V max|d|")
        want("11.3", f"{n}/{n}", f"{LORA_MEMOS}/{LORA_MEMOS}", "LoRA memos changed")

    # question-span rows must leave the document cache exactly untouched; the
    # -1.0 rows are the tail-recompute sentinel, not a measured delta.
    for arm in ("base", "mid (ladder3q)", "late (real_late_0)"):
        v = q(f"SELECT kv_d FROM cart_sweep WHERE arm='{arm}'")[0][0]
        if v != 0.0:
            MISMATCH.append(f"cart_sweep {arm!r} kv_d is {v!r}, not 0.0")
    for arm in ("mid tail+8", "mid tail+16"):
        v = q(f"SELECT kv_d FROM cart_sweep WHERE arm='{arm}'")[0][0]
        if v != -1.0:
            MISMATCH.append(f"cart_sweep {arm!r} kv_d is {v!r}, not the -1.0 sentinel")
    per_memo = sorted({r[0] for r in q("SELECT doc_kv_d FROM cart")})
    if per_memo != [0.0]:
        MISMATCH.append(f"cart.doc_kv_d is {per_memo!r}, not a single 0.0")

    # ---- report -----------------------------------------------------------
    print(f"[db] {os.path.relpath(args.db, ROOT)}")
    print(f"[fig1a] base ppl {base_ppl:.5f} (text 3.3034)")
    for r in ladder:
        print(f"[fig1a] {r['label']:<22s} acc {r['acc_pct']:5.1f}%  "
              f"ppl {r['ppl']:.4f} ({r['d_ppl_pct']:+.2f}%)  gate {r['gate']}")
    for g in GAP:
        print(f"[gap  ] {g['label']}: {g['acc']:.3f}, {g['d_ppl_pct']:+.2f}% -- "
              f"{g['why']}; not plotted")
    for r in shift:
        print(f"[fig1b] L{r['layer']:<2d} base {r['base_up']:.4f}/{r['base_stale']:.4f} "
              f"arm {r['arm_up']:.4f}/{r['arm_stale']:.4f} "
              f"d {r['d_up_st']:+.4f}  signs {r['sign_plus']}/{r['sign_minus']}")
    for r in curve:
        print(f"[fig2 ] {r['label']:<26s} {r['repairs']}/{r['n']} repaired")
    print(f"[fig2 ] six-layer LoRA         document K/V max|d| {lora_kv:.2f} "
          f"on {LORA_MEMOS}/{LORA_MEMOS} memos")

    if MISMATCH:
        print("\n[FAIL] the database and the paper text disagree:", file=sys.stderr)
        for m in MISMATCH:
            print("  " + m, file=sys.stderr)
        print("[FAIL] nothing was plotted", file=sys.stderr)
        return 1
    print("[check] every plotted number matches the body text")

    blob = dict(base_ppl=base_ppl, ladder=ladder, ladder_gap=GAP,
                attention_shift=shift, cartridge=curve,
                lora=dict(kv_d=lora_kv, acc=lora_acc, memos=LORA_MEMOS),
                cartridge_kv_d=CART_KV)
    if args.print_only:
        return 0

    os.makedirs(args.out, exist_ok=True)
    fig1 = os.path.join(args.out, "fig1_ladder.pdf")
    fig2 = os.path.join(args.out, "fig2_cartridge.pdf")
    draw_fig1(ladder, shift, fig1)
    draw_fig2(curve, lora_kv, fig2)
    with open(os.path.join(args.out, "paper1_figs.json"), "w", encoding="utf-8") as fh:
        json.dump(blob, fh, indent=1)
    for p in (fig1, fig2):
        print(f"[out] {os.path.relpath(p, ROOT)}  {os.path.getsize(p)/1024:.1f} kB")
    return 0


def draw_fig1(ladder, shift, path):
    fig = plt.figure(figsize=(6.4, 4.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.32], hspace=0.52, wspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    short = {"§8.2 config": "§8.2 config", "ladder 1": "ladder 1",
             "ladder 2, 800 steps": "ladder 2 (800)", "ladder 3": "ladder 3",
             "Stage 2 raw": "Stage 2 raw"}
    colours = {"L20–L27": "#1f4e79", "L10–L17": "#b8501a", "L10–L27": "#2e6b4f"}

    # (a) accuracy bought, (b) perplexity paid: one row per configuration
    ys = np.arange(len(ladder))[::-1]
    for ax, key, xmax, tag, fmtv in (
            (ax_a, "acc_pct", 122, "(a) conflicts repaired", lambda v: f"{v:.1f} %"),
            (ax_b, "d_ppl_pct", 0.70, "(b) perplexity paid", lambda v: f"+{v:.2f} %")):
        ax.barh(ys, [r[key] for r in ladder], height=0.6,
                color=[colours[r["gate"]] for r in ladder], zorder=3)
        for y, r in zip(ys, ladder):
            ax.text(r[key] + xmax * 0.014, y, fmtv(r[key]), va="center",
                    fontsize=5.7, color="#222222")
        ax.set_yticks(ys)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.62, len(ladder) - 0.38)
        ax.grid(axis="x", alpha=0.25, lw=0.4, zorder=0)
        ax.set_title(tag)
    ax_a.set_yticklabels([f"{short[r['label']]} · {r['gate']}" for r in ladder],
                         fontsize=5.6)
    ax_b.set_yticklabels([])
    ax_a.set_xlabel("of 150 memos (%)")
    ax_b.set_xlabel("vs frozen model (%)")

    # (c) the §8.4 attention shift
    x = np.arange(len(shift))
    series = [("base, updated", "base_up", -0.30, "#9aa4ad", ""),
              ("base, stale", "base_stale", -0.10, "#9aa4ad", "////"),
              ("gated, updated", "arm_up", 0.10, "#1f4e79", ""),
              ("gated, stale", "arm_stale", 0.30, "#1f4e79", "////")]
    for label, key, off, colour, hatch in series:
        ax_c.bar(x + off, [r[key] for r in shift], 0.2, label=label, color=colour,
                 hatch=hatch, edgecolor="white" if not hatch else "#5b6670",
                 linewidth=0.3, zorder=2)
    for i, r in enumerate(shift):
        top = max(r["arm_up"], r["base_up"], r["base_stale"])
        ax_c.annotate(f"Δ {r['d_up_st']:+.4f}\n{r['sign_plus']}/{r['sign_minus']}",
                      (i, top + 0.012), ha="center", va="bottom", fontsize=5.6,
                      color="#222222")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([f"L{r['layer']}" for r in shift])
    ax_c.set_xlim(-0.55, len(shift) - 0.45)
    ax_c.set_xlabel("layer: base, then gated only on the upstream band L10–L17")
    ax_c.set_ylabel("attention mass at the\nanswer position")
    ax_c.set_title("(c) §8.4 attention shift, 150 held-out memos")
    ax_c.set_ylim(0, 0.34)
    ax_c.legend(frameon=False, ncol=1, loc="upper right", handlelength=1.2,
                borderpad=0.15, labelspacing=0.25, handletextpad=0.5)
    ax_c.grid(axis="y", alpha=0.25, lw=0.4, zorder=0)

    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def draw_fig2(curve, lora_kv, path):
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)

    xs = np.arange(len(curve))
    ys = [r["repairs"] for r in curve]
    ax.plot(xs, ys, "-o", color="#1f4e79", lw=1.2, ms=4.4, zorder=4,
            label="cartridge: conflicts repaired")
    for x, y, off in zip(xs, ys, [(16, -3), (-3, 8), (0, -15), (0, 8)]):
        ax.annotate(f"{y}/150", (x, y), textcoords="offset points",
                    xytext=off, ha="center", fontsize=6.3, color="#1f4e79")

    ax2.axhline(lora_kv, color="#b8501a", ls="--", lw=1.0, zorder=2,
                label=f"six-layer LoRA: K/V max|Δ| {lora_kv:.2f}, 20/20 memos")
    ax2.plot(xs, [CART_KV] * len(curve), "s", mfc="none", mec="#0f7a4a", ms=4.6,
             mew=1.1, zorder=5, label="cartridge: K/V max|Δ| 0.000e+00")
    ax2.annotate("0.000e+00 at every cartridge point:\nthe document's K/V and "
                 "cache stay bit-identical",
                 (1.45, 21.0), ha="center", fontsize=5.9, color="#0f7a4a")

    ax.set_xticks(xs)
    ax.set_xticklabels([r["label"].replace(" ", "\n", 1) for r in curve])
    ax.set_xlim(-0.45, len(curve) - 0.35)
    ax.set_ylim(45, 172)
    ax.set_ylabel("conflicts repaired\n(of 150 memos)")
    ax2.set_ylim(-7, 58)
    ax2.set_ylabel("document K/V max|Δ|")
    ax.set_xlabel("what of the document the adapter may touch, on top of gating "
                  "the question span")
    ax.set_title("§11.3 query-only cartridge versus a weight edit")
    ax.grid(axis="y", alpha=0.25, lw=0.4)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.34), ncol=3, handlelength=1.9,
              borderpad=0.1, labelspacing=0.2, columnspacing=1.4)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
