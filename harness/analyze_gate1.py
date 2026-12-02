"""Part 19c: is the live-decode loop collapse gain feedback or the weights?

Compares the same greedy 16-token decodes under three gate modes on the saved
`late` checkpoint (no retraining, no new weights):

  live    g recomputed from every produced token       (Part 19: loops 64%/76%)
  first   g on the prompt + token 0, then g = 1.0      (the diagnostic)
  off     g = 1.0 everywhere                           (identity control)

`off` must reproduce the frozen model token for token; that is the check that
the manipulation is really identity.  `first` keeps the gated prompt and the
gated first token, so any loop it keeps cannot come from gain feedback on the
tokens it produced afterwards.

python harness/analyze_gate1.py
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import binomtest

import cx_common as C

ARMS = (("late", "live", "cx_live_late_{t}_s0.json"),
        ("late", "off", "cx_live_late_{t}_s0_gateoff.json"),
        ("late", "first", "cx_live_late_{t}_s0_gatefirst.json"),
        ("late", "first m16", "cx_live_late_{t}_s0_gatefirst_m16.json"),
        ("late", "first m4", "cx_live_late_{t}_s0_gatefirst_m4.json"),
        ("late", "first m1", "cx_live_late_{t}_s0_gatefirst_m1.json"))
BASE_OFF = "cx_live_base_{t}_s0_gateoff.json"
BASE_LIVE = "cx_live_base_{t}_s0.json"


def load(name, task):
    p = C.ROOT / "logs" / name.format(t=task)
    if not p.exists():
        C.log(f"[gate] missing {p.name}")
        return None
    return json.loads(p.read_text())["rows"]


def mcnemar(a, b, key):
    gain = sum(1 for x, y in zip(a, b) if not x[key] and y[key])
    loss = sum(1 for x, y in zip(a, b) if x[key] and not y[key])
    p = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
    return gain, loss, p


def main():
    for task in ("squad", "gsm"):
        base = load(BASE_OFF, task)
        if base is None:
            continue
        n = len(base)
        C.log(f"[gate] {task} n={n} | base(off) loop {sum(int(r['loop']) for r in base)}/{n} "
              f"prefix {sum(r['prefix'] for r in base)}/{n} "
              f"contain {sum(r['contain'] for r in base)}/{n} "
              f"tokens {sum(r['n'] for r in base)/n:.1f}")
        live_base = load(BASE_LIVE, task)
        if live_base is not None:
            same = sum(1 for a, b in zip(live_base, base) if a["text"] == b["text"])
            C.log(f"[gate] {task} identity: base live vs base off identical text {same}/{n}")
        for arm, mode, name in ARMS:
            rows = load(name, task)
            if rows is None or len(rows) != n:
                continue
            if "gen" in rows[0]:
                t0 = sum(1 for a, b in zip(base, rows) if a["gen"][:1] == b["gen"][:1])
                same = sum(1 for a, b in zip(base, rows) if a["gen"] == b["gen"])
            else:
                t0 = same = -1
            C.log(f"[gate] {task:5s} {arm:4s}/{mode:5s} loop {sum(int(r['loop']) for r in rows)}/{n} "
                  f"prefix {sum(r['prefix'] for r in rows)}/{n} "
                  f"contain {sum(r['contain'] for r in rows)}/{n} "
                  f"eos {sum(r['eos'] for r in rows)} "
                  f"tokens {sum(r['n'] for r in rows)/n:.1f} "
                  f"rep4 {sum(r['rep4'] for r in rows)/n:.3f} "
                  f"maxrun {sum(r['run'] for r in rows)/n:.1f} "
                  f"| tok0==base {t0}/{n} seq==base {same}/{n} "
                  f"| mean|a| t0 {sum(r.get('absg0', 0.0) for r in rows)/n:.3f}")
            for key in ("loop", "prefix", "contain"):
                g, l, p = mcnemar(base, rows, key)
                C.log(f"[gate] {task:5s} {arm:4s}/{mode:5s} {key:7s} base "
                      f"{sum(int(r[key]) for r in base):3d} -> "
                      f"{sum(int(r[key]) for r in rows):3d} "
                      f"| +{g} -{l} | McNemar p {p:.2e}")


if __name__ == "__main__":
    main()
