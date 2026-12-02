"""Paired stats for Part 19's live decode: every arm against the frozen model.

Reads the logs/cx_live_{arm}_{task}_s0.json files written by cx_live.py, so it
measures exactly the runs that were printed, not a re-run.

python harness/analyze_live.py
"""

from __future__ import annotations

import json

from scipy.stats import binomtest

import cx_common as C

ARMS = ("mid", "late", "full", "switch")


def load(arm, task):
    p = C.ROOT / "logs" / f"cx_live_{arm}_{task}_s0.json"
    return json.loads(p.read_text())["rows"] if p.exists() else None


def main():
    for task in ("squad", "gsm"):
        base = load("base", task)
        if base is None:
            continue
        C.log(f"[paired] {task} n={len(base)} base prefix "
              f"{sum(r['prefix'] for r in base)}/{len(base)}")
        for arm in ARMS:
            rows = load(arm, task)
            if rows is None or len(rows) != len(base):
                continue
            for key in ("prefix", "contain"):
                b = [r[key] for r in base]
                a = [r[key] for r in rows]
                gain = sum(1 for x, y in zip(b, a) if not x and y)
                loss = sum(1 for x, y in zip(b, a) if x and not y)
                p = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
                C.log(f"[paired] {task:5s} {arm:6s} {key:7s} base {sum(b):3d} -> {sum(a):3d} "
                      f"| +{gain} -{loss} | McNemar p {p:.2e}")
            C.log(f"[paired] {task:5s} {arm:6s} mean gen tokens "
                  f"{sum(r['n'] for r in rows)/len(rows):.1f} eos {sum(r['eos'] for r in rows)}"
                  f"/{len(rows)} loop {sum(r['loop'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
