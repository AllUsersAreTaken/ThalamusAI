"""Print the connectome atlas summary straight out of sqlite."""

from __future__ import annotations

import sqlite3
import sys

import cx_common as C


def have(con, t):
    return con.execute("select count(*) from sqlite_master where name=?", (t,)).fetchone()[0] > 0


def main():
    con = sqlite3.connect(str(C.DB))
    print(f"db {C.DB} {C.DB.stat().st_size/1e6:.1f} MB")
    for t in [r[0] for r in con.execute("select name from sqlite_master where type='table'")]:
        print(f"  {t:14s} {con.execute(f'select count(*) from {t}').fetchone()[0]:8d}")

    if have(con, "task_metric"):
        print("\nper-prompt metric (target - foil, nats):")
        for r in con.execute("select prompt, task, round(metric,3), substr(prompt_text,1,52) from task_metric order by prompt"):
            print(f"  {r[0]:2d} {r[1]:12s} {r[2]:7.3f}  {r[3]}")

    if have(con, "head_dla"):
        print("\ntop 8 heads per task by mean DLA:")
        for (task,) in con.execute("select distinct task from head_dla order by task"):
            rows = con.execute(
                "select layer, head, round(avg(dla),3) from head_dla where task=? group by layer,head order by avg(dla) desc limit 8",
                (task,),
            ).fetchall()
            print(f"  {task:12s} " + " ".join(f"L{l}H{h}:{v:+.2f}" for l, h, v in rows))

    if have(con, "head_ablate"):
        print("\ntop 8 heads by causal mean-ablation |delta| (all tasks):")
        rows = con.execute(
            "select layer, head, round(avg(abs(delta)),3), round(avg(delta),3) from head_ablate group by layer,head order by avg(abs(delta)) desc limit 8"
        ).fetchall()
        for l, h, a, d in rows:
            print(f"  L{l:2d}H{h:2d}  |d| {a:.3f}  signed {d:+.3f}")

    if have(con, "head_attn"):
        print("\nattention outliers:")
        for name, col in [("sink0", "sink0"), ("prev", "prev"), ("induction", "induction"), ("entropy", "entropy")]:
            rows = con.execute(f"select layer, head, round({col},3) from head_attn order by {col} desc limit 4").fetchall()
            print(f"  {name:10s} " + " ".join(f"L{l}H{h}:{v}" for l, h, v in rows))
        rows = con.execute("select layer, head, round(entropy,3) from head_attn order by entropy asc limit 4").fetchall()
        print("  low-entropy " + " ".join(f"L{l}H{h}:{v}" for l, h, v in rows))

    if have(con, "heads_static"):
        print("\ncopy/anti-copy heads (OV, 256 random token identities):")
        for r in con.execute("select layer,head,round(copy_top1,2),round(copy_rank,0) from heads_static order by copy_top1 desc limit 6"):
            print(f"  copy   L{r[0]}H{r[1]} top1 {r[2]} rank {r[3]}")
        for r in con.execute("select layer,head,round(copy_top1,2),round(copy_rank,0) from heads_static order by copy_top1 asc limit 4"):
            print(f"  anti   L{r[0]}H{r[1]} top1 {r[2]} rank {r[3]}")

    if have(con, "neuron_ctrl"):
        print("\nneuron clamping (top 200 vs random 200):")
        for task, k, n, s, m in con.execute("select task,kind,n,sum_delta,mean_delta from neuron_ctrl where kind!='random_abs' order by task,kind"):
            print(f"  {task:12s} {k:7s} n={n:3d} sum {s:+.3f} mean {m:+.4f}")
        rows = con.execute(
            "select task, sum(delta), count(*), sum(case when abs(delta)>0.01 then 1 else 0 end) from neuron_task group by task"
        ).fetchall()
        print("  exact single-neuron clamp of the top 200 (sum delta, #|d|>0.01):")
        for t, s, n, c in rows:
            print(f"  {t:12s} sum {s:+.3f} of {n}  causal {c}")

    if have(con, "neuron_health"):
        d1 = con.execute("select sum(dead_1e6), sum(dead_1e3) from neuron_health").fetchone()
        print(f"\ndead capacity over 1536 wiki tokens: {d1[0]} of {C.L*C.I} at |a|<1e-6, {d1[1]} at <1e-3")

    if have(con, "surgery"):
        print("\nsurgery:")
        for r in con.execute("select kind, name, round(ppl_delta,4), round(task_delta,3), note from surgery"):
            print(f"  {r[0]:8s} {r[1]:24s} ppl {r[2]:+.4f} task {r[3]:+.3f} {r[4]}")

    print(f"\nmeta: {dict(con.execute('select * from meta').fetchall())}")


if __name__ == "__main__":
    main()
