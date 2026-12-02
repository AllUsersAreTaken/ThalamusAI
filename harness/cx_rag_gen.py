"""Level 9b: does the sorting/cue swing survive real decoding?

Greedy generation (4 new tokens, no sampling) on the same 120 memos, arms A-D from
cx_rag.py.  Scored by exact match of the emitted text against the updated value,
and by whether the emitted text instead carries the stale value.  Compared with the
logit-gap accuracy already in the rag table.

python harness/cx_rag_gen.py
"""

from __future__ import annotations

import re
import sqlite3

from scipy.stats import binomtest

import cx_common as C
from cx_rag import build

ARMS = ("A_unsorted_nocue", "B_sorted_nocue", "C_unsorted_cue", "D_sorted_cue")


def norm(s):
    s = s.strip().lower()
    s = re.sub(r"^[\s\"'\[(]+", "", s)
    s = re.sub(r"[^a-z ].*$", "", s)
    return s.strip()


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - h) / d, (c + h) / d)


def main():
    tok, model = C.load_model()
    ents = build(tok, 120)
    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS rag_gen")
    con.execute("CREATE TABLE rag_gen (arm TEXT, memo INT, em INT, stale_hit INT, gen TEXT)")
    res = {a: [] for a in ARMS}
    for a in ARMS:
        items = [e for e in ents if e["task"] == a]
        for e in items:
            ids = C.torch.tensor([e["ids"]], device="cuda")
            with C.torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=C.torch.ones_like(ids),
                                     max_new_tokens=4, do_sample=False,
                                     pad_token_id=C.EOS, eos_token_id=C.EOS)
            text = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
            g = norm(text)
            em = int(g.startswith(norm(e["answer"])) and g != "")
            sh = int(g.startswith(norm(e["stale"])) and g != "")
            res[a].append((em, sh))
            con.execute("INSERT INTO rag_gen VALUES (?,?,?,?,?)", (a, e["memo"], em, sh, text[:40]))
        k = sum(x[0] for x in res[a])
        lo, hi = wilson(k, len(res[a]))
        C.log(f"[gen] {a:18s} EM {k}/{len(res[a])} = {k/len(res[a]):.2f} [{lo:.2f},{hi:.2f}] "
              f"stale-hit {sum(x[1] for x in res[a])}")

    con.execute("CREATE TABLE IF NOT EXISTS rag_gen_pairs (a TEXT, b TEXT, up INT, dn INT, p REAL)")
    for a, b in (("A_unsorted_nocue", "B_sorted_nocue"), ("A_unsorted_nocue", "C_unsorted_cue"),
                 ("B_sorted_nocue", "D_sorted_cue"), ("C_unsorted_cue", "D_sorted_cue"),
                 ("A_unsorted_nocue", "D_sorted_cue")):
        ma = [x[0] for x in res[a]]
        mb = [x[0] for x in res[b]]
        up = sum(1 for x, y in zip(ma, mb) if x == 0 and y == 1)
        dn = sum(1 for x, y in zip(ma, mb) if x == 1 and y == 0)
        p = binomtest(min(up, dn), up + dn, 0.5).pvalue if up + dn else 1.0
        con.execute("INSERT INTO rag_gen_pairs VALUES (?,?,?,?,?)", (a, b, up, dn, float(p)))
        C.log(f"[gen-pair] {a:16s} -> {b:16s} flips +{up}/-{dn} p={p:.2g}")
    con.commit()
    C.log("[gen] done")


if __name__ == "__main__":
    main()
