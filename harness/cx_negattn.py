"""Does the negation answer-position head actually look at the negator?

cx_negautopsy.py shows that ablating certain heads' writes at the answer position
moves the Yes/No margin for negation and not for factual or override. The natural
reading is that those heads read the polarity token. That is an inference from
position alone, so this measures the attention instead: how much weight each head
gives from the answer position to the flipped token, and where that weight sits
against the other positions in the same row.

table neg_attn (family, layer, head, a_flip, a_self, a_max, frac_flip, rank_flip)

python harness/cx_negattn.py [--families negation,factual,override]
"""

from __future__ import annotations

import sqlite3

import torch

import cx_common as C
import cx_atlas12 as A


@torch.no_grad()
def main():
    fams = (C.next_arg("--families") or "negation,factual,override").split(",")
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = A.load_pairs(con, tok)
    con.execute("DROP TABLE IF EXISTS neg_attn")
    con.execute("CREATE TABLE neg_attn (family TEXT, layer INT, head INT, a_flip REAL, a_self REAL, "
                "a_max REAL, frac_flip REAL, rank_flip INT)")
    # second table: the whole attention-from-position grid for the flipped token, so the
    # relay (which positions read the negator, and when) is measured rather than inferred
    con.execute("DROP TABLE IF EXISTS neg_relay")
    con.execute("CREATE TABLE neg_relay (family TEXT, layer INT, head INT, from_pos INT, "
                "a_flip REAL, share REAL, is_self INT)")
    for fam in fams:
        if fam not in pairs:
            continue
        b = A.C.Batch(pairs[fam])
        ar = b.ar
        flip_t = torch.tensor([e["flip"] for e in pairs[fam]], device="cuda")
        with torch.no_grad():
            out = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False, output_attentions=True)
        att = torch.stack(out.attentions)  # (L,B,H,T,T)
        rows = []
        for l in range(C.L):
            a = att[l][ar, :, b.last, :]           # (B,H,T) rows from the answer position
            a_flip = a[ar, :, flip_t]              # (B,H)
            a_self = a[ar, :, b.last]
            a_max = a.max(-1).values
            srt = a.argsort(-1, descending=True)
            rank = (srt == flip_t[:, None, None]).float().argmax(-1) + 1
            tot = a.sum(-1) + 1e-12
            for h in range(C.H):
                rows.append((fam, l, h, float(a_flip[:, h].mean()), float(a_self[:, h].mean()),
                             float(a_max[:, h].mean()), float((a_flip[:, h] / tot[:, h]).mean()),
                             int(rank[:, h].float().mean().round())))
        con.executemany("INSERT INTO neg_attn VALUES (?,?,?,?,?,?,?,?)", rows)
        relay = []
        for l in range(C.L):
            a = att[l][ar]                      # (B,H,T,T)
            denom = a.sum(-1, keepdim=True) + 1e-12
            share = (a / denom)                 # attention share per row
            for p in range(b.T):
                a_flip = share[:, :, p, flip_t]  # (B,H)
                for h in range(C.H):
                    relay.append((fam, l, h, p, float(a_flip[:, h].mean()),
                                  float(a_flip[:, h].mean()), int(p == int(flip_t[0]))))
        con.executemany("INSERT INTO neg_relay VALUES (?,?,?,?,?,?,?)", relay)
        con.commit()
        for l in range(C.L):
            sub = [r for r in relay if r[1] == l and r[3] != int(flip_t[0])]
            if not sub:
                continue
            best = max(sub, key=lambda r: r[4])
            if l % 2 == 0 or best[4] > 0.05:
                C.log(f"[relay] {fam} L{l:2d}: strongest read of the flip token from position "
                      f"{best[3]} by L{l}H{best[2]} share {best[4]:.2f}")
        top = sorted(rows, key=lambda r: -r[6])[:5]
        C.log(f"[attn] {fam}: top ans->flip share " + ", ".join(
            f"L{r[1]}H{r[2]} {r[6]:.2f} (rank{r[7]})" for r in top))
        C.log(f"[attn] {fam}: flip position is the top-attended position for "
              f"{sum(1 for r in rows if r[7] == 1)} of {len(rows)} heads")
    C.log(f"[attn] done -> {C.DB}")


if __name__ == "__main__":
    main()
