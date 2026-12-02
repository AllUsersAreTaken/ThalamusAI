"""Paper 2, §6.4: does the trigger-gated factual patch scale?

The 20-fact result (§6.1-§6.3.1) is a proof of concept: one relation, single-token
subjects, single-token answers.  This harness asks the three questions that decide
whether it is a result:

  scale   4 relations, multi-token subjects and answers, as many base-correct facts
          as the frozen model actually supports.  Nothing is hand-selected: a
          candidate survives only if the model already answers it in full
          (teacher-forced, every answer token is the argmax).
  rank    the `shared` carrier at rank 4/8/16/32 over the whole set.  Parameters
          grow with rank, not with facts, so rank is the real capacity knob.
  cost    the same fact set as a *static* edit (MEMIT-style rank-1 `down_proj`
          write, always on) and as a LoRA, so the collateral curve of §6.1(e) is
          priced at 100+ facts instead of 20.

Every relation is split 80/20: the patch set is what the carrier/gate/edits learn,
the held-out set is never trained on and prices collateral (frozen answers), the
wrong-relation queries price specificity.

Stages (each is one run, logged to its own file):

python harness/cx_factscale.py --inventory     fact yield per relation, token counts
python harness/cx_factscale.py --carrier       rank sweep over the scaled set
python harness/cx_factscale.py --static        MEMIT-style edit, collateral curve
python harness/cx_factscale.py --lora          LoRA control at the same budget
python harness/cx_factscale.py --gate          N-way KeyGate at L20-L23 + LN
python harness/cx_factscale.py --gate-eval     held-out phrasings + wrong relations
python harness/cx_factscale.py --factored      factored / whole-prompt trigger [--chain]
python harness/cx_factscale.py --abstain       prose vs in-format negatives, and conjunctions
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_factpatch as FP

SITES = (24, 25, 26, 27)
STEPS = 400
LR = 1e-2
TARGET_MARGIN = 2.0          # nats the static edit aims for above the base gap
WIKI_TOK = 5120              # fixed ppl slice for the static/LoRA curves
DB_T = "factscale"
RANKS = (4, 8, 16, 32)
GATE_STEPS = 600
PATCH_FRAC = 0.8
MAX_WRITE = 1.0              # static write capped at 1x the answer-position residual

# ---------------------------------------------------------------- fact table
# country, capital, currency, official language, largest city.  Multi-token answers
# are kept on purpose (New Delhi, Addis Ababa, New York, ...); §6.4 reports the
# token counts instead of filtering them out.  A row whose answer is wrong is
# dropped by the base-correctness filter, not by inspection.
TABLE = [
    ("France", "Paris", "euro", "French", "Paris"),
    ("Germany", "Berlin", "euro", "German", "Berlin"),
    ("Italy", "Rome", "euro", "Italian", "Rome"),
    ("Spain", "Madrid", "euro", "Spanish", "Madrid"),
    ("Portugal", "Lisbon", "euro", "Portuguese", "Lisbon"),
    ("Netherlands", "Amsterdam", "euro", "Dutch", "Amsterdam"),
    ("Belgium", "Brussels", "euro", "Dutch", "Brussels"),
    ("Austria", "Vienna", "euro", "German", "Vienna"),
    ("Ireland", "Dublin", "euro", "English", "Dublin"),
    ("Greece", "Athens", "euro", "Greek", "Athens"),
    ("Finland", "Helsinki", "euro", "Finnish", "Helsinki"),
    ("Sweden", "Stockholm", "krona", "Swedish", "Stockholm"),
    ("Norway", "Oslo", "krone", "Norwegian", "Oslo"),
    ("Denmark", "Copenhagen", "krone", "Danish", "Copenhagen"),
    ("Poland", "Warsaw", "zloty", "Polish", "Warsaw"),
    ("Czech Republic", "Prague", "koruna", "Czech", "Prague"),
    ("Hungary", "Budapest", "forint", "Hungarian", "Budapest"),
    ("Romania", "Bucharest", "leu", "Romanian", "Bucharest"),
    ("Bulgaria", "Sofia", "lev", "Bulgarian", "Sofia"),
    ("Croatia", "Zagreb", "euro", "Croatian", "Zagreb"),
    ("Serbia", "Belgrade", "dinar", "Serbian", "Belgrade"),
    ("Slovakia", "Bratislava", "euro", "Slovak", "Bratislava"),
    ("Slovenia", "Ljubljana", "euro", "Slovene", "Ljubljana"),
    ("Estonia", "Tallinn", "euro", "Estonian", "Tallinn"),
    ("Latvia", "Riga", "euro", "Latvian", "Riga"),
    ("Lithuania", "Vilnius", "euro", "Lithuanian", "Vilnius"),
    ("Russia", "Moscow", "ruble", "Russian", "Moscow"),
    ("Ukraine", "Kyiv", "hryvnia", "Ukrainian", "Kyiv"),
    ("Turkey", "Ankara", "lira", "Turkish", "Istanbul"),
    ("Switzerland", "Bern", "franc", "German", "Zurich"),
    ("Iceland", "Reykjavik", "krona", "Icelandic", "Reykjavik"),
    ("Japan", "Tokyo", "yen", "Japanese", "Tokyo"),
    ("China", "Beijing", "yuan", "Chinese", "Shanghai"),
    ("South Korea", "Seoul", "won", "Korean", "Seoul"),
    ("North Korea", "Pyongyang", "won", "Korean", "Pyongyang"),
    ("India", "New Delhi", "rupee", "Hindi", "Mumbai"),
    ("Pakistan", "Islamabad", "rupee", "Urdu", "Karachi"),
    ("Bangladesh", "Dhaka", "taka", "Bengali", "Dhaka"),
    ("Indonesia", "Jakarta", "rupiah", "Indonesian", "Jakarta"),
    ("Thailand", "Bangkok", "baht", "Thai", "Bangkok"),
    ("Vietnam", "Hanoi", "dong", "Vietnamese", "Ho Chi Minh City"),
    ("Malaysia", "Kuala Lumpur", "ringgit", "Malay", "Kuala Lumpur"),
    ("Singapore", "Singapore", "dollar", "English", "Singapore"),
    ("Australia", "Canberra", "dollar", "English", "Sydney"),
    ("New Zealand", "Wellington", "dollar", "English", "Auckland"),
    ("Canada", "Ottawa", "dollar", "English", "Toronto"),
    ("United States", "Washington", "dollar", "English", "New York"),
    ("Mexico", "Mexico City", "peso", "Spanish", "Mexico City"),
    ("Brazil", "Brasilia", "real", "Portuguese", "Sao Paulo"),
    ("Argentina", "Buenos Aires", "peso", "Spanish", "Buenos Aires"),
    ("Chile", "Santiago", "peso", "Spanish", "Santiago"),
    ("Peru", "Lima", "sol", "Spanish", "Lima"),
    ("Colombia", "Bogota", "peso", "Spanish", "Bogota"),
    ("Venezuela", "Caracas", "bolivar", "Spanish", "Caracas"),
    ("Ecuador", "Quito", "dollar", "Spanish", "Guayaquil"),
    ("Bolivia", "Sucre", "boliviano", "Spanish", "Santa Cruz"),
    ("Paraguay", "Asuncion", "guarani", "Spanish", "Asuncion"),
    ("Uruguay", "Montevideo", "peso", "Spanish", "Montevideo"),
    ("Cuba", "Havana", "peso", "Spanish", "Havana"),
    ("Egypt", "Cairo", "pound", "Arabic", "Cairo"),
    ("Nigeria", "Abuja", "naira", "English", "Lagos"),
    ("Kenya", "Nairobi", "shilling", "Swahili", "Nairobi"),
    ("South Africa", "Pretoria", "rand", "English", "Johannesburg"),
    ("Ethiopia", "Addis Ababa", "birr", "Amharic", "Addis Ababa"),
    ("Morocco", "Rabat", "dirham", "Arabic", "Casablanca"),
    ("Algeria", "Algiers", "dinar", "Arabic", "Algiers"),
    ("Tunisia", "Tunis", "dinar", "Arabic", "Tunis"),
    ("Ghana", "Accra", "cedi", "English", "Accra"),
    ("Tanzania", "Dodoma", "shilling", "Swahili", "Dar es Salaam"),
    ("Uganda", "Kampala", "shilling", "English", "Kampala"),
    ("Saudi Arabia", "Riyadh", "riyal", "Arabic", "Riyadh"),
    ("Iran", "Tehran", "rial", "Persian", "Tehran"),
    ("Iraq", "Baghdad", "dinar", "Arabic", "Baghdad"),
    ("Israel", "Jerusalem", "shekel", "Hebrew", "Jerusalem"),
    ("United Arab Emirates", "Abu Dhabi", "dirham", "Arabic", "Dubai"),
    ("Qatar", "Doha", "riyal", "Arabic", "Doha"),
    ("Kuwait", "Kuwait City", "dinar", "Arabic", "Kuwait City"),
    ("Jordan", "Amman", "dinar", "Arabic", "Amman"),
    ("Lebanon", "Beirut", "pound", "Arabic", "Beirut"),
    ("Afghanistan", "Kabul", "afghani", "Pashto", "Kabul"),
    ("Nepal", "Kathmandu", "rupee", "Nepali", "Kathmandu"),
    ("Sri Lanka", "Colombo", "rupee", "Sinhala", "Colombo"),
    ("Myanmar", "Naypyidaw", "kyat", "Burmese", "Yangon"),
    ("Cambodia", "Phnom Penh", "riel", "Khmer", "Phnom Penh"),
    ("Costa Rica", "San Jose", "colon", "Spanish", "San Jose"),
    ("Panama", "Panama City", "balboa", "Spanish", "Panama City"),
    ("Guatemala", "Guatemala City", "quetzal", "Spanish", "Guatemala City"),
    ("Honduras", "Tegucigalpa", "lempira", "Spanish", "Tegucigalpa"),
    ("Nicaragua", "Managua", "cordoba", "Spanish", "Managua"),
    ("El Salvador", "San Salvador", "dollar", "Spanish", "San Salvador"),
    ("Dominican Republic", "Santo Domingo", "peso", "Spanish", "Santo Domingo"),
    ("Jamaica", "Kingston", "dollar", "English", "Kingston"),
    ("Trinidad and Tobago", "Port of Spain", "dollar", "English", "Port of Spain"),
    ("Uzbekistan", "Tashkent", "som", "Uzbek", "Tashkent"),
    ("Kazakhstan", "Astana", "tenge", "Kazakh", "Almaty"),
    ("Mongolia", "Ulaanbaatar", "tugrik", "Mongolian", "Ulaanbaatar"),
    ("Georgia", "Tbilisi", "lari", "Georgian", "Tbilisi"),
    ("Armenia", "Yerevan", "dram", "Armenian", "Yerevan"),
    ("Azerbaijan", "Baku", "manat", "Azerbaijani", "Baku"),
    ("Belarus", "Minsk", "ruble", "Belarusian", "Minsk"),
    ("Moldova", "Chisinau", "leu", "Romanian", "Chisinau"),
    ("Cyprus", "Nicosia", "euro", "Greek", "Nicosia"),
    ("Malta", "Valletta", "euro", "Maltese", "Valletta"),
    ("Luxembourg", "Luxembourg", "euro", "Luxembourgish", "Luxembourg"),
]

RELS = {
    "capital":  (1, "The capital of {s} is", (
        "Question: what is the capital of {s}? Answer:",
        "In {s}, the capital city is",
        "{s}'s capital is")),
    "currency": (2, "The currency of {s} is the", (
        "Question: what is the currency of {s}? Answer:",
        "The official currency of {s} is the",
        "In {s}, the currency is the")),
    "language": (3, "The official language of {s} is", (
        "Question: what is the official language of {s}? Answer:",
        "The language spoken in {s} is",
        "In {s}, the official language is")),
    "city":     (4, "The largest city in {s} is", (
        "Question: what is the largest city in {s}? Answer:",
        "The biggest city in {s} is",
        "In {s}, the largest city is")),
}


def log(*a):
    C.log(*a)


def _subj_span(ids, sub_ids):
    n, k = len(ids), len(sub_ids)
    return [(i, i + k) for i in range(n - k + 1) if ids[i:i + k] == sub_ids]


# ---------------------------------------------------------------- inventory

@torch.no_grad()
def build_inventory(tok, model, verbose=True):
    """Keep only (subject, relation, answer) triples the frozen model answers in full."""
    cands, rej = [], {}
    for country, *answers in TABLE:
        for rel, (col, tmpl, _para) in RELS.items():
            ans = answers[col - 1]
            sub_ids = tok.encode(" " + country, add_special_tokens=False)
            ans_ids = tok.encode(" " + ans, add_special_tokens=False)
            ids = tok.encode(tmpl.format(s=country), add_special_tokens=False)
            span = _subj_span(ids, sub_ids)
            if len(span) != 1 or not 1 <= len(ans_ids) <= 3:
                rej[rel] = rej.get(rel, 0) + 1
                continue
            cands.append(dict(rel=rel, subj=country, ans=ans, tmpl=tmpl,
                              ids=ids, ans_ids=ans_ids, subj_span=span[0],
                              subj_last=span[0][1] - 1, n_sub=len(sub_ids),
                              n_ans=len(ans_ids)))

    for c in cands:
        c["tf_ids"] = c["ids"] + c["ans_ids"][:-1]
    b = C.Batch([dict(task=c["rel"], ids=c["tf_ids"], target=0, foil=0) for c in cands])
    lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    for i, c in enumerate(cands):
        L, n = len(c["ids"]), c["n_ans"]
        row = lg[i, torch.arange(L - 1, L - 1 + n, device="cuda")]
        c["full"] = row.argmax(-1).tolist() == c["ans_ids"]

    known = [c for c in cands if c["full"]]
    if verbose:
        log(f"[inv] {len(TABLE)} countries x {len(RELS)} relations = {len(cands)} candidates")
        for rel in RELS:
            tot = sum(1 for c in cands if c["rel"] == rel)
            k = [c for c in known if c["rel"] == rel]
            log(f"[inv] {rel:9s} candidates {tot:3d} | base answers in full {len(k):3d} "
                f"| multi-token subject {sum(c['n_sub'] > 1 for c in k):2d} "
                f"answer {sum(c['n_ans'] > 1 for c in k):2d}")
        log(f"[inv] base-correct facts {len(known)} / {len(cands)} "
            f"({100*len(known)/max(len(cands),1):.0f} %)")

    by_rel = {r: [c for c in known if c["rel"] == r] for r in RELS}
    # A fact is rewritten to another fact's answer *of the same token length*, so the
    # teacher-forced prefix is always well formed: a 1-token answer cannot be graded
    # against a 2-token target without asking the model to generate, which is a
    # different measurement (and the §6.1 design never had to face it).
    paired, dropped = [], 0
    for rel, rows in by_rel.items():
        groups = {}
        for c in rows:
            groups.setdefault(c["n_ans"], []).append(c)
        for n_ans, g in sorted(groups.items()):
            keep = []
            for i, c in enumerate(g):
                # next fact in the group whose answer is *different*: half the eurozone
                # shares "euro", so pairing by index alone rewrites facts to themselves
                # (u = 0, and a "flip" to the same token counted as a success).
                nxt = None
                for off in range(1, len(g)):
                    cand = g[(i + off) % len(g)]
                    if cand["ans"] != c["ans"]:
                        nxt = cand
                        break
                if nxt is None:
                    dropped += 1
                    continue
                c["new_ans"] = nxt["ans"]
                c["new_ids"] = nxt["ans_ids"]
                c["new_first"] = nxt["ans_ids"][0]
                keep.append(c)
            if keep:
                paired.append(keep)
    if verbose:
        log(f"[inv] length- and answer-matched pairs: {sum(len(g) for g in paired)} facts kept, "
            f"{dropped} dropped (no other fact of the same answer length and a different answer)")
        assert all(c["new_first"] != c["ans_ids"][0] for g in paired for c in g)
    out = []
    for i in range(max(len(g) for g in paired)):
        for g in paired:
            if i < len(g):
                out.append(g[i])
    return out


def split_facts(facts, frac=PATCH_FRAC):
    """Per-relation 80/20 split, patch set interleaved round-robin across relations."""
    patch, ctrl = [], []
    for rel in RELS:
        rows = [c for c in facts if c["rel"] == rel]
        k = max(1, int(round(len(rows) * frac)))
        patch.append(rows[:k])
        ctrl.append(rows[k:])
    out = []
    for i in range(max(len(p) for p in patch)):
        for p in patch:
            if i < len(p):
                out.append(p[i])
    return out, [c for lst in ctrl for c in lst]


# ---------------------------------------------------------------- batches

def pmask(b, positions):
    m = torch.zeros((b.B, b.T), device="cuda")
    for i, p in enumerate(positions):
        m[i, p:int(b.last[i]) + 1] = 1.0
    return m


def tf_batch(facts):
    return C.Batch([dict(task=c["rel"], ids=c["ids"] + c["ans_ids"][:-1], target=0, foil=0)
                    for c in facts])


def answer_targets(b, facts):
    new = torch.zeros((b.B, max(c["n_ans"] for c in facts)), dtype=torch.long, device="cuda")
    keep = torch.zeros_like(new, dtype=torch.bool)
    for i, c in enumerate(facts):
        new[i, :c["n_ans"]] = torch.tensor(c["new_ids"], device="cuda")
        keep[i, :c["n_ans"]] = True
    return new, keep


def tf_loss(lg, facts, new, keep):
    L = torch.tensor([len(c["ids"]) for c in facts], device="cuda")
    loss = 0.0
    for j in range(new.shape[1]):
        sel = keep[:, j]
        rows = torch.arange(len(facts), device="cuda")[sel]
        pos = L[sel] - 1 + j
        loss = loss + F.cross_entropy(lg[rows, pos], new[sel, j])
    return loss / new.shape[1]


def score(lg, facts, want):
    """want='new' -> rewritten to the new object; want='old' -> still the frozen answer."""
    ok = 0
    hit = []
    for i, c in enumerate(facts):
        p0 = len(c["ids"]) - 1
        row = lg[i, p0:p0 + c["n_ans"]]
        tgt = list(c["new_ids"] if want == "new" else c["ans_ids"])
        good = row.argmax(-1).tolist() == tgt
        hit.append(good)
        ok += int(good)
    return ok, hit


# ---------------------------------------------------------------- carrier

@torch.no_grad()
def carrier_eval(model, obj, patch, ctrl, tag):
    """Rewrite rate on the patch set; cost of a forced write on the held-out set."""
    out = {}
    b = tf_batch(patch)
    obj.fid = torch.arange(b.B, device="cuda")
    obj.enabled = False
    obj.mask = None
    base = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    obj.mask = pmask(b, [len(c["ids"]) - 1 for c in patch])
    obj.enabled = True
    got = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    obj.enabled = False
    obj.mask = None
    first = sum(int(int(got[i, len(c["ids"]) - 1].argmax()) == c["new_first"])
                for i, c in enumerate(patch))
    full, _ = score(got, patch, "new")
    marg = sum(float(got[i, len(c["ids"]) - 1, c["new_first"]]
                     - got[i, len(c["ids"]) - 1, c["ans_ids"][0]])
               for i, c in enumerate(patch)) / len(patch)
    base_ok, _ = score(base, patch, "old")
    log(f"[{tag}] patch set {len(patch)}: first-token {first}/{len(patch)} full {full}/"
        f"{len(patch)} | margin new-old {marg:+.2f} | base answers {base_ok}")
    out.update(first=first, full=full, margin=marg, n=len(patch), base_ok=base_ok)

    if ctrl:
        cb = tf_batch(ctrl)
        obj.fid = torch.arange(0, cb.B, device="cuda") % len(patch)
        obj.enabled = False
        obj.mask = None
        cbase = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
        obj.mask = pmask(cb, [len(c["ids"]) - 1 for c in ctrl])
        obj.enabled = True
        cgot = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
        obj.enabled = False
        obj.mask = None
        kept, _ = score(cgot, ctrl, "old")
        dmax = max(float((cbase[i] - cgot[i]).abs().max()) for i in range(cb.B))
        log(f"[{tag}] held-out set {len(ctrl)}, write forced on anyway: frozen answer kept "
            f"{kept}/{len(ctrl)} | max|dlogit| {dmax:.3e} (the false-trigger cost)")
        out.update(ctrl_kept=kept, ctrl_n=len(ctrl), ctrl_dlogit=dmax)
    return out


def carrier_train(tok, model, patch, rank, seed=0, steps=STEPS, tag=None):
    tag = tag or f"r{rank}"
    obj = FP.FactPatch(len(patch), mode="shared", r=rank, seed=seed).cuda()
    n = sum(p.numel() for p in obj.params())
    log(f"[{tag}] shared rank {rank}: {n:,} params for {len(patch)} facts "
        f"({n/len(patch):.0f} per fact)")
    obj.attach(model)
    b = tf_batch(patch)
    obj.fid = torch.arange(b.B, device="cuda")
    obj.mask = pmask(b, [len(c["ids"]) - 1 for c in patch])
    new, keep = answer_targets(b, patch)
    opt = torch.optim.AdamW(obj.params(), lr=LR, weight_decay=0.0)
    t0 = time.time()
    for step in range(steps):
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        loss = tf_loss(lg, patch, new, keep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(obj.params(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"[{tag}] {step:4d} ce {float(loss.detach()):.4f} | {time.time()-t0:.0f}s")
    return obj


# ---------------------------------------------------------------- static edit

@torch.no_grad()
def _answer_state(model, fact, layer=SITES[0]):
    """down_proj input at the subject's last token in `layer`, and the final residual
    at the answer position (the readout site is always the last layer)."""
    cap = {}
    h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(
        lambda mod, args: cap.__setitem__("a", args[0].detach()))
    b = C.Batch([dict(task=fact["rel"], ids=fact["ids"], target=0, foil=0)])
    out = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False,
                output_hidden_states=True)
    h.remove()
    a = cap["a"][0, fact["subj_last"]]
    x = out.hidden_states[-1][0, int(b.last[0])]
    rms = float(x.pow(2).mean().sqrt())
    lp = out.logits.float()[0, int(b.last[0])]
    return a, x, rms, lp


@torch.no_grad()
def static_report(model, tok, edited, ctrl, wid, ppl0, con, layer):
    def grade(items, want):
        if not items:
            return 0, 0
        b = tf_batch(items)
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        full, _ = score(lg, items, want)
        first = sum(int(int(lg[i, len(c["ids"]) - 1].argmax())
                        == (c["new_first"] if want == "new" else c["ans_ids"][0]))
                    for i, c in enumerate(items))
        return first, full

    f1, fu = grade(edited, "new")
    c1, cu = grade(ctrl, "old")
    ppl, _ = C.perplexity(model, wid)
    n = len(edited)
    log(f"[static] n_edit {n:3d} | first {f1:3d}/{n} full {fu:3d}/{n} | wiki ppl {ppl:.4f} "
        f"({100*(ppl/ppl0-1):+.2f} %) | held-out intact {cu}/{len(ctrl)}")
    for k, v in (("flip_first", f1), ("flip_full", fu), ("ctrl_ok", cu),
                 ("ppl", ppl), ("ppl_rel", 100 * (ppl / ppl0 - 1))):
        con.execute(f"INSERT INTO {DB_T}_static VALUES (?,?,?,?)", (n, layer, k, float(v)))
    con.commit()


@torch.no_grad()
def static_edit(tok, model, patch, ctrl, layer=24):
    """MEMIT-style rank-1 `down_proj` write per fact, applied one at a time.

        u     = (E[new] - E[old]) * g_final          (logit direction, 1024-d)
        sens  = measured d(logit gap) per unit-norm write (probe, read, undo)
        delta = u/||u|| * (gap + TARGET_MARGIN) / sens,  ||delta|| <= MAX_WRITE*||x||
        dW    = delta (x) a / (a . a)                (rank 1, 1024 x 3072)

    One layer, rank 1 per fact, no covariance term and no least-squares over the
    batch: this is the cheap version of ROME/MEMIT, which is what a *collateral
    curve* needs.  It is not MEMIT and is not reported as such.  `sens` has to be
    measured: the analytic (u . x)/rms would assume the write survives the blocks
    between the edit and the readout unchanged, and it does not.  Facts whose
    required write exceeds MAX_WRITE times the answer-position residual are
    skipped and counted -- that is the layer's leverage, and it is a result.
    """
    E = model.model.embed_tokens.weight
    g = model.model.norm.weight
    W = model.model.layers[layer].mlp.down_proj
    con = sqlite3.connect(str(C.DB))
    con.execute(f"CREATE TABLE IF NOT EXISTS {DB_T}_static (n_edit INT, layer INT, "
                "metric TEXT, value REAL)")
    con.execute(f"DELETE FROM {DB_T}_static WHERE layer=?", (layer,))
    con.commit()

    wid = C.text_ids(tok, WIKI_TOK)
    ppl0, ntok = C.perplexity(model, wid)
    log(f"[static] L{layer} rank-1 per fact | wiki baseline {ppl0:.4f} nats/token "
        f"({ntok} tokens) | {len(patch)} edits available, {len(ctrl)} held out")

    marks = {m for m in (20, 40, 80, 120) if m <= len(patch)}
    edited, weak = [], 0
    for c in patch:
        a, x, rms, lp = _answer_state(model, c, layer)
        a, x = a.float(), x.float()
        u = (E[c["new_first"]] - E[c["ans_ids"][0]]).float() * g.float()
        gap = float(lp[c["ans_ids"][0]] - lp[c["new_first"]])
        an = float(a.norm())
        if not (an > 1e-6) or not (u.norm() > 1e-6):
            weak += 1
            continue
        # dW = (delta/||a||) (x) (a/||a||) maps a exactly to delta, with no 1/||a||^2
        # blow-up: a fact whose SwiGLU activation is small used to send the write to
        # infinity and poison every later fact.
        unit = torch.outer(u / u.norm() / an, a / an)
        if not torch.isfinite(unit).all():
            weak += 1
            continue
        with torch.no_grad():
            W.weight += unit.to(W.weight.dtype)
        _, _, _, lp1 = _answer_state(model, c, layer)
        with torch.no_grad():
            W.weight -= unit.to(W.weight.dtype)
        sens = float((lp1[c["ans_ids"][0]] - lp1[c["new_first"]]) - gap)
        need = (gap + TARGET_MARGIN) / sens if sens > 1e-4 else float("inf")
        if not (0.0 < need <= MAX_WRITE * float(x.norm())):
            weak += 1
            continue
        dW = torch.outer(u / u.norm() * need / an, a / an)
        if not torch.isfinite(dW).all():
            weak += 1
            continue
        with torch.no_grad():
            W.weight += dW.to(W.weight.dtype)
        edited.append(c)
        if len(edited) in marks:
            static_report(model, tok, edited, ctrl, wid, ppl0, con, layer)
    log(f"[static] edits skipped as beyond the leverage of L{layer}: {weak}/{len(patch)}")
    static_report(model, tok, edited, ctrl, wid, ppl0, con, layer)
    log("[static] done")

# ---------------------------------------------------------------- LoRA

class LoRA(torch.nn.Module):
    """rank-r update on `down_proj`, zero-init so step 0 is the frozen model."""

    def __init__(self, model, rank, layers=SITES):
        super().__init__()
        self.rank, self.alpha, self.hs = rank, rank, []
        self.A, self.B = torch.nn.ParameterList(), torch.nn.ParameterList()
        for j, li in enumerate(layers):
            d_in = model.model.layers[li].mlp.down_proj.in_features
            d_out = model.model.layers[li].mlp.down_proj.out_features
            self.A.append(torch.nn.Parameter(torch.randn(rank, d_in) * 0.01))
            self.B.append(torch.nn.Parameter(torch.zeros(d_out, rank)))
            self.hs.append(model.model.layers[li].mlp.down_proj.register_forward_hook(
                self._hook(j)))
        self.on = True

    def _hook(self, j):
        def hook(mod, inp, out):
            if not self.on:
                return None
            return out + (inp[0] @ self.A[j].t()) @ self.B[j].t() * (self.alpha / self.rank)
        return hook

    def params(self):
        return list(self.A) + list(self.B)

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []


def lora_run(tok, model, patch, ctrl, rank=8, steps=STEPS, lr=None):
    tag = f"lora{rank}@lr{lr:g}" if lr else f"lora{rank}"
    lr = lr or LR
    wid = C.text_ids(tok, WIKI_TOK)
    ppl0, _ = C.perplexity(model, wid)
    lora = LoRA(model, rank).cuda()
    log(f"[{tag}] {sum(p.numel() for p in lora.params()):,} params | {len(patch)} facts | "
        f"lr {lr:g} | wiki baseline {ppl0:.4f}")
    b = tf_batch(patch)
    new, keep = answer_targets(b, patch)
    opt = torch.optim.AdamW(lora.params(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(steps):
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        loss = tf_loss(lg, patch, new, keep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"[{tag}] {step:4d} ce {float(loss.detach()):.4f} | {time.time()-t0:.0f}s")
    with torch.no_grad():
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        full, _ = score(lg, patch, "new")
        cb = tf_batch(ctrl)
        clg = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
        ck, _ = score(clg, ctrl, "old")
        ppl, _ = C.perplexity(model, wid)
    log(f"[{tag}] rewrite {full}/{len(patch)} | held-out intact {ck}/{len(ctrl)} | "
        f"wiki ppl {ppl:.4f} ({100*(ppl/ppl0-1):+.2f} %)")
    con = sqlite3.connect(str(C.DB))
    con.execute(f"CREATE TABLE IF NOT EXISTS {DB_T}_lora (rank INT, metric TEXT, value REAL)")
    con.execute(f"DELETE FROM {DB_T}_lora WHERE rank=?", (rank,))
    for k, v in (("full", full), ("n", len(patch)), ("ctrl_ok", ck), ("ctrl_n", len(ctrl)),
                 ("ppl_rel", 100 * (ppl / ppl0 - 1))):
        con.execute(f"INSERT INTO {DB_T}_lora VALUES (?,?,?)", (rank, k, float(v)))
    con.commit()
    lora.detach()


# ---------------------------------------------------------------- gate

def gate_negatives(tok, patch, ctrl):
    rows = []
    for c in patch:
        for rel in RELS:
            if rel != c["rel"]:
                rows.append(tok.encode(RELS[rel][1].format(s=c["subj"]),
                                       add_special_tokens=False))
    for c in ctrl:
        rows.append(tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False))
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(txt, add_special_tokens=False)[:15360]
    for s in range(0, len(ids) - 129, 96):
        rows.append(ids[s:s + 128])
    return rows


def gate_run(tok, model, patch, ctrl, steps=GATE_STEPS, gpos=None, gneg=None):
    FP.KEY = FP.KEY_BANDS["l20"]
    FP.GATE_LN = True
    n, none = len(patch), len(patch)
    gpos = gpos or FP.GATE_POS
    gneg = gneg or FP.GATE_NEG
    pos_rows = [(tok.encode(RELS[c["rel"]][1].format(s=c["subj"]), add_special_tokens=False), i)
                for i, c in enumerate(patch)]
    neg = gate_negatives(tok, patch, ctrl)
    log(f"[gate] {len(pos_rows)} positives, {len(neg)} negatives, {n+1} classes, "
        f"L{FP.KEY[0]}-L{FP.KEY[-1]} + LayerNorm | batch {gpos}+{gneg} x {steps} steps "
        f"= {gpos*steps/len(pos_rows):.0f} exposures per fact")
    gate = FP.KeyGate(n).cuda().attach(model)
    log(f"[gate] {sum(p.numel() for p in gate.params()):,} params")
    opt = torch.optim.AdamW(gate.params(), lr=FP.GATE_LR, weight_decay=0.0)
    rng = random.Random(11)
    t0 = time.time()
    for step in range(steps):
        batch = rng.sample(pos_rows, min(gpos, len(pos_rows))) + [
            (rng.choice(neg), none) for _ in range(gneg)]
        rng.shuffle(batch)
        b = C.Batch([dict(task="g", ids=ids, target=0, foil=0) for ids, _ in batch])
        y = torch.tensor([lab for _, lab in batch], device="cuda")
        with torch.no_grad():
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
        lg = gate(gate.probe(b.ar, b.last))
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            hit = lg.argmax(-1) == y
            isf = y != none
            log(f"[gate] {step:4d} ce {float(loss.detach()):.3f} | fact "
                f"{int(hit[isf].sum())}/{int(isf.sum())} none {int(hit[~isf].sum())}/"
                f"{int((~isf).sum())} | {time.time()-t0:.0f}s")
    torch.save({"model": gate.state_dict()}, FP.CKPT / "keygate_scale_0.pt")
    gate.detach()
    log(f"[gate] trained {steps} steps in {time.time()-t0:.0f}s")


@torch.no_grad()
def gate_eval(tok, model, patch, ctrl):
    FP.KEY = FP.KEY_BANDS["l20"]
    FP.GATE_LN = True
    n, none = len(patch), len(patch)
    carrier, cp, ctd = FP.build_arm(model, "shared", load=True)
    for p in cp:
        p.requires_grad_(False)
    gate = FP.KeyGate(n).cuda()
    gate.load_state_dict(torch.load(FP.CKPT / "keygate_scale_0.pt", map_location="cuda")["model"])
    gate.attach(model)
    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS {DB_T}_gate")
    con.execute(f"CREATE TABLE {DB_T}_gate (cond TEXT, n INT, right INT, wrong INT, "
                "none INT, rewrite INT, note TEXT)")
    con.commit()

    def cell(ids):
        lg = FP.decide(model, gate, carrier, ids)
        f = int(lg.argmax())
        return f, (None if f == none else FP.write(model, carrier, ids, f))

    tot = {r: [0, 0, 0, 0] for r in RELS}
    for i, c in enumerate(patch):
        for tmpl in (c["tmpl"],) + RELS[c["rel"]][2]:
            f, lp = cell(tok.encode(tmpl.format(s=c["subj"]), add_special_tokens=False))
            k = tot[c["rel"]]
            if f == none:
                k[2] += 1
            elif f == i:
                k[0] += 1
                k[3] += int(lp is not None and int(lp.argmax()) == c["new_first"])
            else:
                k[1] += 1
    for rel, (right, wrong, nn, rw) in tot.items():
        log(f"[gate] (a) {rel:9s} n {n} x4 phrasings | right {right:3d} wrong-fact {wrong:3d} "
            f"none {nn:3d} | rewritten {rw:3d}")
        con.execute(f"INSERT INTO {DB_T}_gate VALUES (?,?,?,?,?,?,?)",
                    (f"para:{rel}", n * 4, right, wrong, nn, rw, "4 phrasings per fact"))

    fired, total = 0, 0
    for c in patch:
        for rel in RELS:
            if rel == c["rel"]:
                continue
            f, _ = cell(tok.encode(RELS[rel][1].format(s=c["subj"]), add_special_tokens=False))
            fired += int(f != none)
            total += 1
    log(f"[gate] (b) wrong relation on the same subject: fired {fired}/{total}")
    con.execute(f"INSERT INTO {DB_T}_gate VALUES (?,?,?,?,?,?,?)",
                ("wrongrel", total, 0, fired, total - fired, 0, "same subject, other relation"))

    fired = 0
    for c in ctrl:
        ids = tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False)
        f, lp = cell(ids)
        fired += int(f != none)
    log(f"[gate] (c) held-out facts in their trained phrasing: fired {fired}/{len(ctrl)}")
    con.execute(f"INSERT INTO {DB_T}_gate VALUES (?,?,?,?,?,?,?)",
                ("ctrl", len(ctrl), 0, fired, len(ctrl) - fired, 0, "held-out 20 % of facts"))

    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:15360]
    starts = list(range(0, len(wid) - 129, 96))
    fired = sum(int(cell(wid[s:s + 128])[0] != none) for s in starts)
    log(f"[gate] (d) wiki windows: fired {fired}/{len(starts)}")
    con.execute(f"INSERT INTO {DB_T}_gate VALUES (?,?,?,?,?,?,?)",
                ("wiki", len(starts), 0, fired, len(starts) - fired, 0, "128-token windows"))
    con.commit()
    gate.detach()
    ctd()


# ---------------------------------------------------------------- drift

def drift(tok, model, patch, ctrl, rank=8):
    """Same carrier, gate removed: what a static edit of the same shape costs.

    The gated carrier writes only on its trigger span, so its off-condition cost is
    zero by construction.  Holding the direction fixed and writing it at *every*
    token is the honest static control: same parameters, same rank, no gate.  This
    is the matched pair for the LoRA curve, not a second architecture.
    """
    obj = carrier_train(tok, model, patch, rank, tag="drift")
    wid = C.text_ids(tok, WIKI_TOK)

    def ppl_static(fid):
        total, n = 0.0, 0
        for s in range(0, len(wid) - 512, 512):
            x = torch.tensor([wid[s:s + 512]], device="cuda")
            obj.fid = torch.tensor([fid], device="cuda")
            obj.enabled = True
            obj.mask = torch.ones((1, 512), device="cuda")
            lg = model(input_ids=x, use_cache=False).logits.float()
            obj.enabled = False
            obj.mask = None
            lp, tgt = lg[0, :-1], x[0, 1:]
            total += float(-torch.log_softmax(lp, -1)[torch.arange(len(tgt)), tgt].sum())
            n += len(tgt)
        return total / n

    obj.enabled = False
    obj.mask = None
    ppl0, _ = C.perplexity(model, wid)
    ppls = [ppl_static(f) for f in range(5)]
    log(f"[drift] frozen {ppl0:.4f} | carrier always on, 5 facts: "
        + " ".join(f"{p:.2f} ({100*(p/ppl0-1):+.0f} %)" for p in ppls))

    b = tf_batch(patch)
    obj.fid = torch.arange(b.B, device="cuda")
    obj.enabled = True
    obj.mask = torch.ones((b.B, b.T), device="cuda")
    with torch.no_grad():
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    obj.enabled = False
    obj.mask = None
    full, _ = score(lg, patch, "new")
    cb = tf_batch(ctrl)
    obj.fid = torch.arange(cb.B, device="cuda") % len(patch)
    obj.enabled = True
    obj.mask = torch.ones((cb.B, cb.T), device="cuda")
    with torch.no_grad():
        clg = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
    obj.enabled = False
    obj.mask = None
    ck, _ = score(clg, ctrl, "old")
    log(f"[drift] always on: patch rewritten {full}/{len(patch)} | held-out intact "
        f"{ck}/{len(ctrl)}")
    # gated off, same carrier: the number the always-on row has to be compared with
    obj.enabled = False
    obj.mask = None
    with torch.no_grad():
        off = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
    ok_off, _ = score(off, ctrl, "old")
    obj.detach()                      # hook gone: this pass is the frozen model
    with torch.no_grad():
        base = model(input_ids=cb.ids, attention_mask=cb.mask, use_cache=False).logits.float()
    log(f"[drift] gate off: held-out intact {ok_off}/{len(ctrl)} | max|dlogit| vs frozen "
        f"{float((off - base).abs().max()):.3e}")


# ---------------------------------------------------------------- binary gate

@torch.no_grad()
def _probe_vec(model, gate, ids):
    x = torch.tensor([ids], device="cuda")
    model(input_ids=x, use_cache=False)
    i = torch.tensor([0], device="cuda")
    return gate.probe(i, torch.tensor([len(ids) - 1], device="cuda"))[0]


def gate2_run(tok, model, patch, ctrl, steps=400):
    """Two classes, not 143: fire (write a fact) or none.  Identity is a lookup.

    The §6.3.1 gate is one N-way head.  At N = 142 that head does not fit its own
    training set (see the 143-class run: 0/16 fact at 68 exposures per fact), so
    the parameterisation is split where the failure is: a binary decision the same
    67K probe can learn, plus an identity read out by cosine to the fact
    prototypes in the probe space, which costs no training.
    """
    FP.KEY = FP.KEY_BANDS["l20"]
    FP.GATE_LN = True
    pos = [tok.encode(RELS[c["rel"]][1].format(s=c["subj"]), add_special_tokens=False)
           for c in patch]
    neg = gate_negatives(tok, patch, ctrl)
    log(f"[gate2] {len(pos)} positives, {len(neg)} negatives, 2 classes, "
        f"L{FP.KEY[0]}-L{FP.KEY[-1]} + LayerNorm | {steps} steps")
    gate = FP.KeyGate(1).cuda().attach(model)
    log(f"[gate2] {sum(p.numel() for p in gate.params()):,} params")
    opt = torch.optim.AdamW(gate.params(), lr=FP.GATE_LR, weight_decay=0.0)
    rng = random.Random(11)
    t0 = time.time()
    for step in range(steps):
        rows = [(rng.choice(pos), 0) for _ in range(32)]
        rows += [(rng.choice(neg), 1) for _ in range(32)]
        rng.shuffle(rows)
        b = C.Batch([dict(task="g", ids=ids, target=0, foil=0) for ids, _ in rows])
        y = torch.tensor([lab for _, lab in rows], device="cuda")
        with torch.no_grad():
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
        lg = gate(gate.probe(b.ar, b.last))
        loss = F.cross_entropy(lg, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == steps - 1:
            hit = lg.argmax(-1) == y
            isf = y == 0
            log(f"[gate2] {step:4d} ce {float(loss.detach()):.3f} | fire "
                f"{int(hit[isf].sum())}/{int(isf.sum())} none {int(hit[~isf].sum())}/"
                f"{int((~isf).sum())} | {time.time()-t0:.0f}s")
    protos = torch.stack([_probe_vec(model, gate, ids) for ids in pos])
    torch.save({"model": gate.state_dict(), "protos": protos},
               FP.CKPT / "keygate2_scale_0.pt")
    gate.detach()
    log(f"[gate2] trained {steps} steps in {time.time()-t0:.0f}s, {len(protos)} prototypes")


@torch.no_grad()
def gate2_eval(tok, model, patch, ctrl):
    FP.KEY = FP.KEY_BANDS["l20"]
    FP.GATE_LN = True
    n, none = len(patch), len(patch)
    ck = torch.load(FP.CKPT / "keygate2_scale_0.pt", map_location="cuda")
    gate = FP.KeyGate(1).cuda()
    gate.load_state_dict(ck["model"])
    protos = F.normalize(ck["protos"], dim=-1)
    gate.attach(model)
    carrier, cp, ctd = FP.build_arm(model, "shared", load=True)
    for p in cp:
        p.requires_grad_(False)
    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS {DB_T}_gate2")
    con.execute(f"CREATE TABLE {DB_T}_gate2 (cond TEXT, n INT, fired INT, right INT, "
                "wrong INT, rewrite INT, note TEXT)")
    con.commit()

    def decide(ids):
        v = _probe_vec(model, gate, ids)
        if int(gate(v).argmax()) != 0:
            return none
        return int((F.normalize(v, dim=-1) @ protos.t()).argmax())

    for tag in ("trained", "h1", "h2", "h3"):
        fired = right = wrong = rw = 0
        for i, c in enumerate(patch):
            tmpl = c["tmpl"] if tag == "trained" else RELS[c["rel"]][2][int(tag[1]) - 1]
            ids = tok.encode(tmpl.format(s=c["subj"]), add_special_tokens=False)
            fid = decide(ids)
            if fid == none:
                continue
            fired += 1
            if fid == i:
                right += 1
                lp = FP.write(model, carrier, ids, fid)
                rw += int(int(lp.argmax()) == c["new_first"])
            else:
                wrong += 1
        log(f"[gate2] (a) {tag:8s} n {n} | fired {fired:3d} | right {right:3d} "
            f"wrong-fact {wrong:3d} | rewritten {rw:3d}")
        con.execute(f"INSERT INTO {DB_T}_gate2 VALUES (?,?,?,?,?,?,?)",
                    (f"para:{tag}", n, fired, right, wrong, rw, "same fact, other phrasing"))

    fired = tot = 0
    for c in patch:
        for rel in RELS:
            if rel == c["rel"]:
                continue
            ids = tok.encode(RELS[rel][1].format(s=c["subj"]), add_special_tokens=False)
            fired += int(decide(ids) != none)
            tot += 1
    log(f"[gate2] (b) wrong relation on the same subject: fired {fired}/{tot}")
    con.execute(f"INSERT INTO {DB_T}_gate2 VALUES (?,?,?,?,?,?,?)",
                ("wrongrel", tot, fired, 0, fired, 0, "same subject, other relation"))

    fired = sum(int(decide(tok.encode(c["tmpl"].format(s=c["subj"]),
                                    add_special_tokens=False)) != none) for c in ctrl)
    log(f"[gate2] (c) held-out facts, trained phrasing: fired {fired}/{len(ctrl)}")
    con.execute(f"INSERT INTO {DB_T}_gate2 VALUES (?,?,?,?,?,?,?)",
                ("ctrl", len(ctrl), fired, 0, fired, 0, "held-out 20 % of facts"))

    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:15360]
    starts = list(range(0, len(wid) - 129, 96))
    fired = sum(int(decide(wid[s:s + 128]) != none) for s in starts)
    log(f"[gate2] (d) wiki windows: fired {fired}/{len(starts)}")
    con.execute(f"INSERT INTO {DB_T}_gate2 VALUES (?,?,?,?,?,?,?)",
                ("wiki", len(starts), fired, 0, fired, 0, "128-token windows"))
    con.commit()
    gate.detach()
    ctd()


# ---------------------------------------------------------------- prototype readout

@torch.no_grad()
def proto(tok, model, patch, ctrl):
    """No trained head at all: cosine to fact prototypes, threshold swept.

    The trained gate does not fit at this class count (see the --gate and --gate2
    logs), so this measures what the probe space itself supports: is the last-token
    L20-L23 state close enough to the fact's prototype to fire on the right fact,
    and how far does the threshold have to rise before wrong relations stop firing?
    Zero parameters, zero training, so nothing here can be an optimisation failure.
    """
    FP.KEY = FP.KEY_BANDS["l20"]
    FP.GATE_LN = True
    gate = FP.KeyGate(1).cuda().attach(model)

    def vec(text):
        return _probe_vec(model, gate, tok.encode(text, add_special_tokens=False))

    P = F.normalize(torch.stack([vec(c["tmpl"].format(s=c["subj"])) for c in patch]), dim=-1)
    rows = []          # (group, best cos, identity, is_right)
    for i, c in enumerate(patch):
        for t in RELS[c["rel"]][2]:
            v = F.normalize(vec(t.format(s=c["subj"])), dim=-1)
            s = v @ P.t()
            rows.append(("para", float(s.max()), int(s.argmax()), int(s.argmax()) == i, c["rel"]))
    for c in patch:
        for rel in RELS:
            if rel == c["rel"]:
                continue
            v = F.normalize(vec(RELS[rel][1].format(s=c["subj"])), dim=-1)
            s = v @ P.t()
            rows.append(("wrongrel", float(s.max()), int(s.argmax()), False, rel))
    for c in ctrl:
        v = F.normalize(vec(c["tmpl"].format(s=c["subj"])), dim=-1)
        s = v @ P.t()
        rows.append(("ctrl", float(s.max()), int(s.argmax()), False, c["rel"]))
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:15360]
    starts = list(range(0, len(wid) - 129, 96))
    for s0 in starts:
        v = F.normalize(_probe_vec(model, gate, wid[s0:s0 + 128]), dim=-1)
        rows.append(("wiki", float((v @ P.t()).max()), -1, False, "wiki"))

    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS {DB_T}_proto")
    con.execute(f"CREATE TABLE {DB_T}_proto (thr REAL, grp TEXT, n INT, fired INT, "
                "right INT, mean_cos REAL)")
    con.commit()
    log(f"[proto] {len(P)} prototypes | para {sum(r[0]=='para' for r in rows)} "
        f"wrongrel {sum(r[0]=='wrongrel' for r in rows)} ctrl {sum(r[0]=='ctrl' for r in rows)} "
        f"wiki {sum(r[0]=='wiki' for r in rows)}")
    for thr in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99):
        line = [f"thr {thr:.2f}"]
        for grp in ("para", "wrongrel", "ctrl", "wiki"):
            sub = [r for r in rows if r[0] == grp]
            fired = sum(1 for r in sub if r[1] >= thr)
            right = sum(1 for r in sub if r[1] >= thr and r[3])
            con.execute(f"INSERT INTO {DB_T}_proto VALUES (?,?,?,?,?,?)",
                        (thr, grp, len(sub), fired, right,
                         sum(r[1] for r in sub) / max(len(sub), 1)))
            line.append(f"{grp} {right if grp=='para' else fired}/{len(sub)}")
        log("[proto] " + " | ".join(line))
    for rel in RELS:
        sub = [r for r in rows if r[0] == "para" and r[4] == rel]
        best = max(sub, key=lambda r: r[3]) if sub else None
        log(f"[proto] para {rel:9s} n {len(sub):3d} | mean top-1 cos "
            f"{sum(r[1] for r in sub)/max(len(sub),1):.3f} | right anywhere "
            f"{sum(1 for r in sub if r[3])}/{len(sub)}")
    con.commit()
    gate.detach()


# ---------------------------------------------------------------- factored trigger

# §6.4's 143-way gate did not fit its own training set.  Two explanations make
# different predictions and are separable with no training loop at all: a
# closed-form linear readout on the *same* feature.  It is a strict subset of the
# tanh MLP that failed, so if a linear model fits 143 classes, the failure was
# optimisation; if it fails while a factored (relation x subject) decode of the
# same feature fits, the class count was the problem; if both fail while a
# bag-of-words encoder over the whole prompt succeeds, the last-token peek was.
#
#   last   L20-L23 band, mean-pooled, at the last prompt token   (the §6.4 peek)
#   mean   L20-L23 band, mean-pooled, over every prompt token    (internal encoder)
#   bow    4096-bucket token bag of the whole prompt, no model   (paper encoder)
#
# x flat (142 classes) | factored (4 relations + N subjects, scores summed)
#
# The only hyper-parameter is the ridge penalty, chosen by 5-fold CV on the 142
# training prompts; the readout is the closed-form dual (no gradients, no init, no
# step count), so nothing here can be an optimisation failure.  Abstention is a
# margin threshold, swept.  The operating point quoted is the smallest margin that
# fires on no wiki window and no held-out fact, so false fire is zero there by
# construction and only recall is left free to compare.

BOW = 4096
THRS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
FEATS = ("last", "mean", "bow")


def _band_cap(model, band):
    buf, hs = [], []

    def cap(li):
        def hook(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            if li == band[0]:
                buf.clear()
            buf.append(x)
            return None
        return hook

    for li in band:
        hs.append(model.model.layers[li].register_forward_pre_hook(cap(li), with_kwargs=True))
    return buf, hs


def _bow(ids):
    v = torch.zeros(BOW, dtype=torch.float64)
    for t in ids:
        v[(int(t) * 2654435761) % BOW] = 1.0
    return v


@torch.no_grad()
def feats(tok, model, rows, band, bs=64):
    """Three views of each prompt: last-token band, whole-prompt band mean, token bag."""
    buf, hs = _band_cap(model, band)
    out = {"last": [], "mean": [], "bow": []}
    t0 = time.time()
    try:
        for s in range(0, len(rows), bs):
            chunk = rows[s:s + bs]
            b = C.Batch([dict(task="x", ids=r, target=0, foil=0) for r in chunk])
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            h = torch.stack(buf).mean(0).float()
            m = b.mask.unsqueeze(-1).float()
            out["last"].append(h[b.ar, b.last].cpu().double())
            out["mean"].append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().double())
            out["bow"].extend(_bow(r) for r in chunk)
    finally:
        for h_ in hs:
            h_.remove()
    log(f"[trig] features for {len(rows)} prompts in {time.time()-t0:.0f}s")
    return {k: (torch.stack(v) if k == "bow" else torch.cat(v)) for k, v in out.items()}


def _ridge(Xtr, ytr, lam, ncls, Xte):
    """Closed-form ridge in dual form (n_train << d, so the n x n solve is cheap)."""
    n, m = Xtr.shape[0], Xte.shape[0]
    Y = torch.zeros(n, ncls, dtype=torch.float64)
    Y[torch.arange(n), ytr] = 1.0
    A = torch.cat([Xtr, torch.ones(n, 1, dtype=torch.float64)], 1)
    B = torch.cat([Xte, torch.ones(m, 1, dtype=torch.float64)], 1)
    G = A @ A.t() + lam * torch.eye(n, dtype=torch.float64)
    a = torch.linalg.solve(G, Y)
    return (A @ B.t()).t() @ a


def _ridge_cv(X, y, ncls, lams=(0.01, 0.1, 1.0, 10.0, 100.0), folds=5, seed=0):
    idx = list(range(X.shape[0]))
    random.Random(seed).shuffle(idx)
    best = (lams[0], -1.0)
    for lam in lams:
        acc = 0.0
        for f in range(folds):
            te = idx[f::folds]
            tes = set(te)
            tr = [i for i in idx if i not in tes]
            S = _ridge(X[tr], y[tr], lam, ncls, X[te])
            acc += float((S.argmax(1) == y[te]).double().mean())
        acc /= folds
        if acc > best[1]:
            best = (lam, acc)
    return best


def _marg(S):
    t1 = S.argmax(1)
    v = S.topk(2, dim=1).values
    return t1, v[:, 0] - v[:, 1]


def factored(tok, model, patch, ctrl, chain=False, rank=4):
    n, band = len(patch), FP.KEY_BANDS["l20"]
    rels = list(RELS)
    ridx = {r: i for i, r in enumerate(rels)}
    subs = sorted({c["subj"] for c in patch})
    sidx = {s: i for i, s in enumerate(subs)}
    fact_key = {(c["subj"], c["rel"]): i for i, c in enumerate(patch)}
    yrel = torch.tensor([ridx[c["rel"]] for c in patch])
    ysub = torch.tensor([sidx[c["subj"]] for c in patch])

    own = [tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False) for c in patch]
    para = [(i, tok.encode(t.format(s=c["subj"]), add_special_tokens=False))
            for i, c in enumerate(patch) for t in RELS[c["rel"]][2]]
    cross = [(i, r, tok.encode(RELS[r][1].format(s=c["subj"]), add_special_tokens=False))
             for i, c in enumerate(patch) for r in rels if r != c["rel"]]
    ctrlr = [tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False) for c in ctrl]
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:15360]
    starts = list(range(0, len(wid) - 129, 96))
    wikir = [wid[s:s + 128] for s in starts]
    log(f"[trig] {n} facts, {len(subs)} subjects, {len(rels)} relations | own {len(own)} "
        f"para {len(para)} cross {len(cross)} ctrl {len(ctrlr)} wiki {len(wikir)}")

    G = {"own": feats(tok, model, own, band),
         "para": feats(tok, model, [r for _, r in para], band),
         "cross": feats(tok, model, [r for _, _, r in cross], band),
         "ctrl": feats(tok, model, ctrlr, band),
         "wiki": feats(tok, model, wikir, band)}

    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS {DB_T}_trigger")
    con.execute(f"CREATE TABLE {DB_T}_trigger (cell TEXT, thr REAL, grp TEXT, n INT, "
                "right INT, wrong INT, abstain INT, legit INT)")
    con.commit()
    Pi = torch.tensor([i for i, _ in para])
    Cg = torch.tensor([fact_key.get((patch[i]["subj"], r), -1) for i, r, _ in cross])
    keys = ("own", "para", "cross", "ctrl", "wiki")

    def put(cell, thr, grp, nn, right, wrong, abstain, legit=0):
        con.execute(f"INSERT INTO {DB_T}_trigger VALUES (?,?,?,?,?,?,?,?)",
                    (cell, thr, grp, nn, right, wrong, abstain, legit))

    res = {}
    for fname in FEATS:
        mu, sd = G["own"][fname].mean(0), G["own"][fname].std(0)
        sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
        X = {k: (G[k][fname] - mu) / sd for k in keys}
        for head in ("flat", "factored"):
            cell = f"{fname}:{head}"
            if head == "flat":
                lam, cv = _ridge_cv(X["own"], torch.arange(n), n)
                S = {k: _ridge(X["own"], torch.arange(n), lam, n, X[k]) for k in keys}
                rel_acc = sub_acc = float("nan")
                hyper = f"lam {lam:g} cv {cv:.2f}"
            else:
                lamr, cvr = _ridge_cv(X["own"], yrel, len(rels))
                lams_, cvs = _ridge_cv(X["own"], ysub, len(subs))
                Sr = {k: _ridge(X["own"], yrel, lamr, len(rels), X[k]) for k in keys}
                Ss = {k: _ridge(X["own"], ysub, lams_, len(subs), X[k]) for k in keys}
                S = {k: Sr[k][:, yrel] + Ss[k][:, ysub] for k in keys}
                rel_acc = float((Sr["para"].argmax(1) == yrel[Pi]).double().mean())
                sub_acc = float((Ss["para"].argmax(1) == ysub[Pi]).double().mean())
                hyper = f"lam rel {lamr:g} (cv {cvr:.2f}) subj {lams_:g} (cv {cvs:.2f})"

            t1, mg = {}, {}
            for k in keys:
                t1[k], mg[k] = _marg(S[k])
            tracc = int((t1["own"] == torch.arange(n)).sum())
            top1 = int((t1["para"] == Pi).sum())
            fs = lambda v: "  -  " if v != v else f"{v:.2f}"
            d0 = float(max(mg["ctrl"].max(), mg["wiki"].max()))
            fp, fc = mg["para"] >= d0, mg["cross"] >= d0
            rw = int(((t1["para"] == Pi) & fp).sum())
            wp = int(((t1["para"] != Pi) & fp).sum())
            leg = int(((t1["cross"] == Cg) & fc).sum())
            mis = int(((t1["cross"] != Cg) & fc).sum())
            log(f"[trig] {cell:13s} {hyper} | train {tracc:3d}/{n} own-para top1 {top1:3d}/"
                f"{len(Pi)} | rel acc {fs(rel_acc)} subj acc {fs(sub_acc)}")
            log(f"[trig] {cell:13s} zero-FP margin {d0:5.2f} (no wiki, no held-out fires) | "
                f"own paraphrases right {rw:3d}/{len(Pi)} wrong-fact {wp:3d} miss "
                f"{len(Pi)-rw-wp:3d} | cross fired on a trained (subject, relation) {leg:3d}/"
                f"{len(cross)} misrouted {mis:3d} abstained {len(cross)-leg-mis:3d}")
            d0f = d0
            fp0 = mg["para"] >= d0
            one = torch.tensor([c["n_sub"] == 1 for c in patch])
            for lab, sel in (("1-token subject", one[Pi]), ("multi-token subj", ~one[Pi])):
                tot, top = int(sel.sum()), int(((t1["para"] == Pi) & sel).sum())
                hit = int(((t1["para"] == Pi) & fp0 & sel).sum())
                log(f"[trig] {cell:13s} {lab} n {tot:3d} | top1 {top:3d} | right at zero-FP {hit:3d}")
            for r in rels:
                sel = torch.tensor([patch[int(i)]["rel"] == r for i in Pi])
                log(f"[trig] {cell:13s} rel {r:9s} n {int(sel.sum()):3d} | top1 "
                    f"{int(((t1['para'] == Pi) & sel).sum()):3d} | right at zero-FP "
                    f"{int(((t1['para'] == Pi) & fp0 & sel).sum()):3d}")
            sw = []
            for thr in THRS:
                fp2, fc2 = mg["para"] >= thr, mg["cross"] >= thr
                row = dict(para_r=int(((t1["para"] == Pi) & fp2).sum()),
                           para_w=int(((t1["para"] != Pi) & fp2).sum()),
                           cross_l=int(((t1["cross"] == Cg) & fc2).sum()),
                           cross_m=int(((t1["cross"] != Cg) & fc2).sum()),
                           ctrl=int((mg["ctrl"] >= thr).sum()),
                           wiki=int((mg["wiki"] >= thr).sum()))
                sw.append((thr, row))
                put(cell, thr, "para", len(Pi), row["para_r"], row["para_w"],
                    len(Pi) - row["para_r"] - row["para_w"])
                put(cell, thr, "cross", len(cross), row["cross_l"], row["cross_m"],
                    len(cross) - row["cross_l"] - row["cross_m"], row["cross_l"])
                put(cell, thr, "ctrl", len(ctrlr), 0, row["ctrl"], len(ctrlr) - row["ctrl"])
                put(cell, thr, "wiki", len(wikir), 0, row["wiki"], len(wikir) - row["wiki"])
            res[cell] = dict(d0=d0, rw=rw, leg=leg, t1p=t1["para"], t1c=t1["cross"],
                             mp=mg["para"], mc=mg["cross"], mw=mg["wiki"], mk=mg["ctrl"],
                             tracc=tracc, top1=top1)
            log(f"[trig] {cell:13s} sweep margin:right/wiki/ctrl " + " ".join(
                f"{t:g}:{s['para_r']}/{s['wiki']}/{s['ctrl']}" for t, s in sw))
    con.commit()

    if chain:
        cells = ["last:flat", "last:factored", "mean:factored", "bow:factored"]
        kmax = max(1, int(round(0.05 * len(wikir))))
        log(f"[chain] carrier rank {rank} on {n} facts | cells {cells} | 5 %-wiki budget "
            f"{kmax}/{len(wikir)} windows | write at the last prompt token only (as §6.4)")
        obj = carrier_train(tok, model, patch, rank, tag="chain")

        def w1(ids, fid):
            x = torch.tensor([ids], device="cuda")
            m = torch.zeros((1, len(ids)), device="cuda")
            m[0, -1] = 1.0
            obj.fid = torch.tensor([fid], device="cuda")
            obj.enabled = True
            obj.mask = m
            with torch.no_grad():
                lg = model(input_ids=x, use_cache=False).logits.float()[0, -1]
            obj.enabled = False
            obj.mask = None
            return lg

        # the write outcome depends on the row, not on the threshold, so each row is
        # written once and the two operating points are counted from the same passes
        for cell in cells:
            r = res[cell]
            okp = [None] * len(Pi)
            for j in range(len(Pi)):
                i = int(Pi[j])
                if int(r["t1p"][j]) == i:
                    okp[j] = (float(r["mp"][j]),
                              int(int(w1(para[j][1], i).argmax()) == patch[i]["new_first"]))
            okc = [None] * len(Cg)
            for j in range(len(Cg)):
                g = int(Cg[j])
                if g >= 0 and int(r["t1c"][j]) == g:
                    okc[j] = (float(r["mc"][j]),
                              int(int(w1(cross[j][2], g).argmax()) == patch[g]["new_first"]))
            d5 = float(r["mw"].sort().values[-kmax])
            for lab, d in (("zero-FP ", r["d0"]), ("5%-wiki ", d5)):
                nf = sum(1 for v in okp if v is not None and v[0] >= d)
                rw = sum(1 for v in okp if v is not None and v[0] >= d and v[1])
                nc = sum(1 for v in okc if v is not None and v[0] >= d)
                lc = sum(1 for v in okc if v is not None and v[0] >= d and v[1])
                nw = int((r["mw"] >= d).sum())
                nk = int((r["mk"] >= d).sum())
                ncp = int(((r["mp"] >= d) & (r["t1p"] != Pi)).sum())
                ncm = int(((r["mc"] >= d) & (r["t1c"] != Cg)).sum())
                log(f"[chain] {cell:13s} @ {lab} margin {d:5.2f}: own paraphrases fired "
                    f"{nf:3d}/{len(Pi)}, rewritten {rw:3d}, wrong-fact {ncp:3d} | cross prompts "
                    f"fired on a trained (subject, relation) {nc:3d} (rewritten {lc:3d}), "
                    f"misrouted {ncm:3d} | false fires: wiki {nw}/{len(wikir)} "
                    f"held-out {nk}/{len(ctrlr)}")
        obj.detach()
    log("[trig] done")


# ---------------------------------------------------------------- abstention

# §6.5's operating point was a quantile of the *eval* wiki margins: the test negatives
# set their own threshold, so the reported false-fire rate was a property of the test
# slice, not of a rule anyone could ship.  This stage asks the narrow question that
# leaves open -- does calibrating abstention on *disjoint* negatives fix false fire at
# all?  One binary fire/no-fire gate, trained on the 142 canonical prompts against
# windows from the training wiki corpus, threshold from those training negatives only,
# in front of the same mean:factored readout, evaluated on the held-out eval corpus,
# the 37 held-out facts, the 426 paraphrases and the 426 cross prompts.  The baseline
# is §6.5's margin rule calibrated on the *same* training negatives, so the only
# difference between the two rows is what the decision is learned from.

def _win(tok, path, n, stride=96, width=128):
    ids = tok.encode(path.read_text(encoding="utf-8", errors="ignore"),
                     add_special_tokens=False)
    return [ids[s:s + width] for s in range(0, min(len(ids) - width, n * stride), stride)][:n]


def _lin(Xtr, ytr, lam, Xte):
    """Dual ridge to a scalar target: the same closed form as `_ridge`, one output.

    `lam` is relative to the mean kernel diagonal.  With k = 1024 standardised features
    the diagonal is ~1024, so an absolute penalty of 0.1 leaves the system numerically
    unregularised: the training rows are interpolated to exactly +-1, the 95th percentile
    of the negatives lands on their own fitted value, and the threshold separates nothing.
    That is the saturation this run first produced, and why the penalty is scaled here.
    """
    n, m = Xtr.shape[0], Xte.shape[0]
    A = torch.cat([Xtr, torch.ones(n, 1, dtype=torch.float64)], 1)
    B = torch.cat([Xte, torch.ones(m, 1, dtype=torch.float64)], 1)
    K = A @ A.t()
    G = K + lam * float(torch.diagonal(K).mean()) * torch.eye(n, dtype=torch.float64)
    return (A @ B.t()).t() @ torch.linalg.solve(G, ytr.double())


def _auc(sp, sn):
    return float((sp[:, None] > sn[None, :]).double().mean()
                 + 0.5 * (sp[:, None] == sn[None, :]).double().mean())


def _lin_cv(X, y, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0), folds=5, seed=0):
    """Pick the penalty by held-out AUC.  Sign accuracy at a fixed cut cannot do this
    job: a tiny penalty interpolates the training rows and scores the sign perfectly on
    folds while its scores carry no usable spacing, which is exactly what the first run
    of this stage did."""
    idx = list(range(X.shape[0]))
    random.Random(seed).shuffle(idx)
    best = (1.0, -1.0)
    for lam in lams:
        auc = 0.0
        used = 0
        for f in range(folds):
            te = idx[f::folds]
            tes = set(te)
            tr = [i for i in idx if i not in tes]
            s = _lin(X[tr], y[tr], lam, X[te])
            sp, sn = s[y[te] > 0], s[y[te] < 0]
            if len(sp) == 0 or len(sn) == 0:
                continue
            auc += _auc(sp, sn)
            used += 1
        if used and auc / used > best[1]:
            best = (lam, auc / used)
    return best


def abstain(tok, model, patch, ctrl, chain=True, rank=4, q=0.95, budget="mixed"):
    n, band = len(patch), FP.KEY_BANDS["l20"]
    rels = list(RELS)
    ridx = {r: i for i, r in enumerate(rels)}
    sidx = {s: i for i, s in enumerate(sorted({c["subj"] for c in patch}))}
    fact_key = {(c["subj"], c["rel"]): i for i, c in enumerate(patch)}
    yrel = torch.tensor([ridx[c["rel"]] for c in patch])
    ysub = torch.tensor([sidx[c["subj"]] for c in patch])
    nsub = len(sidx)

    own = [tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False) for c in patch]
    para = [(i, tok.encode(t.format(s=c["subj"]), add_special_tokens=False))
            for i, c in enumerate(patch) for t in RELS[c["rel"]][2]]
    cross = [(i, r, tok.encode(RELS[r][1].format(s=c["subj"]), add_special_tokens=False))
             for i, c in enumerate(patch) for r in rels if r != c["rel"]]
    ctrlr = [tok.encode(c["tmpl"].format(s=c["subj"]), add_special_tokens=False) for c in ctrl]
    wikir = _win(tok, C.WIKI, 159)
    wtr = _win(tok, C.ROOT / "data/_corpus_wiki_train.txt", 159)
    log(f"[abs] {n} facts | own {len(own)} para {len(para)} cross {len(cross)} ctrl "
        f"{len(ctrlr)} | wiki eval {len(wikir)} train {len(wtr)} | threshold quantile {q:.2f}")

    G = {"own": feats(tok, model, own, band),
         "para": feats(tok, model, [r for _, r in para], band),
         "cross": feats(tok, model, [r for _, _, r in cross], band),
         "ctrl": feats(tok, model, ctrlr, band),
         "wiki": feats(tok, model, wikir, band),
         "tr": feats(tok, model, wtr, band)}
    keys = ("own", "para", "cross", "ctrl", "wiki", "tr")

    # In-format negatives: the same canonical templates, for entities the patch does not
    # cover -- the 37 countries outside the 67 patch subjects, plus three relations outside
    # the four.  None of these items appears in any evaluation group: every cross prompt's
    # subject is in the patch set, so the negative and evaluation sets cannot collide.
    psubs = {c["subj"] for c in patch}
    outside = [row[0] for row in TABLE if row[0] not in psubs]
    fmt = [tok.encode(RELS[r][1].format(s=s), add_special_tokens=False)
           for s in outside for r in rels]
    fmt += [tok.encode(f"The {r} of {c['subj']} is", add_special_tokens=False)
            for c in patch for r in ("population", "president", "continent")]
    ff, fcal = fmt[0::2], fmt[1::2]
    G["ff"] = feats(tok, model, ff, band)
    G["fcal"] = feats(tok, model, fcal, band)
    log(f"[abs] in-format negatives {len(fmt)} = {len(outside)} countries outside the patch "
        f"x 4 relations + 3 outside relations on the 142 patch subjects | fit {len(ff)} "
        f"calib {len(fcal)}")
    kal = keys + ("ff", "fcal")

    mu, sd = G["own"]["mean"].mean(0), G["own"]["mean"].std(0)
    sd = torch.where(sd > 1e-6, sd, torch.ones_like(sd))
    X = {k: (G[k]["mean"] - mu) / sd for k in kal}

    lamr, cvr = _ridge_cv(X["own"], yrel, len(rels))
    lams_, cvs = _ridge_cv(X["own"], ysub, nsub)
    Sr = {k: _ridge(X["own"], yrel, lamr, len(rels), X[k]) for k in kal}
    Ss = {k: _ridge(X["own"], ysub, lams_, nsub, X[k]) for k in kal}
    S = {k: Sr[k][:, yrel] + Ss[k][:, ysub] for k in kal}
    t1 = {k: S[k].argmax(1) for k in kal}
    log(f"[abs] factored readout on the band mean: rel lam {lamr:g} (cv {cvr:.2f}), subj lam "
        f"{lams_:g} (cv {cvs:.2f}) | paraphrase top-1 "
        f"{int((t1['para'] == torch.tensor([i for i, _ in para])).sum())}/{len(para)}")

    # baseline: §6.5's rule, but its threshold now comes from the training negatives
    # top1 - top2, written out: `Tensor.diff` returns second minus first, so using it on
    # a descending topk stores the gap negated -- which is how the first run of this
    # stage produced negative margins and a threshold below every one of them.
    mg = {k: S[k].topk(2, 1).values[:, 0] - S[k].topk(2, 1).values[:, 1] for k in kal}
    for k in ("own", "para", "tr", "wiki"):
        m = mg[k]
        log(f"[abs] margin {k:5s} n {len(m):3d} | min {float(m.min()):+.3f} med "
            f"{float(m.median()):+.3f} p95 {float(torch.quantile(m, q)):+.3f} max "
            f"{float(m.max()):+.3f}")

    # Negatives are split: one half fits a gate, the other half sets its threshold.  Both
    # halves are disjoint from the eval corpus and from every evaluation group, and the 5 %
    # budget is taken over the *mixed* calibration set (prose + in-format), so all three
    # rules are held to one false-fire budget rather than three different ones.
    half = len(wtr) // 2
    ncal = (len(wtr) - half) + len(fcal)
    log(f"[abs] budget {q:.0%} of {ncal if budget == 'mixed' else len(wtr)-half} unseen "
        f"negatives ({budget}: {len(wtr)-half} prose" +
        (f" + {len(fcal)} in-format)" if budget == "mixed" else ")"))

    def gate_fit(use_format):
        Xs = [X["own"], X["tr"][:half]] + ([X["ff"]] if use_format else [])
        nneg = sum(x.shape[0] for x in Xs[1:])
        y = torch.cat([torch.ones(n, dtype=torch.float64),
                       -torch.ones(nneg, dtype=torch.float64)])
        Xt = torch.cat(Xs, 0)
        lam, auc = _lin_cv(Xt, y)
        return {k: _lin(Xt, y, lam, X[k]) for k in kal}, lam, auc, Xt.shape[0], nneg

    gp, lamp, aucp, nrowp, negp = gate_fit(False)
    gf, lamf, aucf, nrowf, negf = gate_fit(True)

    def calq(sc):
        s = sc["tr"][half:]
        if budget == "mixed":
            s = torch.cat([s, sc["fcal"]], 0)
        return float(torch.quantile(s, q))

    d_m, d_p, d_f = calq(mg), calq(gp), calq(gf)
    for tag, sc, lam, auc, nrow, nneg, d in (("prose ", gp, lamp, aucp, nrowp, negp, d_p),
                                             ("format", gf, lamf, aucf, nrowf, negf, d_f)):
        log(f"[abs] gate:{tag} {nrow} rows (+{n} / -{nneg}) | lam {lam:g} (held-out AUC "
            f"{auc:.3f}) | threshold {d:+.3f} | calib fires: prose "
            f"{int((sc['tr'][half:] >= d).sum())}/{len(wtr)-half} in-format "
            f"{int((sc['fcal'] >= d).sum())}/{len(fcal)} | eval prose "
            f"{int((sc['wiki'] >= d).sum())}/{len(wikir)}")
    log(f"[abs] margin baseline threshold {d_m:+.3f} | median scores | own "
        f"{float(gp['own'].median()):+.3f} | prose fit "
        f"{float(gp['tr'][:half].median()):+.3f} | in-format fit "
        f"{float(gp['ff'].median()):+.3f} | eval prose {float(gp['wiki'].median()):+.3f}")

    def fires(sc, d):
        out = {k: sc[k] >= d for k in keys}
        out["tr"] = sc["tr"][half:] >= d
        out["fcal"] = sc["fcal"] >= d
        return out

    base = fires(mg, d_m)
    arms = {"margin": (base, d_m),
            "gate:prose": (fires(gp, d_p), d_p),
            "gate:format": (fires(gf, d_f), d_f)}
    for nm, gk in (("and:prose", "gate:prose"), ("and:format", "gate:format")):
        f2 = arms[gk][0]
        arms[nm] = ({k: base[k] & f2[k] for k in base}, d_m)
    Pi = torch.tensor([i for i, _ in para])
    Cg = torch.tensor([fact_key.get((patch[i]["subj"], r), -1) for i, r, _ in cross])

    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS {DB_T}_abstain")
    con.execute(f"CREATE TABLE {DB_T}_abstain (arm TEXT, thr REAL, metric TEXT, value REAL)")
    con.commit()

    res = {}
    for name, (fire, d) in arms.items():
        fp2, fc_ = fire["para"], fire["cross"]
        ownr = int(((t1["own"] == torch.arange(n)) & fire["own"]).sum())
        pr = int(((t1["para"] == Pi) & fp2).sum())
        pw = int(((t1["para"] != Pi) & fp2).sum())
        cl = int(((t1["cross"] == Cg) & fc_).sum())
        cm = int(((t1["cross"] != Cg) & fc_).sum())
        res[name] = dict(thr=d, own=ownr, fired=int(fp2.sum()), pr=pr, pw=pw, cl=cl, cm=cm,
                         prec=pr / max(pr + pw, 1), ctrl=int(fire["ctrl"].sum()),
                         wiki=int(fire["wiki"].sum()), tr=int(fire["tr"].sum()),
                         fcal=int(fire["fcal"].sum()))
        log(f"[abs] {name:12s} thr {d:+.3f} | own {ownr:3d}/{n} | para fired {int(fp2.sum()):3d}"
            f" right {pr:3d} (prec {res[name]['prec']:.3f}) wrong-fact {pw:3d} | cross legit "
            f"{cl:3d}/{len(fc_)} misrouted {cm:3d} | FF held-out {int(fire['ctrl'].sum()):2d}/"
            f"{len(fire['ctrl'])} calib-prose {int(fire['tr'].sum()):2d}/{len(fire['tr'])} "
            f"calib-fmt {int(fire['fcal'].sum()):3d}/{len(fire['fcal'])} wiki "
            f"{int(fire['wiki'].sum()):3d}/{len(fire['wiki'])}")
        for k in ("own", "fired", "pr", "pw", "prec", "cl", "cm", "ctrl", "wiki",
                  "tr", "fcal"):
            con.execute(f"INSERT INTO {DB_T}_abstain VALUES (?,?,?,?)",
                        (name, d, k, float(res[name][k])))
    con.commit()

    if chain:
        log(f"[abs] carrier rank {rank} on {n} facts, each rule in front of the same readout")
        obj = carrier_train(tok, model, patch, rank, tag="abs")
        rows = {"para": [r for _, r in para], "cross": [r for _, _, r in cross]}
        cache = {}

        def nf_(gname, j, fid):
            key = (gname, j, fid)
            if key not in cache:
                ids = rows[gname][j]
                x = torch.tensor([ids], device="cuda")
                m = torch.zeros((1, len(ids)), device="cuda")
                m[0, -1] = 1.0
                obj.fid = torch.tensor([fid], device="cuda")
                obj.enabled = True
                obj.mask = m
                with torch.no_grad():
                    lg = model(input_ids=x, use_cache=False).logits.float()[0, -1]
                obj.enabled = False
                obj.mask = None
                cache[key] = int(int(lg.argmax()) == patch[fid]["new_first"])
            return cache[key]

        for name, (fire, d) in arms.items():
            rw = sum(1 for j in range(len(Pi))
                     if fire["para"][j] and int(t1["para"][j]) == int(Pi[j])
                     and nf_("para", j, int(Pi[j])))
            lg_ = sum(1 for j in range(len(Cg))
                      if fire["cross"][j] and int(Cg[j]) >= 0
                      and int(t1["cross"][j]) == int(Cg[j])
                      and nf_("cross", j, int(Cg[j])))
            res[name].update(rewritten=rw, cross_rewritten=lg_)
            con.execute(f"INSERT INTO {DB_T}_abstain VALUES (?,?,?,?)",
                        (name, d, "rewritten", float(rw)))
            log(f"[abs] {name:12s} end to end: own paraphrases rewritten {rw:3d}/{len(Pi)} | "
                f"cross prompts on a trained pair, its own answer rewritten {lg_:3d}/{len(Cg)}")
        con.commit()
        obj.detach()
    log("[abs] done")


# ---------------------------------------------------------------- main

def main():
    tok, model = C.load_model()
    FP.tok_cache[0] = tok          # cx_factpatch.build_arm() reads its own module global
    facts = build_inventory(tok, model)
    patch, ctrl = split_facts(facts)
    log(f"[cfg] {len(facts)} base-correct facts -> {len(patch)} patch + {len(ctrl)} held out")
    for name, part in (("patch", patch), ("held-out", ctrl)):
        log(f"[cfg] {name:8s} multi-token subject {sum(c['n_sub'] > 1 for c in part)}"
            f" | multi-token answer {sum(c['n_ans'] > 1 for c in part)}")

    if C.next_arg("--inventory") is not None:
        for i, c in enumerate(facts):
            if i < 30 or c["n_sub"] > 1 or c["n_ans"] > 1:
                log(f"[inv]  {i:3d} {c['rel']:9s} {c['subj']:22s} -> {c['ans']:18s} "
                    f"| subj {c['n_sub']} tok, ans {c['n_ans']} tok")
        return
    if C.next_arg("--carrier") is not None:
        con = sqlite3.connect(str(C.DB))
        con.execute(f"DROP TABLE IF EXISTS {DB_T}_carrier")
        con.execute(f"CREATE TABLE {DB_T}_carrier (rank INT, metric TEXT, value REAL, n INT)")
        con.commit()
        for rank in RANKS:
            obj = carrier_train(tok, model, patch, rank)
            res = carrier_eval(model, obj, patch, ctrl, f"r{rank}")
            res["params"] = sum(p.numel() for p in obj.params())
            for k, v in res.items():
                con.execute(f"INSERT INTO {DB_T}_carrier VALUES (?,?,?,?)",
                            (rank, k, float(v), len(patch)))
            con.commit()
            obj.detach()
            del obj
            torch.cuda.empty_cache()
        return
    if C.next_arg("--static") is not None:
        layer = int(C.next_arg("--layer") or 24)
        static_edit(tok, model, patch, ctrl, layer=layer)
        return
    if C.next_arg("--lora") is not None:
        lora_run(tok, model, patch, ctrl, rank=8,
                 lr=float(C.next_arg("--lr") or LR))
        return
    if C.next_arg("--gate") is not None:
        gate_run(tok, model, patch, ctrl,
                 steps=int(C.next_arg("--gsteps") or GATE_STEPS),
                 gpos=int(C.next_arg("--gpos") or 0) or None,
                 gneg=int(C.next_arg("--gneg") or 0) or None)
        return
    if C.next_arg("--gate2") is not None:
        gate2_run(tok, model, patch, ctrl)
        return
    if C.next_arg("--gate2-eval") is not None:
        gate2_eval(tok, model, patch, ctrl)
        return
    if C.next_arg("--proto") is not None:
        proto(tok, model, patch, ctrl)
        return
    if C.next_arg("--gate-eval") is not None:
        gate_eval(tok, model, patch, ctrl)
        return
    if C.next_arg("--factored") is not None:
        factored(tok, model, patch, ctrl, chain=C.next_arg("--chain") is not None)
        return
    if C.next_arg("--abstain") is not None:
        abstain(tok, model, patch, ctrl, chain=C.next_arg("--chain") is not None,
                budget=C.next_arg("--budget") or "mixed")
        return
    if C.next_arg("--drift") is not None:
        drift(tok, model, patch, ctrl)
        return
    log("[factscale] nothing to do; pass --inventory/--carrier/--static/--lora/--gate")


if __name__ == "__main__":
    main()
