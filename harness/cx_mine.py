"""Part 33: broad circuit mining -- a behaviour battery beyond the 12-family atlas.

The atlas so far discovered circuits one family at a time (induction, prev-token,
dup-suppression, syntax, factual, arithmetic, override, negation, ioi, codevar,
antonym, sv_agree). This is the wide pass: new behavioural families that were
never in the battery, all 448 heads, then head communities that fall out of the
joint profile -- i.e. circuits found by structure, not by hypothesis.

Stages (each writes its own table; every stage is resumable):
  battery    build the new families (>=8 single-token pairs each), guard
             tokenization at build time
  dla        exact per-head DLA of the answer metric, one forward per family;
             families with base accuracy < 0.60 are recorded and skipped
  map        per-family head profile (mean / sd) and z-score across heads
  cover      how much of each new family's circuit mass the old 12-family atlas
             already explains, and which heads become newly implicated
  community  head-head functional correlation of the z-profiles, threshold-mode
             components at a pre-declared 0.5, and a half-split reproducibility
             check against a permutation null
  verify     joint mean-ablation of each community on its home family vs two
             other families and vs random same-size head sets

Nothing is trained. Every number is a forward pass on the frozen checkpoint and
belongs to this machine (RTX 4060 8 GB) only.
"""

from __future__ import annotations

import random
import sqlite3
import time

import torch

import cx_common as C
import cx_suite as S

THR = 0.5                          # pre-declared community threshold
THRS = (0.3, 0.4, 0.5, 0.6, 0.7)    # sensitivity sweep
FLOOR = 0.60                       # family must beat chance by this much
MIN_N = 6                          # family needs at least this many pairs
# Numeric targets are bare digits ("5", not " 5"), matching the published
# arithmetic family: the prompt ends at the operand, so the answer is one token.
# Two-digit answers are excluded ("42" is two tokens in this tokenizer).

ANIMALS = ["dog", "cat", "horse", "cow", "bird", "fish", "sheep", "goat"]
TOOLS = ["hammer", "saw", "drill", "wrench", "chisel", "shovel", "knife", "axe"]
TREES = ["maple", "cedar", "oak", "pine", "birch", "willow", "elm", "ash"]
METALS = ["gold", "iron", "copper", "silver", "zinc", "lead", "nickel", "tin"]
FLOWERS = ["rose", "violet", "tulip", "daisy", "lily", "iris", "jasmine", "orchid"]
GROUPS = [("animal", ANIMALS), ("tool", TOOLS), ("tree", TREES),
          ("metal", METALS), ("flower", FLOWERS)]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
FRENCH = [("cat", "chat"), ("dog", "chien"), ("house", "maison"), ("water", "eau"),
          ("bread", "pain"), ("book", "livre"), ("milk", "lait"), ("friend", "ami"),
          ("city", "ville"), ("moon", "lune"), ("table", "table"), ("sun", "soleil")]
SYM = [("gold", "Au"), ("silver", "Ag"), ("iron", "Fe"), ("copper", "Cu"),
       ("lead", "Pb"), ("tin", "Sn"), ("zinc", "Zn"), ("nickel", "Ni")]
VERBS = ["walk", "talk", "jump", "play", "look", "watch", "cook", "clean",
         "open", "close", "push", "pull", "call", "ask", "help", "wait",
         "listen", "smile", "laugh", "dance"]
LETTERS = "abcdefghijklmnopqrstuvwxyz"


# ---------------------------------------------------------------- battery
def battery():
    """Every builder returns [(prompt, target, foil)]; tokenization checked in build."""
    out = {}

    out["last_letter"] = [
        (f"The last letter of the word {w} is", " " + w[-1],
         " " + LETTERS[(LETTERS.index(w[-1]) + 7) % 26]) for w in S.WORDS]

    out["first_letter"] = [
        (f"The first letter of the word {w} is", " " + w[0],
         " " + LETTERS[(LETTERS.index(w[0]) + 5) % 26]) for w in S.WORDS]

    items = []
    for i, d in enumerate(S.DAYS):
        items.append((f"The day after {d} is", " " + S.DAYS[(i + 1) % 7], " " + S.DAYS[(i + 2) % 7]))
    for i, d in enumerate(S.DAYS):
        items.append((f"If today is {d}, tomorrow is", " " + S.DAYS[(i + 1) % 7], " " + S.DAYS[(i - 1) % 7]))
    for i, d in enumerate(S.DAYS):
        items.append((f"Tomorrow is {S.DAYS[(i + 1) % 7]}. Today is", " " + d, " " + S.DAYS[(i + 2) % 7]))
    out["day_next"] = items

    items = []
    for i, m in enumerate(MONTHS):
        items.append((f"The month after {m} is", " " + MONTHS[(i + 1) % 12], " " + MONTHS[(i + 2) % 12]))
    for i, m in enumerate(MONTHS):
        items.append((f"The month before {m} is", " " + MONTHS[(i - 1) % 12], " " + MONTHS[(i + 1) % 12]))
    out["month_next"] = items

    items = []
    for gi, (gname, pool) in enumerate(GROUPS):
        for w in pool[:4]:
            foil = GROUPS[(gi + 1 + (len(w) % (len(GROUPS) - 1))) % len(GROUPS)][0]
            items.append((f"A {w} is a kind of", " " + gname, " " + foil))
    out["category"] = items

    out["french"] = [(f"The French word for {en} is", " " + fr,
                      " " + FRENCH[(i + 3) % len(FRENCH)][1])
                     for i, (en, fr) in enumerate(FRENCH)]

    items = []
    for k in range(2, 10):
        items.append((f"for i in range({k}): print(i)\n# prints 0, 1,", str(k - 1), str(k)))
    out["loop_count"] = items

    combos = [("True and False", "False"), ("True and True", "True"), ("False and False", "False"),
              ("False and True", "False"), ("True or False", "True"), ("False or False", "False"),
              ("True or True", "True"), ("not True", "False"), ("not False", "True")]
    out["bool_eval"] = [(f"The expression {e} evaluates to", " " + v,
                         " " + ("False" if v == "True" else "True")) for e, v in combos]

    items = []
    for a in range(4, 10):
        for b in (a - 1, a - 2):
            c = b - 1 if b > 1 else b
            items.append((f"{a} is bigger than {b} and {b} is bigger than {c}. The biggest is",
                          f"{a}", f"{c}"))
    out["largest_of"] = items

    out["seq_next"] = [("1, 2, 3, 4,", "5", "6"), ("2, 4, 6, 8,", "9", "8"),
                       ("5, 6, 7, 8,", "9", "7"), ("1, 3, 5, 7,", "9", "8"),
                       ("4, 5, 6, 7,", "8", "9"), ("2, 3, 4, 5,", "6", "7"),
                       ("6, 7, 8,", "9", "8"), ("3, 4, 5, 6,", "7", "8")]

    items = []
    for i in range(2, 24):
        items.append((f"{LETTERS[i]} comes after {LETTERS[i - 1]}. {LETTERS[i + 1]} comes after "
                      f"{LETTERS[i]}. The last of the three is", f" {LETTERS[i + 1]}", f" {LETTERS[i]}"))
    out["alphabet_order"] = items

    out["plural"] = [(f"One {w}, two", " " + w + "s", " " + w) for w in S.WORDS]

    out["tense"] = [(f"Yesterday I {v}ed. Today I", " " + v,
                     " " + VERBS[(i + 4) % len(VERBS)]) for i, v in enumerate(VERBS)]

    out["pronoun_to"] = [(f"{S.NAMES[i]} gave {S.NAMES[(i + 1) % 8]} a gift. The gift went to",
                          " " + S.NAMES[(i + 1) % 8], " " + S.NAMES[i]) for i in range(8)] + [
                         (f"The {S.ROOMS[i % 8]} is where the {w} is kept. The {w} is in the",
                          " " + S.ROOMS[i % 8], " " + S.ROOMS[(i + 3) % 8])
                         for i, w in enumerate(S.WORDS[:8])]

    out["colour_mix"] = [("Blue and yellow make", " green", " orange"),
                         ("Red and blue make", " purple", " green"),
                         ("Red and yellow make", " orange", " purple"),
                         ("Black and white make", " grey", " brown"),
                         ("White and red make", " pink", " grey"),
                         ("Blue and white make", " blue", " green")]

    out["opposite_dir"] = [("North is opposite to", " South", " East"),
                           ("South is opposite to", " North", " West"),
                           ("East is opposite to", " West", " North"),
                           ("West is opposite to", " East", " South"),
                           ("Up is opposite to", " down", " left"),
                           ("Hot is opposite to", " cold", " warm")]

    items = []
    for a in range(11, 20):
        for b in range(2, 10):
            if 0 < a - b <= 9:
                items.append((f"{a} minus {b} is", f"{a - b}", f"{a - b + 1 if a - b < 9 else 8}"))
    out["sub_1digit"] = items

    items = []
    for a in range(4, 10):
        for b in range(3, 10):
            if a * b <= 9:
                items.append((f"{a} times {b} is", f"{a * b}", f"{a * b + 1}"))
    out["mul_1digit"] = items

    out["elem_symbol"] = [(f"The chemical symbol for {name} is", " " + sym,
                           " " + SYM[(i + 2) % len(SYM)][1]) for i, (name, sym) in enumerate(SYM)]

    items = []
    for i, p in enumerate(PLANETS[:-1]):
        items.append((f"The planet after {p} is", " " + PLANETS[i + 1],
                      " " + PLANETS[(i + 2) % len(PLANETS)]))
    out["planet_next"] = items

    out["weekday_ordinal"] = [(f"The {ORD[i]} day of the week is", " " + S.DAYS[i],
                               " " + S.DAYS[(i + 1) % 7]) for i in range(len(ORD))]

    out["double_negation"] = [(f"It is not true that the box is not {c}. The box is",
                               " " + c, " " + S.COLORS[(i + 3) % len(S.COLORS)])
                              for i, c in enumerate(S.COLORS)]

    out["conditional"] = [("If you drop a glass it will", " break", " float"),
                          ("If you heat ice it will", " melt", " freeze"),
                          ("If it is night the sky is", " dark", " bright"),
                          ("If it rains the ground gets", " wet", " dry"),
                          ("If you mix red and blue you get", " purple", " green"),
                          ("If you eat too much you feel", " sick", " hungry"),
                          ("If you spin a top it will", " spin", " stop"),
                          ("If you cut paper you need", " scissors", " glue")]

    items = []
    nwords = ["one", "two", "three", "four", "five"]
    for i, a in enumerate(nwords):
        for j, b in enumerate(nwords):
            tot = i + 1 + j + 1
            if 0 < tot <= 9:
                items.append((f"{a.capitalize()} cats and {b} dogs. How many animals in total? Answer:",
                              f"{tot}", f"{tot % 9 + 1}"))
    out["count_animals"] = items

    out["number_word"] = [(f"The number {w} is written as", f"{i + 1}", f"{i + 2}")
                          for i, w in enumerate(["one", "two", "three", "four", "five",
                                                 "six", "seven", "eight"])]

    out["month_number"] = [(f"{MONTHS[i]} is month number", f"{i + 1}", f"{i + 2}")
                           for i in range(8)]

    out["letter_position"] = [(f"The letter {c} is number", f"{i + 1}", f"{i + 2}")
                              for i, c in enumerate(LETTERS[:8])]

    comp = [("cold", "colder"), ("warm", "warmer"), ("fast", "faster"), ("slow", "slower"),
            ("tall", "taller"), ("short", "shorter"), ("deep", "deeper"), ("high", "higher"),
            ("rich", "richer"), ("hard", "harder")]
    out["comparative"] = [(f"{a.capitalize()} is {a}er. {b.capitalize()} is", " " + b + "er",
                           " " + a + "er") for a, b in comp]

    irr = [("go", "went"), ("see", "saw"), ("eat", "ate"), ("run", "ran"),
           ("take", "took"), ("give", "gave"), ("come", "came"), ("make", "made"),
           ("know", "knew"), ("write", "wrote")]
    out["tense_irregular"] = [(f"Yesterday I {past}. Today I", " " + pres,
                               " " + irr[(i + 3) % len(irr)][0])
                              for i, (pres, past) in enumerate(irr)]

    objcol = [("bananas", "yellow"), ("grass", "green"), ("snow", "white"),
              ("coal", "black"), ("milk", "white"), ("a lemon", "yellow"),
              ("an apple", "red"), ("the sky", "blue")]
    out["object_colour"] = [(f"{o.capitalize()} is usually", " " + c, " " + objcol[(i + 2) % len(objcol)][1])
                            for i, (o, c) in enumerate(objcol)]

    legs = [("spider", "eight"), ("dog", "four"), ("bird", "two"), ("insect", "six"),
            ("cat", "four"), ("human", "two"), ("ant", "six"), ("horse", "four")]
    out["animal_legs"] = [(f"A {a} has", " " + n, " " + legs[(i + 3) % len(legs)][1])
                          for i, (a, n) in enumerate(legs)]

    curr = [("Japan", "yen"), ("the UK", "pound"), ("Russia", "ruble"), ("China", "yuan"),
            ("India", "rupee"), ("Mexico", "peso"), ("Brazil", "real"), ("Korea", "won")]
    out["currency"] = [(f"The currency of {c} is", " " + k, " " + curr[(i + 3) % len(curr)][1])
                       for i, (c, k) in enumerate(curr)]

    groupn = [("cows", "herd"), ("sheep", "flock"), ("wolves", "pack"),
              ("lions", "pride"), ("bees", "swarm"), ("fish", "school")]
    out["group_noun"] = [(f"A group of {a} is a", " " + g, " " + groupn[(i + 2) % len(groupn)][1])
                         for i, (a, g) in enumerate(groupn)]
    return out


def build(tok, n=24):
    """Keep single-token, target != foil pairs; cap each family at n."""
    raw = battery()
    out, dropped = {}, []
    for fam, items in raw.items():
        keep, seen, bad = [], set(), 0
        for prompt, tgt, foil in items:
            ti, fi = S.one(tok, tgt), S.one(tok, foil)
            if ti is None or fi is None or ti == fi:
                bad += 1
                continue
            if prompt in seen:
                continue
            seen.add(prompt)
            keep.append(dict(task=fam, prompt=prompt,
                             ids=tok.encode(prompt, add_special_tokens=False),
                             target=ti, foil=fi))
        out[fam] = keep[:n]
        if bad:
            dropped.append((fam, bad, len(keep)))
    return out, dropped


def stage_battery(tok):
    t0 = time.time()
    pairs, dropped = build(tok)
    con = C.db_open()
    con.execute("DROP TABLE IF EXISTS mine_pairs")
    con.execute("CREATE TABLE mine_pairs (family TEXT, idx INT, prompt TEXT, target INT, foil INT)")
    rows = [(f, i, e["prompt"], e["target"], e["foil"])
            for f, ents in pairs.items() for i, e in enumerate(ents)]
    con.executemany("INSERT INTO mine_pairs VALUES (?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[bt] {len(pairs)} families, {len(rows)} pairs in {time.time()-t0:.1f}s")
    for f, ents in pairs.items():
        C.log(f"[bt] {f:16s} n={len(ents):2d} Tmax={max((len(e['ids']) for e in ents), default=0):2d}")
    for f, bad, keep in dropped:
        C.log(f"[bt] {f:16s} dropped {bad} non-single-token pairs, kept {keep}")
    C.log("[bt] done -> mine_pairs")


# ---------------------------------------------------------------- DLA
@torch.no_grad()
def dla_family(model, b):
    E = model.model.embed_tokens.weight
    gn = model.model.norm.weight.detach()
    w = (E[b.target] - E[b.foil]).detach()
    caps = {"x": {}, "a": {}, "fin": None}
    hs = [model.model.norm.register_forward_pre_hook(
        lambda m, i: caps.__setitem__("fin", i[0].detach()))]
    for l, layer in enumerate(model.model.layers):
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, i, l=l: caps["x"].__setitem__(l, i[0].detach()[b.ar, b.last])))
        hs.append(layer.mlp.down_proj.register_forward_pre_hook(
            lambda m, i, l=l: caps["a"].__setitem__(l, i[0].detach()[b.ar, b.last])))
    logits = C.run(model, b).logits.float()
    for h in hs:
        h.remove()
    met = b.metric(logits)
    xp = caps["fin"][b.ar, b.last]
    rms = (xp.pow(2).mean(-1) + model.config.rms_norm_eps).sqrt()
    u = (w * gn) / rms[:, None]
    dla = torch.zeros(C.L, b.B, C.H, device=u.device)
    tot_neur = torch.zeros(b.B, device=u.device)
    for l, layer in enumerate(model.model.layers):
        wo = layer.self_attn.o_proj.weight.detach().view(C.D, C.H, C.DH)
        xh = caps["x"][l].view(b.B, C.H, C.DH)
        c = torch.einsum("bhe,ohe->bho", xh, wo)
        dla[l] = torch.einsum("bd,bhd->bh", u, c)
        wd = layer.mlp.down_proj.weight.detach()
        tot_neur += ((u @ wd) * caps["a"][l]).sum(1)
    emb = (u * E[b.ids[b.ar, b.last]]).sum(-1)
    total = emb + dla.sum((0, 2)) + tot_neur
    gap = float((total - met).abs().max())
    return met, dla, gap


def stage_dla(model, con, pairs):
    t0 = time.time()
    con.execute("DROP TABLE IF EXISTS mine_dla")
    con.execute("CREATE TABLE mine_dla (family TEXT, idx INT, layer INT, head INT, dla REAL)")
    con.execute("DROP TABLE IF EXISTS mine_family")
    con.execute("CREATE TABLE mine_family (family TEXT, n INT, base REAL, floor_ok INT, gap REAL, "
                "top TEXT, top_dla REAL)")
    kept = 0
    for fam, ents in pairs.items():
        if len(ents) < MIN_N:
            con.execute("INSERT INTO mine_family VALUES (?,?,?,?,?,?,?)",
                        (fam, len(ents), None, 0, None, "", None))
            C.log(f"[dla] {fam:16s} n={len(ents)} < {MIN_N}, skipped")
            continue
        b = C.Batch(ents)
        base = float(C.metrics(model, b).mean())
        if base < FLOOR:
            con.execute("INSERT INTO mine_family VALUES (?,?,?,?,?,?,?)",
                        (fam, b.B, base, 0, None, "", None))
            C.log(f"[dla] {fam:16s} n={b.B:2d} base {base:+.3f} BELOW floor, skipped")
            continue
        met, dla, gap = dla_family(model, b)
        d = dla.mean(1)  # (L,H) mean over prompts
        rows = [(fam, i, l, h, float(dla[l, i, h]))
                for i in range(b.B) for l in range(C.L) for h in range(C.H)]
        con.executemany("INSERT INTO mine_dla VALUES (?,?,?,?,?)", rows)
        idx = int(d.abs().argmax())
        con.execute("INSERT INTO mine_family VALUES (?,?,?,?,?,?,?)",
                    (fam, b.B, base, 1, gap, f"L{idx // C.H}H{idx % C.H}", float(d.abs().max())))
        con.commit()
        kept += 1
        C.log(f"[dla] {fam:16s} n={b.B:2d} T={b.T:2d} base {base:+.3f} identity gap {gap:.2e} "
              f"top L{idx // C.H}H{idx % C.H} {float(d.abs().max()):+.2f}")
    con.commit()
    C.log(f"[dla] {kept} families kept, {time.time()-t0:.0f}s")


# ---------------------------------------------------------------- map
def profiles(con):
    fams = [r[0] for r in con.execute("select family from mine_family where floor_ok=1 order by family")]
    P = torch.zeros(len(fams), C.L * C.H)
    for i, f in enumerate(fams):
        for l, h, d in con.execute("select layer,head,dla from mine_profile where family=?", (f,)):
            P[i, l * C.H + h] = d
    return fams, P


def stage_map(con):
    con.execute("DROP TABLE IF EXISTS mine_profile")
    con.execute("CREATE TABLE mine_profile (family TEXT, layer INT, head INT, dla REAL, sd REAL, z REAL)")
    rows = []
    for fam, in con.execute("select family from mine_family where floor_ok=1 order by family"):
        stats = {}
        for l, h, m, s in con.execute(
                "select layer,head,avg(dla),sqrt(avg(dla*dla)-avg(dla)*avg(dla)) "
                "from mine_dla where family=? group by layer,head", (fam,)):
            stats[(l, h)] = (float(m), float(s or 0.0))
        if not stats:
            continue
        vec = torch.tensor([stats[(l, h)][0] for l in range(C.L) for h in range(C.H)])
        z = (vec - vec.mean()) / (vec.std() + 1e-9)
        for l in range(C.L):
            for h in range(C.H):
                m, s = stats[(l, h)]
                rows.append((fam, l, h, m, s, float(z[l * C.H + h])))
    con.executemany("INSERT INTO mine_profile VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[map] {len(rows)} rows")


def stage_cover(con):
    """How much of the new map the old 12-family atlas already explains."""
    fams = [r[0] for r in con.execute("select family from mine_family where floor_ok=1 order by family")]
    old = [r[0] for r in con.execute("select distinct family from head_profile12 order by family")]
    oldP = {f: torch.zeros(C.L * C.H) for f in old}
    for f, l, h, d in con.execute("select family,layer,head,dla from head_profile12"):
        oldP[f][l * C.H + h] = d
    newP = {}
    for f, l, h, d, s, z in con.execute("select family,layer,head,dla,sd,z from mine_profile"):
        newP.setdefault(f, torch.zeros(C.L * C.H))[l * C.H + h] = d

    con.execute("DROP TABLE IF EXISTS mine_cover")
    con.execute("CREATE TABLE mine_cover (family TEXT, k INT, frac_in_old REAL, old_union INT, top TEXT)")
    con.execute("DROP TABLE IF EXISTS mine_newheads")
    con.execute("CREATE TABLE mine_newheads (layer INT, head INT, best_family TEXT, share REAL, old_best REAL)")
    rows = []
    for k in (5, 10, 25):
        union = set()
        for f in old:
            union |= set(oldP[f].abs().topk(k).indices.tolist())
        for f in fams:
            if f not in newP:
                continue
            top = newP[f].abs().topk(k).indices.tolist()
            frac = len(set(top) & union) / k
            rows.append((f, k, frac, len(union), ""))
    con.executemany("INSERT INTO mine_cover VALUES (?,?,?,?,?)", rows)

    # newly implicated heads: top-8 of a new family, outside every old top-8
    old_top = set()
    for f in old:
        old_top |= set(oldP[f].abs().topk(8).indices.tolist())
    best = {}
    for f in fams:
        if f not in newP:
            continue
        v = newP[f]
        share = v.abs() / (v.abs().sum() + 1e-9)
        for i in v.abs().topk(8).indices.tolist():
            if i in old_top:
                continue
            cur = best.get(i)
            if cur is None or float(share[i]) > cur[1]:
                best[i] = (f, float(share[i]))
    orows = []
    for i, (f, sh) in best.items():
        best_old = max(float(oldP[o][i].abs()) for o in old)
        orows.append((i // C.H, i % C.H, f, sh, best_old))
    con.executemany("INSERT INTO mine_newheads VALUES (?,?,?,?,?)", orows)
    con.commit()
    C.log(f"[cov] {len(fams)} new families vs {len(old)} old; newly implicated heads: {len(orows)}")
    for k in (5, 10, 25):
        v = [r[2] for r in rows if r[1] == k]
        C.log(f"[cov] k={k:2d}: new-family top heads already in old atlas "
              f"{sum(v)/max(len(v),1):.3f} mean ({min(v):.2f}-{max(v):.2f})")
    if orows:
        orows.sort(key=lambda r: -r[3])
        C.log("[cov] newest heads: " + ", ".join(
            f"L{r[0]}H{r[1]}({r[2]},{r[3]:.3f})" for r in orows[:8]))


# ---------------------------------------------------------------- community
def comps(Zs, thr):
    """Threshold the head-head cosine graph; return connected components."""
    n = Zs.shape[1]
    nrm = Zs / (Zs.norm(dim=0, keepdim=True) + 1e-9)
    Cm = nrm.T @ nrm
    Cm.fill_diagonal_(0)
    adj = Cm >= thr
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = torch.nonzero(adj, as_tuple=True)
    for i, j in zip(ii.tolist(), jj.tolist()):
        if i < j:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), int(adj.sum()) // 2


def halves(con, fam):
    """Mean DLA per head over even/odd prompts, as (L*H,) vectors."""
    out = {0: torch.zeros(C.L * C.H), 1: torch.zeros(C.L * C.H)}
    cnt = {0: 0, 1: 0}
    for idx, l, h, d in con.execute(
            "select idx,layer,head,dla from mine_dla where family=?", (fam,)):
        out[idx % 2][l * C.H + h] += d
        cnt[idx % 2] += 1
    return out, cnt


def zprof(vec):
    return (vec - vec.mean()) / (vec.std() + 1e-9)


def stage_community(con):
    fams, P = profiles(con)
    Zs = (P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-9)
    con.execute("DROP TABLE IF EXISTS mine_comm")
    con.execute("CREATE TABLE mine_comm (comm INT, size INT, home TEXT, mass REAL, heads TEXT)")
    con.execute("DROP TABLE IF EXISTS mine_thr")
    con.execute("CREATE TABLE mine_thr (thr REAL, edges INT, comps INT, big INT, max_size INT)")
    trows, communities = [], None
    for thr in THRS:
        cs, edges = comps(Zs, thr)
        sizes = sorted((len(c) for c in cs), reverse=True)
        trows.append((thr, edges, len(cs), sum(1 for s in sizes if s >= 3), sizes[0]))
        if abs(thr - THR) < 1e-9:
            communities = cs
    con.executemany("INSERT INTO mine_thr VALUES (?,?,?,?,?)", trows)
    for thr, e, c, big, mx in trows:
        C.log(f"[cm] thr {thr:.1f}: {e} edges, {c} comps, {big} with >=3 heads, largest {mx}")
    assert communities is not None, "primary threshold missing from THRS"
    rows = []
    for ci, heads in enumerate(sorted(communities, key=len, reverse=True)):
        if len(heads) < 3:
            continue
        mass = {f: float(P[i, heads].sum()) for i, f in enumerate(fams)}
        home = max(mass, key=lambda f: mass[f])
        rows.append((ci, len(heads), home, mass[home],
                     " ".join(f"L{h // C.H}H{h % C.H}" for h in heads[:24])))
    con.executemany("INSERT INTO mine_comm VALUES (?,?,?,?,?)", rows)
    con.commit()
    C.log(f"[cm] {len(rows)} communities with >=3 heads at thr {THR}")
    for r in rows[:12]:
        C.log(f"[cm] #{r[0]:02d} size {r[1]:2d} home {r[2]:16s} mass {r[3]:+.2f} | {r[4][:90]}")

    # half-split reproducibility against a permutation null
    con.execute("DROP TABLE IF EXISTS mine_half")
    con.execute("CREATE TABLE mine_half (thr REAL, nA INT, nB INT, commA INT, coherence REAL, "
                "null_mean REAL, null_sd REAL, reps INT)")
    half = {}
    for f in fams:
        vec, cnt = halves(con, f)
        half[f] = (vec[0] / max(cnt[0], 1), vec[1] / max(cnt[1], 1))
    ZA = torch.stack([zprof(half[f][0]) for f in fams])
    ZB = torch.stack([zprof(half[f][1]) for f in fams])
    cA, _ = comps(ZA, THR)
    cB, _ = comps(ZB, THR)
    labB = {i: ci for ci, cs in enumerate(cB) for i in cs}
    staff = [c for c in cA if len(c) >= 3]
    pairs_tot = ok_tot = 0
    for c in staff:
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                pairs_tot += 1
                ok_tot += int(labB.get(c[a]) == labB.get(c[b]))
    coh = ok_tot / max(pairs_tot, 1)
    rng = random.Random(5)
    nulls = []
    for _ in range(200):
        o = k = 0
        for c in staff:
            draw = rng.sample(range(C.L * C.H), len(c))
            for a in range(len(draw)):
                for b in range(a + 1, len(draw)):
                    o += 1
                    k += int(labB.get(draw[a]) == labB.get(draw[b]))
        nulls.append(k / max(o, 1))
    nm = sum(nulls) / len(nulls)
    ns = (sum((x - nm) ** 2 for x in nulls) / len(nulls)) ** 0.5
    con.execute("INSERT INTO mine_half VALUES (?,?,?,?,?,?,?,?)",
                (THR, len(cA), len(cB), len(staff), coh, nm, ns, 200))
    con.commit()
    C.log(f"[hf] thr {THR}: {len(staff)} A-communities, half-split coherence {coh:.3f} "
          f"vs null {nm:.3f}+-{ns:.3f}")


# ---------------------------------------------------------------- verify
def head_means(model, b):
    means, hs = {}, []
    for l, layer in enumerate(model.model.layers):
        def cap(mod, inp, l=l):
            x = inp[0].detach()
            mm = b.mask[:, :, None].to(x.dtype)
            means[l] = ((x * mm).sum((0, 1)) / mm.sum()).view(C.H, C.DH)
        hs.append(layer.self_attn.o_proj.register_forward_pre_hook(cap))
    with torch.no_grad():
        C.run(model, b)
    for h in hs:
        h.remove()
    return means


@torch.no_grad()
def joint_ablate(model, b, means, heads):
    byl = {}
    for l, h in heads:
        byl.setdefault(l, []).append(h)
    hs = []
    for l, hh in byl.items():
        def patch(mod, inp, l=l, hh=tuple(hh)):
            x = inp[0].clone()
            for h in hh:
                x[:, :, h * C.DH:(h + 1) * C.DH] = means[l][h]
            return (x,)
        hs.append(model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(patch))
    m = C.metrics(model, b)
    for h in hs:
        h.remove()
    return m


def stage_verify(model, con, pairs, top=8, rand=3):
    t0 = time.time()
    fams, P = profiles(con)
    Zs = (P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-9)
    cs, _ = comps(Zs, THR)
    cs = [c for c in sorted(cs, key=len, reverse=True) if len(c) >= 3][:top]
    con.execute("DROP TABLE IF EXISTS mine_verify")
    con.execute("CREATE TABLE mine_verify (comm INT, size INT, home TEXT, family TEXT, kind TEXT, "
                "base REAL, metric REAL, drop REAL)")
    rng = random.Random(11)
    cache = {f: C.Batch(pairs[f]) for f in fams if f in pairs and len(pairs[f]) >= MIN_N}
    for ci, heads in enumerate(cs):
        hh = [(i // C.H, i % C.H) for i in heads]
        mass = {f: float(P[i, heads].sum()) for i, f in enumerate(fams)}
        home = max(mass, key=lambda f: mass[f])
        if home not in cache:
            C.log(f"[vf] #{ci}: home {home} has no batch, skipped")
            continue
        means = head_means(model, cache[home])
        base = {f: C.metrics(model, cache[f]) for f in cache}
        abl = {f: joint_ablate(model, cache[f], means, hh) for f in cache}
        rows = [(ci, len(heads), home, f, "family", float(base[f].mean()),
                 float(abl[f].mean()), float((base[f] - abl[f]).mean())) for f in base]
        rand_drops = []
        for _ in range(rand):
            draw = rng.sample([(l, h) for l in range(C.L) for h in range(C.H)], len(hh))
            m = joint_ablate(model, cache[home], means, draw)
            d = float((base[home] - m).mean())
            rand_drops.append(d)
            rows.append((ci, len(heads), home, home, "random", float(base[home].mean()),
                         float(m.mean()), d))
        con.executemany("INSERT INTO mine_verify VALUES (?,?,?,?,?,?,?,?)", rows)
        con.commit()
        dh = float((base[home] - abl[home]).mean())
        dr = sum(rand_drops) / max(rand, 1)
        others = [float((base[f] - abl[f]).mean()) for f in base if f != home]
        C.log(f"[vf] #{ci:02d} size {len(heads):2d} home {home:16s} drop {dh:+.2f} "
              f"| other families {sum(others)/max(len(others),1):+.2f} "
              f"| random {dr:+.2f} ({time.time()-t0:.0f}s)")
    C.log(f"[vf] done {time.time()-t0:.0f}s")


def load_pairs(con, tok):
    out = {}
    for f, i, prompt, tgt, foil in con.execute(
            "select family,idx,prompt,target,foil from mine_pairs order by family,idx"):
        out.setdefault(f, []).append(dict(task=f, prompt=prompt,
                                         ids=tok.encode(prompt, add_special_tokens=False),
                                         target=tgt, foil=foil))
    return out


def main():
    stage = C.next_arg("--stage") or "all"
    if stage == "battery":
        tok, _ = C.load_model()
        stage_battery(tok)
        return
    con = sqlite3.connect(str(C.DB))
    tok, model = C.load_model()
    pairs = load_pairs(con, tok)
    if stage in ("dla", "all"):
        stage_dla(model, con, pairs)
    if stage in ("map", "all"):
        stage_map(con)
    if stage in ("cover", "all"):
        stage_cover(con)
    if stage in ("community", "all"):
        stage_community(con)
    if stage in ("verify", "all"):
        stage_verify(model, con, pairs)
    C.log(f"[mine] stage {stage} done")


if __name__ == "__main__":
    main()
