"""Build the wide diagnostic suite: 50 target/foil pairs per task.

Every pair is checked at build time: the target and foil must each be exactly one
token and must differ.  The override task also carries a `clean` prompt (new
fact only) and a `stale` prompt (old fact only) that share the same question
suffix, so the final position is aligned for counterfactual patching.

Deterministic: same seed -> same suite.
"""

from __future__ import annotations

import itertools
import random

CAPITALS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Germany", "Berlin"),
    ("Spain", "Madrid"), ("Egypt", "Cairo"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
    ("Russia", "Moscow"), ("China", "Beijing"), ("Greece", "Athens"), ("Ireland", "Dublin"),
    ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Poland", "Warsaw"), ("Czechia", "Prague"),
    ("Hungary", "Budapest"), ("Turkey", "Ankara"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
    ("Brazil", "Brasilia"), ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Switzerland", "Bern"), ("Denmark", "Copenhagen"), ("Finland", "Helsinki"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Israel", "Jerusalem"), ("Kenya", "Nairobi"),
    ("Nigeria", "Abuja"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Cuba", "Havana"),
    ("Morocco", "Rabat"), ("Vietnam", "Hanoi"), ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"), ("Nepal", "Kathmandu"), ("Iceland", "Reykjavik"),
    ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"),
    ("Serbia", "Belgrade"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"),
    ("Estonia", "Tallinn"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Mexico", "Merida"),
    ("Mali", "Bamako"), ("Laos", "Vientiane"), ("Qatar", "Doha"), ("Jordan", "Amman"),
]

WORDS = ["tiger", "lion", "maple", "cedar", "amber", "violet", "falcon", "otter", "walnut",
         "cobalt", "mango", "pepper", "saddle", "lantern", "harbor", "meadow", "quartz",
         "ripple", "thunder", "willow", "ginger", "marble", "velvet", "emerald"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "brown", "black", "white", "pink"]
ROOMS = ["kitchen", "garage", "office", "library", "basement", "attic", "garden", "hallway"]
NAMES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Henry"]


def one(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def build_big(tok, per_task=50, seed=20261129):
    rng = random.Random(seed)
    out = {t: [] for t in ["induction", "prev_token", "dup_suppress", "syntax",
                           "factual", "arithmetic", "override"]}

    def add(task, text, tgt, foil, clean=None, stale=None):
        ti, fi = one(tok, tgt), one(tok, foil)
        if ti is None or fi is None or ti == fi:
            return False
        e = dict(task=task, prompt=text, ids=tok.encode(text, add_special_tokens=False),
                 target=ti, foil=fi, clean=clean, stale=stale)
        out[task].append(e)
        return True

    # 1. induction: w0 w1 w2 w3 w0 w1 w2 w3 w0 w1 -> w2
    seen = set()
    for _ in range(20000):
        if len(out["induction"]) >= per_task:
            break
        w = rng.sample(WORDS, 4)
        reps = rng.choice([2, 3])
        seq = (w * (reps + 1))[: 4 * reps + 2]
        text = " ".join(seq)
        if text in seen:
            continue
        seen.add(text)
        add("induction", text, " " + w[2], " " + w[3])

    # 2. previous-token: ... u v -> u
    for _ in range(20000):
        if len(out["prev_token"]) >= per_task:
            break
        k = rng.randint(5, 8)
        seq = rng.sample(WORDS, k)
        text = " ".join(seq)
        if text in seen:
            continue
        seen.add(text)
        add("prev_token", text, " " + seq[-2], " " + seq[-3])

    # 3. duplicate suppression: repeat the key, predict it
    carriers = ["The key is", "The code is", "The token is", "The word is"]
    for _ in range(20000):
        if len(out["dup_suppress"]) >= per_task:
            break
        w = rng.sample(WORDS, 2)
        c = rng.choice(carriers)
        text = f"{c} {w[0]}. {c} {w[0]}. {c}"
        if text in seen:
            continue
        seen.add(text)
        add("dup_suppress", text, " " + w[0], " " + w[1])

    # 4/5. syntax: unbalanced brackets, close the innermost one
    paren = ["if ({a} and ({b} or {c}", "while ({a} and ({b}", "x = ({a} + ({b} * ({c} - {d}",
             "return ({a} if ({b} else ({c}", "f(({a}, ({b}, {c}"]
    brack = ["x = [{a}, [{b}, [{c}", "d = {{{a}: [{b}, {c}", "print([{a}, {b}, [{c}",
             "y = [[{a}], [{b}], [{c}", "g([{a}, [{b}, [{c}"]
    names = itertools.cycle([chr(97 + i) for i in range(26)])
    for tmpl, close, other in [(t, ")", "]") for t in paren] + [(t, "]", ")") for t in brack]:
        for _ in range(5):
            text = tmpl.format(a=next(names), b=next(names), c=next(names), d=next(names))
            add("syntax", text, close, other)

    # 6. factual: capitals, single-token answer only
    caps = [(c, k) for c, k in CAPITALS if one(tok, " " + k)]
    rng.shuffle(caps)
    for i, (country, cap) in enumerate(caps[:per_task]):
        foil = caps[(i + 1) % len(caps)][1]
        if foil == cap:
            foil = caps[(i + 2) % len(caps)][1]
        add("factual", f"The capital of {country} is", " " + cap, " " + foil)

    # 7. arithmetic: single-digit answers
    prompts = []
    for a in range(1, 9):
        for b in range(1, 9):
            if a + b <= 9:
                prompts.append((f"{a} + {b} =", str(a + b), str(a + b - 1 if a + b > 1 else 9)))
    for a in range(2, 10):
        for b in range(1, a):
            prompts.append((f"{a} - {b} =", str(a - b), str(a - b + 1 if a - b < 9 else 0)))
    for a in range(1, 4):
        for b in range(1, 4):
            prompts.append((f"{a} * {b} =", str(a * b), str(a * b + 1 if a * b < 9 else 8)))
    rng.shuffle(prompts)
    for text, tgt, foil in prompts[:per_task]:
        add("arithmetic", text, tgt, foil)

    # 8. override: new fact vs stale fact, with clean/stale counterfactuals
    def mk(kind, old, new):
        if kind == "day":
            q = "Question: What day is the meeting? Answer:"
            return (f"The meeting is on {old}. Correction: the meeting is on {new}. {q}",
                    f"The meeting is on {new}. {q}", f"The meeting is on {old}. {q}")
        if kind == "color":
            q = "Question: What color is the car? Answer:"
            return (f"The car is {old}. Correction: the car is {new}. {q}",
                    f"The car is {new}. {q}", f"The car is {old}. {q}")
        if kind == "room":
            q = "Question: Where are the keys? Answer:"
            return (f"The keys are in the {old}. Correction: the keys are in the {new}. {q}",
                    f"The keys are in the {new}. {q}", f"The keys are in the {old}. {q}")
        if kind == "name":
            q = "Question: Who is the new manager? Answer:"
            return (f"The new manager is {old}. Correction: the new manager is {new}. {q}",
                    f"The new manager is {new}. {q}", f"The new manager is {old}. {q}")
        q = "The passcode is"
        return (f"The passcode is {old}. Note: the passcode is {new}. {q}",
                f"The passcode is {new}. {q}", f"The passcode is {old}. {q}")

    pools = [("day", DAYS), ("color", COLORS), ("room", ROOMS), ("name", NAMES), ("word", WORDS)]
    seen_ov = set()
    for _ in range(20000):
        if len(out["override"]) >= per_task:
            break
        kind, pool = rng.choice(pools)
        old, new = rng.sample(pool, 2)
        text, clean, stale = mk(kind, old, new)
        if text in seen_ov:
            continue
        seen_ov.add(text)
        add("override", text, " " + new, " " + old,
            clean=tok.encode(clean, add_special_tokens=False),
            stale=tok.encode(stale, add_special_tokens=False))
    return out


def flat(suite):
    """Flatten {task: [entries]} into the list C.Batch expects."""
    order = ["induction", "prev_token", "dup_suppress", "syntax", "factual", "arithmetic", "override"]
    return [e for t in order for e in suite[t]]
