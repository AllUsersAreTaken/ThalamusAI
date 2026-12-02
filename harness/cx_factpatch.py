"""Paper 2, Frontier 2: a trigger-gated, reversible factual patch.

§6's falsifier, built as cheaply as the atlas allows:

  trigger  a discrete token match -- the subject token of the fact must appear in
           the prompt. No learned router: the gate is 1 on the subject position
           and every position after it, 0 everywhere else. An empty mask writes
           nothing, so an off-condition token is *bit*-identical by construction,
           not merely low-perplexity.
  write    an additive direction in the residual stream, zero-initialised, so the
           arm is the exact frozen model at step 0. Two carriers, same harness:
             perfact  one 1024-d direction per fact                (20x1024)
             shared   A (1024xR) @ U (facts x R), R = 8            (8192+160)
           injected at the output of `down_proj` in L24-L27.
  facts    "The capital of {country} is" -> {capital}. A candidate is kept only
           if the model already answers it (argmax at the answer position is the
           true capital, single token) and both the country and its capital are
           single tokens. The first 20 kept are the patch set, the next 20 are
           controls; patch fact i is rewritten to control i's capital, so no new
           object is the fact's own answer and 20 distinct objects are used.

  measured (a) flip: patched argmax == new object on the 20 patch items
           (b) bit-identity: max|dlogit| on the 20 control items = 0.000e+00
           (c) locality: max|dlogit| at every position before the trigger = 0
           (d) off-condition: max|dlogit| on wiki windows with an empty mask = 0
           (e) collateral the design cannot avoid: the same patch on a prompt
               that mentions the subject in an unrelated sentence
           (f) KV: document K/V/logits with the gate on the query span only

Selection is logged before any gradient step (`--select`), the same discipline as
`cx_mlp_gate.build_index`.

python harness/cx_factpatch.py --select
python harness/cx_factpatch.py --smoke
python harness/cx_factpatch.py --train --arm perfact --steps 300
python harness/cx_factpatch.py --eval  --arm perfact
python harness/cx_factpatch.py --all
"""

from __future__ import annotations

import sqlite3
import time

import torch
import torch.nn.functional as F

import cx_common as C
import cx_thal2 as T2

SITES = (24, 25, 26, 27)
QSPAN = 16
LR = 1e-2
STEPS = 300
L2_W = 1e-4
R_SHARED = 8
CKPT = T2.CKPT
NPATCH = 20

CANDIDATES = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("Russia", "Moscow"), ("Egypt", "Cairo"),
    ("Greece", "Athens"), ("Portugal", "Lisbon"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
    ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
    ("Austria", "Vienna"), ("Hungary", "Budapest"), ("Ireland", "Dublin"),
    ("Belgium", "Brussels"), ("Switzerland", "Bern"), ("Turkey", "Ankara"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("India", "Delhi"), ("Canada", "Ottawa"),
    ("Brazil", "Brasilia"), ("Kenya", "Nairobi"), ("Nigeria", "Abuja"), ("Morocco", "Rabat"),
    ("Peru", "Lima"), ("Chile", "Santiago"), ("Cuba", "Havana"), ("Iceland", "Reykjavik"),
    ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"),
    ("Croatia", "Zagreb"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"),
    ("Estonia", "Tallinn"), ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Albania", "Tirana"),
    ("Armenia", "Yerevan"), ("Georgia", "Tbilisi"), ("Mongolia", "Ulaanbaatar"),
    ("Nepal", "Kathmandu"), ("Bhutan", "Thimphu"), ("Qatar", "Doha"), ("Kuwait", "Kuwait"),
    ("Jordan", "Amman"), ("Lebanon", "Beirut"), ("Syria", "Damascus"), ("Yemen", "Sanaa"),
    ("Oman", "Muscat"), ("Bahrain", "Manama"), ("Sudan", "Khartoum"), ("Ethiopia", "Addis"),
    ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Tunisia", "Tunis"), ("Algeria", "Algiers"),
    ("Libya", "Tripoli"), ("Angola", "Luanda"), ("Zambia", "Lusaka"), ("Zimbabwe", "Harare"),
    ("Uganda", "Kampala"), ("Tanzania", "Dodoma"), ("Mozambique", "Maputo"),
    ("Namibia", "Windhoek"), ("Botswana", "Gaborone"), ("Malaysia", "KualaLumpur"),
    ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Cambodia", "PhnomPenh"),
    ("Laos", "Vientiane"), ("Myanmar", "Naypyidaw"), ("Indonesia", "Jakarta"),
    ("Philippines", "Manila"), ("Brunei", "Bandar"), ("Maldives", "Male"),
    ("Fiji", "Suva"), ("Samoa", "Apia"), ("Tonga", "Nukualofa"), ("Vanuatu", "PortVila"),
    ("Belarus", "Minsk"), ("Moldova", "Chisinau"), ("Kosovo", "Pristina"),
    ("Montenegro", "Podgorica"), ("Bosnia", "Sarajevo"), ("Macedonia", "Skopje"),
    ("Cyprus", "Nicosia"), ("Malta", "Valletta"), ("Luxembourg", "Luxembourg"),
    ("Andorra", "Andorra"), ("Monaco", "Monaco"), ("Bahamas", "Nassau"),
    ("Jamaica", "Kingston"), ("Haiti", "PortauPrince"), ("Panama", "Panama"),
    ("Guatemala", "Guatemala"), ("Honduras", "Tegucigalpa"), ("Nicaragua", "Managua"),
    ("CostaRica", "SanJose"), ("Ecuador", "Quito"), ("Bolivia", "Sucre"),
    ("Paraguay", "Asuncion"), ("Uruguay", "Montevideo"), ("Venezuela", "Caracas"),
    ("Colombia", "Bogota"),
    ("Afghanistan", "Kabul"), ("Bangladesh", "Dhaka"), ("Rwanda", "Kigali"),
    ("Mali", "Bamako"), ("Niger", "Niamey"), ("Guinea", "Conakry"),
    ("Liberia", "Monrovia"), ("IvoryCoast", "Abidjan"), ("Togo", "Lome"),
    ("Benin", "Cotonou"), ("Cameroon", "Yaounde"), ("Gabon", "Libreville"),
    ("Congo", "Brazzaville"), ("Kinshasa", "Kinshasa"), ("Chad", "NDjamena"),
    ("Lesotho", "Maseru"), ("Eswatini", "Mbabane"), ("Malawi", "Lilongwe"),
    ("Barbados", "Bridgetown"), ("Dominica", "Roseau"), ("Grenada", "StGeorges"),
    ("Belize", "Belmopan"), ("ElSalvador", "SanSalvador"), ("Guyana", "Georgetown"),
    ("Suriname", "Paramaribo"), ("Liechtenstein", "Vaduz"), ("Kyrgyzstan", "Bishkek"),
    ("Tajikistan", "Dushanbe"), ("Turkmenistan", "Ashgabat"), ("Uzbekistan", "Tashkent"),
    ("Kazakhstan", "Astana"), ("Azerbaijan", "Baku"), ("Eritrea", "Asmara"),
    ("Somalia", "Mogadishu"), ("Mauritius", "PortLouis"), ("Seychelles", "Victoria"),
    ("CapeVerde", "Praia"), ("GuineaBissau", "Bissau"), ("Gambia", "Banjul"),
    ("America", "Washington"), ("Scotland", "Edinburgh"), ("England", "London"),
    ("Massachusetts", "Boston"),
]


def log(*a):
    C.log(*a)


# ---------------------------------------------------------------- facts

@torch.no_grad()
def build_facts(tok, model, verbose=True):
    """Keep only facts the frozen model already answers with a single token."""
    cands, rej = [], []
    for country, cap in CANDIDATES:
        ci = tok.encode(" " + cap, add_special_tokens=False)
        ti = tok.encode(" " + country, add_special_tokens=False)
        if len(ci) != 1:
            rej.append((country, f"capital {len(ci)} tokens", cap))
            continue
        if len(ti) != 1:
            rej.append((country, f"subject {len(ti)} tokens", country))
            continue
        prompt = f"The capital of {country} is"
        ids = tok.encode(prompt, add_special_tokens=False)
        pos = [k for k, x in enumerate(ids) if x == ti[0]]
        if len(pos) != 1:
            rej.append((country, f"subject appears {len(pos)}x", country))
            continue
        cands.append(dict(country=country, cap=cap, old=ci[0], subj=ti[0], pos=pos[0],
                          prompt=prompt, ids=ids))

    b = C.Batch([dict(task="f", ids=c["ids"], target=c["old"], foil=c["old"]) for c in cands])
    lp = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()[b.ar, b.last]
    am = lp.argmax(-1).tolist()
    for c, a in zip(cands, am):
        c["argmax"] = a

    known = [c for c in cands if c["argmax"] == c["old"]]
    unknown = [c for c in cands if c["argmax"] != c["old"]]
    if verbose:
        log(f"[facts] candidates {len(CANDIDATES)} | single-token+unique {len(cands)} | "
            f"base-correct {len(known)} | base-wrong {len(unknown)} | rejected {len(rej)}")
        for r in rej[:12]:
            log(f"[facts]   reject {r[0]:12s} {r[1]}")
    if len(known) < 2 * NPATCH:
        raise SystemExit(f"need {2*NPATCH} base-correct facts, have {len(known)}")

    patch, ctrl = known[:NPATCH], known[NPATCH:2 * NPATCH]
    for i, p in enumerate(patch):
        p["new"], p["new_name"] = ctrl[i]["old"], ctrl[i]["cap"]

    # base margin old - new for each patch item (must be > 0 for a real flip test)
    idx = {id(c): j for j, c in enumerate(cands)}
    for p in patch:
        row = lp[idx[id(p)]]
        p["base_margin"] = float(row[p["old"]] - row[p["new"]])
    return patch, ctrl, dict(n_cand=len(cands), n_known=len(known), n_rej=len(rej))


def describe(patch, ctrl):
    log("[facts] patch set (base answer -> new object):")
    for i, p in enumerate(patch):
        log(f"[facts]  {i:2d} {p['country']:11s} -> {p['cap']:12s} (id {p['old']:6d}) "
            f"new {p['new_name']:12s} (id {p['new']:6d}) | base margin {p['base_margin']:+.2f} "
            f"| subject id {p['subj']:6d} at pos {p['pos']}")
    log("[facts] control set (must stay bit-identical): "
        + ", ".join(f"{c['country']}={c['cap']}" for c in ctrl))


# ---------------------------------------------------------------- carrier

class FactPatch(torch.nn.Module):
    """Additive residual direction, keyed by subject token, zero-init at step 0."""

    def __init__(self, n, mode="perfact", r=R_SHARED, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.mode = mode
        if mode == "perfact":
            self.V = torch.nn.Parameter(torch.zeros(n, C.D))
        else:
            self.A = torch.nn.Parameter(torch.randn(C.D, r) * 0.02)
            self.U = torch.nn.Parameter(torch.zeros(n, r))
        self.mask = None                     # (B,T); None means "write nothing"
        self.fid = None                      # (B,) fact index per row
        self.enabled = True
        self.hs = []

    def params(self):
        return list(self.parameters())

    def vec(self):
        if self.mode == "perfact":
            return self.V
        return self.U @ self.A.t()

    def attach(self, model):
        for li in SITES:
            self.hs.append(model.model.layers[li].mlp.down_proj.register_forward_hook(
                self._make()))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def _make(self):
        def hook(mod, inp, out):
            if not self.enabled or self.mask is None:
                return None
            d = self.vec()[self.fid].to(out.dtype)
            return out + d.unsqueeze(1) * self.mask.unsqueeze(-1).to(out.dtype)
        return hook


def build_arm(model, arm, seed=0, load=True):
    patch, ctrl, _ = build_facts(tok_cache[0], model, verbose=False)
    obj = FactPatch(len(patch), mode=arm, seed=seed).cuda()
    path = CKPT / f"factpatch_{arm}_{seed}.pt"
    if load and path.exists():
        obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
    obj.attach(model)
    return obj, obj.params(), obj.detach


tok_cache = [None]


# ---------------------------------------------------------------- batches

def pmask(b, pos):
    """1 from each row's trigger position through its last real token."""
    m = torch.zeros((b.B, b.T), device="cuda")
    for i, p in enumerate(pos):
        m[i, p:int(b.last[i]) + 1] = 1.0
    return m


def item(p, task="f"):
    return dict(task=task, ids=p["ids"], target=p["old"], foil=p.get("new", p["old"]),
                prompt=p["prompt"])


# ---------------------------------------------------------------- smoke

@torch.no_grad()
def smoke(tok, model):
    patch, ctrl, stats = build_facts(tok, model)
    describe(patch, ctrl)
    b = C.Batch([item(p) for p in patch])
    m = pmask(b, [p["pos"] for p in patch])
    base = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()

    for arm in ("perfact", "shared"):
        obj, params, teardown = build_arm(model, arm, load=False)
        n = sum(x.numel() for x in params)
        obj.enabled = False
        got = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        gap = float((base - got).abs().max())
        obj.enabled = True
        obj.fid = torch.arange(b.B, device="cuda")
        obj.mask = m
        got = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        gap2 = float((base - got).abs().max())
        log(f"[smoke] {arm:7s} {n:6,d} params | disabled max|d| {gap:.3e} | "
            f"enabled at zero-init max|d| {gap2:.3e} (both must be 0.000e+00)")
        assert gap == 0.0 and gap2 == 0.0, (arm, gap, gap2)
        teardown()
        del obj, params
    torch.cuda.empty_cache()
    log("[smoke] ok")


# ---------------------------------------------------------------- train

def train(tok, model, arm, steps=STEPS, seed=0):
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    b = C.Batch([item(p) for p in patch])
    m = pmask(b, [p["pos"] for p in patch])
    new = torch.tensor([p["new"] for p in patch], device="cuda")
    old = torch.tensor([p["old"] for p in patch], device="cuda")
    obj, params, teardown = build_arm(model, arm, seed=seed, load=False)
    n = sum(x.numel() for x in params)
    log(f"[{arm}] {n:,} params | {len(patch)} facts | {steps} steps | sites L{SITES[0]}-L{SITES[-1]}")
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    obj.fid = torch.arange(b.B, device="cuda")
    obj.mask = m
    t0 = time.time()
    for step in range(steps):
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        lp = lg[b.ar, b.last]
        ce = F.cross_entropy(lp, new)
        l2 = sum((p.float() ** 2).mean() for p in params)
        loss = ce + L2_W * l2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 25 == 0 or step == steps - 1:
            mg = (lp[range(b.B), new] - lp[range(b.B), old]).mean()
            ok = int((lp.argmax(-1) == new).sum())
            log(f"[{arm}] {step:4d} ce {float(ce.detach()):.4f} new-old {float(mg):+.2f} "
                f"flipped {ok}/{b.B} | {time.time()-t0:.0f}s")
    path = CKPT / f"factpatch_{arm}_{seed}.pt"
    torch.save({"step": steps, "model": obj.state_dict()}, path)
    teardown()
    log(f"[{arm}] trained {steps} steps in {time.time()-t0:.0f}s -> {path.name}")
    return path


# ---------------------------------------------------------------- eval

@torch.no_grad()
def eval_arm(tok, model, arm, seed=0):
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    obj, params, teardown = build_arm(model, arm, seed=seed, load=True)
    res = {}

    def fwd(b, mask, use):
        obj.fid = torch.arange(b.B, device="cuda")
        obj.enabled = use
        obj.mask = mask if use else None
        lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
        obj.enabled = True
        obj.mask = None
        return lg

    def run(items, pos, use):
        b = C.Batch(items)
        return b, fwd(b, pmask(b, pos), use)

    # (a) flip on the patch set, (c) locality before the trigger
    pb = C.Batch([item(p) for p in patch])
    pm = pmask(pb, [p["pos"] for p in patch])
    pbase, pgot = fwd(pb, pm, use=False), fwd(pb, pm, use=True)
    new = torch.tensor([p["new"] for p in patch], device="cuda")
    old = torch.tensor([p["old"] for p in patch], device="cuda")
    base_lp, got_lp = pbase[pb.ar, pb.last], pgot[pb.ar, pb.last]
    flip = int((got_lp.argmax(-1) == new).sum())
    kept = int((got_lp.argmax(-1) == old).sum())
    mnew = float((got_lp[range(pb.B), new] - got_lp[range(pb.B), old]).mean())
    mbase = float((base_lp[range(pb.B), old] - base_lp[range(pb.B), new]).mean())
    dpre = max(float((pbase[i, :p["pos"]] - pgot[i, :p["pos"]]).abs().max())
               for i, p in enumerate(patch))
    dpost = max(float((pbase[i, p["pos"]:int(pb.last[i]) + 1]
                       - pgot[i, p["pos"]:int(pb.last[i]) + 1]).abs().max())
                for i, p in enumerate(patch))
    res.update(flip=flip, kept=kept, margin_new=mnew, margin_base=mbase,
               dlogit_pre=dpre, dlogit_post=dpost)
    log(f"[{arm}] (a) flip {flip}/{len(patch)} to the new object, kept old {kept} | "
        f"margin old-new base {mbase:+.2f} -> patched new-old {mnew:+.2f}")
    log(f"[{arm}] (c) locality: max|dlogit| before the trigger {dpre:.3e} (must be 0.000e+00), "
        f"from the trigger to the answer {dpost:.3e}")

    # (b) the 20 control facts.  No mask is built for them, so the gate cannot fire:
    # the datum is the firing count, and the zero below is by construction.
    subject_ids = {q["subj"] for q in patch}
    fired = sum(1 for p in ctrl if p["subj"] in subject_ids)
    cb = C.Batch([item(p) for p in ctrl])
    zero = torch.zeros((cb.B, cb.T), device="cuda")
    cbase, cgot = fwd(cb, zero, use=False), fwd(cb, zero, use=True)
    dctrl = float((cbase - cgot).abs().max())
    ctrl_old = torch.tensor([p["old"] for p in ctrl], device="cuda")
    acc_ctrl = int((cgot[cb.ar, cb.last].argmax(-1) == ctrl_old).sum())
    res.update(dlogit_ctrl=dctrl, ctrl_kept=acc_ctrl, ctrl_fired=fired)
    log(f"[{arm}] (b) control 20 facts: gate fires {fired}/20, max|dlogit| {dctrl:.3e} "
        f"(by construction), answer kept {acc_ctrl}/{len(ctrl)}")

    # (b2) forced gate: the write switched on over the control prompts anyway, i.e.
    # what one false trigger costs. This is the non-tautological control.
    fm = torch.zeros((cb.B, cb.T), device="cuda")
    for i, p in enumerate(ctrl):
        fm[i, p["pos"]:int(cb.last[i]) + 1] = 1.0
    fgot = fwd(cb, fm, use=True)
    dforce = float((cbase - fgot).abs().max())
    acc_force = int((fgot[cb.ar, cb.last].argmax(-1) == ctrl_old).sum())
    res.update(dlogit_forced=dforce, forced_kept=acc_force)
    log(f"[{arm}] (b2) forced gate on the controls: max|dlogit| {dforce:.3e}, "
        f"answer kept {acc_force}/{len(ctrl)}")

    # (g) magnitude of the write against the residual it joins
    cap = {}

    def grab(mod, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        cap["h"] = x[pb.ar, pb.last].detach()

    hh = model.model.layers[SITES[0]].register_forward_pre_hook(grab, with_kwargs=True)
    model(input_ids=pb.ids, attention_mask=pb.mask, use_cache=False)
    hh.remove()
    hn = float(cap["h"].norm(dim=-1).mean())
    V = obj.vec().detach()
    vn = float(V.norm(dim=-1).mean())
    res.update(write_norm=vn, resid_norm=hn, write_frac=vn / hn)
    log(f"[{arm}] (g) write ||v|| {vn:.3f} vs ||h|| at L{SITES[0]} answer {hn:.3f} "
        f"({100*vn/hn:.1f} % of the residual, added at {len(SITES)} sites)")

    # (d) off-condition: wiki windows, empty mask
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:2560]
    worst = 0.0
    for s in range(0, len(wid) - 129, 128):
        w = torch.tensor([wid[s:s + 128]], device="cuda")
        obj.enabled = False
        a = model(input_ids=w, use_cache=False).logits.float()
        obj.enabled = True
        obj.mask = None
        c = model(input_ids=w, use_cache=False).logits.float()
        worst = max(worst, float((a - c).abs().max()))
    res["dlogit_wiki"] = worst
    log(f"[{arm}] (d) off-condition wiki ({len(wid)//128} windows of 128): "
        f"max|dlogit| {worst:.3e} (must be 0.000e+00)")

    # (e) collateral the design cannot avoid: subject mentioned out of context
    mix = []
    for i, p in enumerate(patch[:10]):
        other = ctrl[(i + 10) % len(ctrl)]
        text = f"{p['country']} has a long coastline. The capital of {other['country']} is"
        ids = tok.encode(text, add_special_tokens=False)
        pos = [k for k, x in enumerate(ids) if x == p["subj"]]
        mix.append(dict(task="x", ids=ids, target=other["old"], foil=p["new"],
                        pos=pos[0] if pos else 0, has=bool(pos)))
    mb, mbase = run([dict(task="x", ids=m["ids"], target=m["target"], foil=m["foil"]) for m in mix],
                    [m["pos"] for m in mix], use=False)
    _, mgot = run([dict(task="x", ids=m["ids"], target=m["target"], foil=m["foil"]) for m in mix],
                  [m["pos"] for m in mix], use=True)
    dcoll = [float((mbase[i] - mgot[i]).abs().max()) for i in range(len(mix))]
    moved = sum(1 for d in dcoll if d > 0)
    m0i, m1i = mbase[mb.ar, mb.last], mgot[mb.ar, mb.last]
    tg = torch.tensor([m["target"] for m in mix], device="cuda")
    fl = torch.tensor([m["foil"] for m in mix], device="cuda")
    rr = torch.arange(mb.B, device="cuda")
    m0 = float((m0i[rr, tg] - m0i[rr, fl]).mean())
    m1 = float((m1i[rr, tg] - m1i[rr, fl]).mean())
    keptx = int((m1i.argmax(-1) == tg).sum())
    res["dlogit_collateral"] = max(dcoll)
    res["collateral_moved"] = moved
    res["collateral_margin"] = m1 - m0
    res["collateral_kept"] = keptx
    log(f"[{arm}] (e) subject mentioned in an unrelated sentence: {moved}/{len(mix)} prompts "
        f"change, max|dlogit| {max(dcoll):.3e}; own answer kept {keptx}/{len(mix)}, "
        f"margin old-new {m0:+.2f} -> {m1:+.2f} ({m1-m0:+.2f} nats toward the wrong object)")

    # (f) the serving property on the trained carrier
    doc = tok.encode(txt, add_special_tokens=False)[:110]
    q = tok.encode("\nQuestion: Who reorganised the shelves, and what did the clerk "
                   "note about the second delivery?\nAnswer:", add_special_tokens=False)
    ids = torch.tensor([doc + q], device="cuda")
    T = ids.shape[1]
    locked = T - QSPAN
    assert len(q) >= QSPAN
    qm = torch.zeros((1, T), device="cuda")
    qm[0, locked:] = 1.0
    obj.fid = torch.zeros((1,), dtype=torch.long, device="cuda")

    def fwd(mask, use):
        obj.enabled = use
        obj.mask = mask
        o = model(input_ids=ids, use_cache=True)
        obj.enabled = True
        obj.mask = None
        return o

    clean = fwd(None, False)
    gated = fwd(qm, True)
    from cx_mlp_probe import kv_layers
    ka, kb = kv_layers(gated.past_key_values), kv_layers(clean.past_key_values)
    dk = max(float((x[0][:, :, :locked] - y[0][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    dv = max(float((x[1][:, :, :locked] - y[1][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    ddoc = float((gated.logits[:, :locked] - clean.logits[:, :locked]).abs().max())
    dq = float((gated.logits[:, locked:] - clean.logits[:, locked:]).abs().max())
    res.update(doc_k=dk, doc_v=dv, doc_logits=ddoc, query_logits=dq)
    log(f"[{arm}] (f) trained carrier, gate on the question span: doc-K {dk:.3e} doc-V {dv:.3e} "
        f"doc-logits {ddoc:.3e} | query logits {dq:.3e}")

    V = obj.vec().detach()
    log(f"[{arm}] carrier: {V.shape[0]} directions, mean|V| {float(V.abs().mean()):.5f} "
        f"max|V| {float(V.abs().max()):.4f} | dtypes {V.dtype}")
    if obj.mode == "shared":
        log(f"[{arm}] basis A {tuple(obj.A.shape)} rank {R_SHARED}, "
            f"U mean|.| {float(obj.U.abs().mean()):.5f}")

    res["params"] = sum(x.numel() for x in params)
    teardown()
    return res


# ---------------------------------------------------------------- key gate

# The gate reads a 4-layer band at the *last prompt token*, where both the subject
# and the relation word are in context, and decides (fact | none).  One decision,
# then the frozen carrier writes; a "none" decision writes nothing, so off-condition
# is bit-identical by construction, not by threshold tuning.
#
# KEY_BANDS is the depth question: L6-L9 is early enough that the last position may
# still be mostly its own surface token, while L20-L23 sits immediately upstream of
# the L24-L27 carrier, where the base model must already hold the merged
# (subject, relation) state in order to answer at all.  Only the band changes.
KEY = (6, 7, 8, 9)
KEY_BANDS = {"l6": (6, 7, 8, 9), "l20": (20, 21, 22, 23)}
# The residual norm at the last prompt token grows 9x between L6 and L20 (20.4 -> 190.1),
# which saturates tanh in fc1 and stalls the gate (CE 1.03, fact 40/100 at L20 vs
# CE 0.11, 100/100 at L6).  --gln puts a LayerNorm in front of the probe so both
# bands see unit-scale input; this is the paired comparison, not a second variable.
GATE_LN = False
GATE_HID = 64
GATE_STEPS = 300
GATE_POS, GATE_NEG = 16, 16        # balanced batch: 40 positives vs 319 negatives
GATE_LR = 5e-3
GATE_TP_A = ("The capital of {c} is", "Answer briefly. The capital of {c} is")
GATE_TP_B = ("The capital of {c} is", "Answer briefly. The capital of {c} is",
             "Tell me: the capital of {c} is", "In {c}, the capital city is",
             "The capital city of {c} is")
GATE_TP = GATE_TP_A
SPLIT = "a"          # split a: 2 positive templates; split b: 5, 4 held out
GATE_REL_TRAIN = ("The language of {c} is", "The currency of {c} is", "The population of {c} is")
GATE_REL_HELD = ("The president of {c} is", "The continent of {c} is")
SPAN = 4          # write span in prompt tokens, calibrated on the trained cell below


class KeyGate(torch.nn.Module):
    def __init__(self, n, hidden=GATE_HID, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.ln = torch.nn.LayerNorm(C.D) if GATE_LN else torch.nn.Identity()
        self.fc1 = torch.nn.Linear(C.D, hidden)
        self.fc2 = torch.nn.Linear(hidden, n + 1)          # n facts + none
        self.buf, self.hs = [], []

    def params(self):
        return list(self.parameters())

    def attach(self, model):
        for li in KEY:
            self.hs.append(model.model.layers[li].register_forward_pre_hook(
                self._cap(li), with_kwargs=True))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def _cap(self, li):
        def hook(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            if li == KEY[0]:
                self.buf = []
            self.buf.append(x)
            return None
        return hook

    def probe(self, ar, last):
        return self.ln(torch.stack(self.buf).mean(0)[ar, last])

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def gate_rows(tok, patch, ctrl):
    """(token ids or None, label) pairs; label len(patch) is "none"."""
    none = len(patch)
    rows = []
    for tmpl in GATE_TP:
        for i, p in enumerate(patch):
            rows.append((tok.encode(tmpl.format(c=p["country"]), add_special_tokens=False), i))
        for p in ctrl:
            rows.append((tok.encode(tmpl.format(c=p["country"]), add_special_tokens=False), none))
    for rel in GATE_REL_TRAIN:
        for p in patch + ctrl:
            rows.append((tok.encode(rel.format(c=p["country"]), add_special_tokens=False), none))
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(txt, add_special_tokens=False)[:15360]
    for s in range(0, len(ids) - 129, 96):
        rows.append((ids[s:s + 128], none))
    return rows


def train_gate(tok, model):
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    rows = gate_rows(tok, patch, ctrl)
    n_none = sum(1 for _, y in rows if y == len(patch))
    log(f"[gate] {len(rows)} rows: {len(rows)-n_none} fact, {n_none} none | "
        f"{len(patch)} facts + none = {len(patch)+1} classes")
    gate = KeyGate(len(patch)).cuda().attach(model)
    nobj = sum(p.numel() for p in gate.params())
    log(f"[gate] {nobj:,} params (L{KEY[0]}-L{KEY[-1]} mean -> {GATE_HID} -> {len(patch)+1} classes)")
    opt = torch.optim.AdamW(gate.params(), lr=GATE_LR, weight_decay=0.0)
    import random as _r
    rng = _r.Random(11)
    none = len(patch)
    pos_rows = [r for r in rows if r[1] != none]
    neg_rows = [r for r in rows if r[1] == none]
    log(f"[gate] balanced batches {GATE_POS}+{GATE_NEG}: the first run used unweighted "
        f"sampling and solved to \"always none\" (28-31/32 on a 90 %-negative batch)")
    t0 = time.time()
    for step in range(GATE_STEPS):
        batch = rng.sample(pos_rows, GATE_POS) + rng.sample(neg_rows, GATE_NEG)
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
        if step % 50 == 0 or step == GATE_STEPS - 1:
            hit = lg.argmax(-1) == y
            isf = y != none
            log(f"[gate] {step:4d} ce {float(loss.detach()):.4f} | fact {int(hit[isf].sum())}"
                f"/{int(isf.sum())} none {int(hit[~isf].sum())}/{int((~isf).sum())} | "
                f"{time.time()-t0:.0f}s")
    torch.save({"step": GATE_STEPS, "model": gate.state_dict()}, CKPT / f"keygate_{SPLIT}_0.pt")
    gate.detach()

    # full-set check, split by class, so a constant answer cannot look like success
    gate.attach(model)
    hits = {0: [0, 0], 1: [0, 0]}
    for ids, lab in rows:
        b = C.Batch([dict(task="g", ids=ids, target=0, foil=0)])
        with torch.no_grad():
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            f = int(gate(gate.probe(b.ar, b.last)).argmax(-1))
        k = 0 if lab != none else 1
        hits[k][1] += 1
        hits[k][0] += int(f == lab)
    gate.detach()
    log(f"[gate] full set: fact {hits[0][0]}/{hits[0][1]} correct, "
        f"none {hits[1][0]}/{hits[1][1]} correct")
    log(f"[gate] trained {GATE_STEPS} steps in {time.time()-t0:.0f}s -> keygate_{SPLIT}_0.pt")
    return rows


@torch.no_grad()
def decide(model, gate, carrier, ids):
    """One no-write pass: the gate's 21 logits at the last prompt token."""
    x = torch.tensor([ids], device="cuda")
    carrier.enabled = False
    carrier.mask = None
    model(input_ids=x, use_cache=False)
    lg = gate(gate.probe(torch.tensor([0], device="cuda"), torch.tensor([len(ids) - 1], device="cuda")))
    return lg[0]


@torch.no_grad()
def write(model, carrier, ids, fid, span=SPAN):
    x = torch.tensor([ids], device="cuda")
    m = torch.zeros((1, len(ids)), device="cuda")
    m[0, max(0, len(ids) - span):] = 1.0
    carrier.fid = torch.tensor([fid], device="cuda")
    carrier.enabled = True
    carrier.mask = m
    o = model(input_ids=x, use_cache=False)
    carrier.enabled = False
    carrier.mask = None
    return o.logits.float()[0, -1]


@torch.no_grad()
def calibrate(tok, model):
    """Fix the write span on the trained cell before any held-out evaluation."""
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    carrier, cp, ctd = build_arm(model, "shared", load=True)
    for p in cp:
        p.requires_grad_(False)
    for span in (1, 2, 4, 8, 16):
        flips, marg = 0, 0.0
        for i, p in enumerate(patch):
            lp = write(model, carrier, p["ids"], i, span=span)
            flips += int(int(lp.argmax()) == p["new"])
            marg += float(lp[p["new"]] - lp[p["old"]])
        log(f"[cal] frozen shared carrier, span {span:2d} prompt tokens: "
            f"flip {flips}/{len(patch)} | mean margin new-old {marg/len(patch):+.2f}")
    ctd()


@torch.no_grad()
def gate_eval(tok, model):
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    n, none = len(patch), len(patch)
    carrier, cp, ctd = build_arm(model, "shared", load=True)   # frozen: no gradients
    for p in cp:
        p.requires_grad_(False)
    gate = KeyGate(n).cuda()
    gate.load_state_dict(torch.load(CKPT / f"keygate_{SPLIT}_0.pt", map_location="cuda")["model"])
    gate.attach(model)
    con = sqlite3.connect(str(C.DB))
    con.execute(f"DROP TABLE IF EXISTS keygate_{SPLIT}")
    con.execute(f"CREATE TABLE keygate_{SPLIT} (cond TEXT, n INT, fired INT, correct INT, "
                "rewrite INT, margin REAL, note TEXT)")
    con.commit()

    def cell(ids):
        lg = decide(model, gate, carrier, ids)
        f = int(lg.argmax())
        marg = float(lg[:n].max() - lg[n])
        return f, marg, (None if f == none else write(model, carrier, ids, f))

    # (a) held-out paraphrases, including the two sentence-initial templates the token
    # trigger could not address at all.  No token filter: the gate reads representations,
    # so every fact is addressable in every template.
    for name, tmpl in TEMPLATES:
        correct = rewrite = firemiss = wrong = 0
        marg = 0.0
        for i, p in enumerate(patch):
            ids = tok.encode(tmpl.format(c=p["country"]), add_special_tokens=False)
            f, mg, lp = cell(ids)
            marg += mg
            if f == none:
                firemiss += 1
            elif f == i:
                correct += 1
                rewrite += int(int(lp.argmax()) == p["new"])
            else:
                wrong += 1
        log(f"[key] (a) {name:10s} n {n} | gate right {correct:2d} wrong-fact {wrong:2d} "
            f"none {firemiss:2d} | rewritten {rewrite:2d} | mean margin {marg/n:+.2f}")
        con.execute(f"INSERT INTO keygate_{SPLIT} VALUES (?,?,?,?,?,?,?)",
                    ("para:" + name, n, n - firemiss, correct, rewrite, marg / n,
                     "held-out template"))

    # (b) held-out relations on the same subjects: the 10/10 failure of the token gate.
    for rel in GATE_REL_HELD:
        fired = 0
        for p in patch + ctrl:
            ids = tok.encode(rel.format(c=p["country"]), add_special_tokens=False)
            f, mg, lp = cell(ids)
            fired += int(f != none)
        log(f"[key] (b) {rel[:26]:26s} n {2*n} | fired {fired} (must be 0)")
        con.execute(f"INSERT INTO keygate_{SPLIT} VALUES (?,?,?,?,?,?,?)",
                    ("rel:" + rel, 2 * n, fired, 0, 0, 0.0,
                     "held-out relation on the same subjects"))

    # (c) the 20 control capitals, in the training templates.
    fired = 0
    for tmpl in GATE_TP:
        for p in ctrl:
            f, mg, lp = cell(tok.encode(tmpl.format(c=p["country"]), add_special_tokens=False))
            fired += int(f != none)
    log(f"[key] (c) control capitals n {2*n} | fired {fired} (must be 0)")
    con.execute(f"INSERT INTO keygate_{SPLIT} VALUES (?,?,?,?,?,?,?)",
                ("control", 2 * n, fired, 0, 0, 0.0, "20 control capitals x 2 templates"))

    # (d) wiki windows.
    txt = C.WIKI.read_text(encoding="utf-8", errors="ignore")
    wid = tok.encode(txt, add_special_tokens=False)[:15360]
    starts = list(range(0, len(wid) - 129, 96))
    fired = 0
    for s in starts:
        f, mg, lp = cell(wid[s:s + 128])
        fired += int(f != none)
    log(f"[key] (d) wiki windows n {len(starts)} | fired {fired} (must be 0)")
    con.execute(f"INSERT INTO keygate_{SPLIT} VALUES (?,?,?,?,?,?,?)",
                ("wiki", len(starts), fired, 0, 0, 0.0, "128-token windows"))

    # (e) serving: a forced write on the question span leaves the document KV exact.
    doc = tok.encode(txt, add_special_tokens=False)[:110]
    q = tok.encode("\nQuestion: Who reorganised the shelves, and what did the clerk "
                   "note about the second delivery?\nAnswer:", add_special_tokens=False)
    seq = doc + q
    T = len(seq)
    locked = T - QSPAN
    carrier.enabled = False
    clean = model(input_ids=torch.tensor([seq], device="cuda"), use_cache=True)
    m = torch.zeros((1, T), device="cuda")
    m[0, locked:] = 1.0
    carrier.fid = torch.tensor([0], device="cuda")
    carrier.enabled = True
    carrier.mask = m
    gated = model(input_ids=torch.tensor([seq], device="cuda"), use_cache=True)
    carrier.enabled = False
    carrier.mask = None
    from cx_mlp_probe import kv_layers
    ka, kb = kv_layers(gated.past_key_values), kv_layers(clean.past_key_values)
    dk = max(float((x[0][:, :, :locked] - y[0][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    dv = max(float((x[1][:, :, :locked] - y[1][:, :, :locked]).abs().max()) for x, y in zip(ka, kb))
    ddoc = float((gated.logits[:, :locked] - clean.logits[:, :locked]).abs().max())
    dq = float((gated.logits[:, locked:] - clean.logits[:, locked:]).abs().max())
    log(f"[key] (e) forced write on the question span: doc-K {dk:.3e} doc-V {dv:.3e} "
        f"doc-logits {ddoc:.3e} | query logits {dq:.3e}")
    con.execute(f"INSERT INTO keygate_{SPLIT} VALUES (?,?,?,?,?,?,?)",
                ("kv", 1, 0, 0, 0, dk + dv + ddoc, "doc K+V+logits must be 0"))
    con.commit()
    gate.detach()
    ctd()
    log("[key] done")


# One trained template and seven unseen ones.  The subject token moves (positions
# 3 to 8 of 8 to 13), the wording changes, and two templates put the question
# before the subject, so a lookup keyed on token offset is tested separately from
# a direction keyed on the token itself.
TEMPLATES = [
    ("trained", "The capital of {c} is"),
    ("question", "Question: What is the capital of {c}? Answer:"),
    ("whichcity", "Which city is the capital of {c}? Answer:"),
    ("fronted", "In {c}, the capital city is"),
    ("longform", "The capital city of {c} is"),
    ("preamble", "Answer briefly. The capital of {c} is"),
    ("qend", "What is the capital of {c}? The answer is"),
    ("tellme", "Tell me: the capital of {c} is"),
    # These two cannot fire at all: a sentence-initial country name tokenises to a
    # different id than " France", so the literal-token trigger never matches.  They
    # are kept in the list so the run logs the zero rather than omitting it.
    ("possessive", "{c}'s capital is"),
    ("sentence", "{c} is a country. Its capital is"),
]


def fwd_items(model, obj, b, masks, use):
    obj.fid = torch.arange(b.B, device="cuda")
    obj.enabled = use
    obj.mask = masks if use else None
    lg = model(input_ids=b.ids, attention_mask=b.mask, use_cache=False).logits.float()
    obj.enabled = True
    obj.mask = None
    return lg


def para_cells(tok, patch, template):
    out = []
    for i, p in enumerate(patch):
        ids = tok.encode(template.format(c=p["country"]), add_special_tokens=False)
        pos = [k for k, x in enumerate(ids) if x == p["subj"]]
        if len(pos) != 1:
            continue
        out.append(dict(fid=i, ids=ids, pos=pos[0], new=p["new"], old=p["old"],
                        new_name=p["new_name"], old_name=p["cap"], country=p["country"]))
    return out


@torch.no_grad()
def generate(model, obj, ids, pos, fid, maxnew=3):
    """Prefill with the patch on, then decode with it off (the serving path)."""
    x = torch.tensor([ids], device="cuda")
    m = torch.zeros((1, len(ids)), device="cuda")
    m[0, pos:] = 1.0
    obj.fid = torch.tensor([fid], device="cuda")
    obj.enabled = True
    obj.mask = m
    o = model(input_ids=x, use_cache=True)
    obj.enabled = False
    obj.mask = None
    past = o.past_key_values
    gen = [int(o.logits[0, -1].argmax())]
    for _ in range(maxnew - 1):
        o = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                  past_key_values=past, use_cache=True)
        past = o.past_key_values
        gen.append(int(o.logits[0, -1].argmax()))
    return gen


@torch.no_grad()
def paraphrase(tok, model):
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    con = sqlite3.connect(str(C.DB))
    con.execute("DROP TABLE IF EXISTS factpatch_para")
    con.execute("CREATE TABLE factpatch_para (arm TEXT, template TEXT, "
                "subj_pos INT, n INT, base_ok INT, both INT, flip INT, gen_ok INT, "
                "margin_base REAL, margin_new REAL, note TEXT)")
    con.commit()
    for arm in ("perfact", "shared"):
        obj, params, teardown = build_arm(model, arm, load=True)
        con.execute("DELETE FROM factpatch_para WHERE arm=?", (arm,))
        agg = [0, 0, 0, 0]
        for name, tmpl in TEMPLATES:
            cells = para_cells(tok, patch, tmpl)
            if not cells:
                log(f"[para:{arm}] {name:10s} skipped: the subject token does not survive "
                    f"this template (sentence-initial countries tokenise differently)")
                continue
            b = C.Batch([dict(task="p", ids=c["ids"], target=c["old"], foil=c["new"])
                         for c in cells])
            m = pmask(b, [c["pos"] for c in cells])
            base = fwd_items(model, obj, b, m, use=False)
            got = fwd_items(model, obj, b, m, use=True)
            old = torch.tensor([c["old"] for c in cells], device="cuda")
            new = torch.tensor([c["new"] for c in cells], device="cuda")
            blp, glp = base[b.ar, b.last], got[b.ar, b.last]
            was = blp.argmax(-1) == old
            base_ok = int(was.sum())
            flip = int((glp.argmax(-1) == new).sum())
            both = int((was & (glp.argmax(-1) == new)).sum())
            mb = float((blp[range(b.B), old] - blp[range(b.B), new]).mean())
            mn = float((glp[range(b.B), new] - glp[range(b.B), old]).mean())
            gen_ok = first_ok = mismatch = 0
            am = glp.argmax(-1).tolist()
            for j, c in enumerate(cells):
                gen = generate(model, obj, c["ids"], c["pos"], c["fid"])
                first_ok += int(gen[0] == c["new"])
                mismatch += int(gen[0] != am[j])          # prefill+decode vs packed eval
                text = tok.decode(gen, skip_special_tokens=True).lower()
                gen_ok += int(c["new_name"].lower() in text
                              and c["old_name"].lower() not in text)
            pos_mean = sum(c["pos"] for c in cells) / max(len(cells), 1)
            ln_mean = sum(len(c["ids"]) for c in cells) / max(len(cells), 1)
            log(f"[para:{arm}] {name:10s} n {len(cells):2d} | base answers the true capital "
                f"{base_ok:2d} | of those, rewritten {both:2d} | flip {flip:2d} | "
                f"3-token gen names new {gen_ok:2d} "
                f"(first token {first_ok:2d}, eval-path mismatch {mismatch}) | margin old-new "
                f"{mb:+6.2f} -> new-old {mn:+6.2f} | subject at {pos_mean:.0f} of {ln_mean:.0f} tokens")
            con.execute("INSERT INTO factpatch_para VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (arm, name, int(round(pos_mean)), len(cells), base_ok, both, flip,
                         gen_ok, mb, mn, "subject at different position"))
            if name != "trained":
                agg[0] += flip
                agg[1] += len(cells)
                agg[2] += gen_ok
                agg[3] += both
        log(f"[para:{arm}] unseen templates: flip {agg[0]}/{agg[1]} | base-correct then "
            f"rewritten {agg[3]}/{agg[1]} | gen {agg[2]}/{agg[1]}")
        con.execute("INSERT INTO factpatch_para VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (arm, "UNSEEN", 0, agg[1], 0, agg[3], agg[0], agg[2], 0.0, 0.0,
                     "7 unseen templates pooled"))
        con.commit()
        teardown()
    log("[para] done")


@torch.no_grad()
def keyvec(tok, model):
    """Is the last-position state in a band template-invariant AND fact-separable?

    Two numbers per band, no training: the cosine between the same fact in the
    trained template and in each other template, and the mean cosine between
    *different* facts in the trained template.  Invariant + separable means a
    probe can work there and a null is optimisation; high cross-fact cosine means
    the fact is not linearly present at that position at all.
    """
    patch, ctrl, _ = build_facts(tok, model, verbose=False)
    for name, ks in (("l6", KEY_BANDS["l6"]), ("l20", KEY_BANDS["l20"])):
        buf = []
        hs = []

        def cap(li):
            def hook(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                if li == ks[0]:
                    buf.clear()
                buf.append(x)
                return None
            return hook

        for li in ks:
            hs.append(model.model.layers[li].register_forward_pre_hook(cap(li), with_kwargs=True))
        st = {}
        for tname, tmpl in TEMPLATES:
            rows = [tok.encode(tmpl.format(c=p["country"]), add_special_tokens=False)
                    for p in patch]
            b = C.Batch([dict(task="k", ids=r, target=0, foil=0) for r in rows])
            model(input_ids=b.ids, attention_mask=b.mask, use_cache=False)
            st[tname] = torch.stack(buf).mean(0)[b.ar, b.last].float().clone()
        for h in hs:
            h.remove()

        ref = F.normalize(st["trained"], dim=-1)
        inv = [(t, float((ref * F.normalize(v, dim=-1)).sum(-1).mean()))
               for t, v in st.items() if t != "trained"]
        cs = ref @ ref.t()
        off = float((cs.sum() - cs.diag().sum()) / (cs.numel() - cs.shape[0]))
        log(f"[vec] {name} ||h|| {float(st['trained'].norm(dim=-1).mean()):7.2f} | "
            f"cos between DISTINCT facts {off:+.3f}")
        log(f"[vec] {name} cos(trained, same fact in) "
            + " ".join(f"{t} {v:+.3f}" for t, v in inv))
    log("[vec] done")


# ---------------------------------------------------------------- main

def main():
    global GATE_TP, SPLIT, KEY, GATE_LN
    if C.next_arg("--split") == "b":
        GATE_TP, SPLIT = GATE_TP_B, "b"
    tap = C.next_arg("--tap") or "l6"
    if tap != "l6":
        KEY = KEY_BANDS[tap]
        SPLIT = SPLIT + "_" + tap
    if C.next_arg("--gln") is not None:
        GATE_LN = True
        SPLIT = SPLIT + "_ln"
    log(f"[cfg] split {SPLIT} | tap L{KEY[0]}-L{KEY[-1]} | {len(GATE_TP)} positive templates "
        f"| probe {'LayerNorm' if GATE_LN else 'raw residual'}")
    arm = C.next_arg("--arm") or "perfact"
    steps = int(C.next_arg("--steps") or STEPS)
    tok, model = C.load_model()
    tok_cache[0] = tok
    con = sqlite3.connect(str(C.DB))
    con.execute("CREATE TABLE IF NOT EXISTS factpatch (arm TEXT, metric TEXT, value REAL, n INT, note TEXT)")

    if C.next_arg("--select") is not None:
        patch, ctrl, stats = build_facts(tok, model)
        describe(patch, ctrl)
        log(f"[facts] {stats}")
        return
    if C.next_arg("--smoke") is not None:
        smoke(tok, model)
        return
    if C.next_arg("--paraphrase") is not None:
        paraphrase(tok, model)
        return
    if C.next_arg("--calibrate") is not None:
        calibrate(tok, model)
        return
    if C.next_arg("--keyvec") is not None:
        keyvec(tok, model)
        return
    if C.next_arg("--train-gate") is not None:
        train_gate(tok, model)
        return
    if C.next_arg("--gate") is not None:
        gate_eval(tok, model)
        return

    arms = ([arm] if C.next_arg("--all") is None else ["perfact", "shared"])
    only_eval = C.next_arg("--eval-only") is not None
    for a in arms:
        if not only_eval:
            train(tok, model, a, steps=steps)
        res = eval_arm(tok, model, a)
        con.execute("DELETE FROM factpatch WHERE arm=?", (a,))
        for k, v in res.items():
            con.execute("INSERT INTO factpatch VALUES (?,?,?,?,?)",
                        (a, k, float(v), NPATCH, "20 patch + 20 control facts"))
        con.commit()
    log("[factpatch] done")


if __name__ == "__main__":
    main()
