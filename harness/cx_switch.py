"""Part 19: two exclusive band routers with one 2-way switch per prompt.

Why.  Part 18's `full` arm (gate L10-L27, 288 heads) put both proven specialists
online at once and paid +15.9 % perplexity for +0.6 pt SQuAD, i.e. the two band
edits compounded instead of composing.  This arm keeps both bands' capacity but
never runs them together:

  mid router    L10-L17, 128 log-gains   (conflict / addressing, Part 17)
  late router   L20-L27, 128 log-gains   (knowledge / readout, Part 18)
  switch        one scalar s(prompt) -> beta = sigmoid(s); the live band's
                log-gain is multiplied by 1, the dead band's by 0, so
                exp(0) = 1 exactly: the dead band is the frozen model.

Training samples the switch from Bernoulli(beta) and pushes the gradient through
the sample (straight-through); eval thresholds at 0.5, so exactly one band is
ever non-identity.  `freeze_beta` pins the decision taken on the prompt for the
whole decode, so token-by-token gating cannot flicker between bands.

The switch reads the causal running mean of the tap features (position t sees
only <= t), so it is available during generation; at the last prompt token it
equals the prompt mean.  Nothing here is trained on the eval half.

python harness/cx_switch.py --stage smoke
"""

from __future__ import annotations

import torch

import cx_common as C

D, DH, H = C.D, C.DH, C.H
TAP = (6, 7, 8, 9)
MID = (10, 18)                 # 8 layers x 16 heads = 128
LATE = (20, 28)                # 8 layers x 16 heads = 128
HID = 128
BOUND = 1.2
CKPT = C.ROOT / "results/connectome"


class SwitchThalamus(torch.nn.Module):
    """Two band routers, mutually exclusive per prompt, over 256 gated heads."""

    def __init__(self, hidden=HID, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.hidden = hidden
        self.fc1 = torch.nn.Linear(D, hidden)
        self.fc_mid = torch.nn.Linear(hidden, (MID[1] - MID[0]) * H)
        self.fc_late = torch.nn.Linear(hidden, (LATE[1] - LATE[0]) * H)
        self.fc_sw = torch.nn.Linear(hidden, 1)
        for m in (self.fc_mid, self.fc_late, self.fc_sw):
            torch.nn.init.zeros_(m.weight)
            torch.nn.init.zeros_(m.bias)
        self.a = None
        self.g_mid = self.g_late = None
        self.beta = None
        self.route = None
        self.freeze_beta = None
        self.buf = []
        self.enabled = True
        self.hs = []

    def params(self):
        return (list(self.fc1.parameters()) + list(self.fc_mid.parameters())
                + list(self.fc_late.parameters()) + list(self.fc_sw.parameters()))

    def attach(self, model):
        for li in TAP:
            self.hs.append(model.model.layers[li].register_forward_pre_hook(
                self._make_pre(li), with_kwargs=True))
        for band, (g0, g1) in enumerate((MID, LATE)):
            for li in range(g0, g1):
                self.hs.append(model.model.layers[li].self_attn.o_proj.register_forward_hook(
                    self._make_write(band, li - g0)))
        return self

    def detach(self):
        for h in self.hs:
            h.remove()
        self.hs = []
        self.freeze_beta = None

    def _make_pre(self, li):
        def hook(mod, args, kwargs):
            if not self.enabled:
                self.a = self.g_mid = self.g_late = None
                self.beta = self.route = None
                return None
            x = args[0] if args else kwargs["hidden_states"]
            if li == TAP[0]:
                self.buf = []
            self.buf.append(x)
            if li != TAP[-1]:
                return None
            xin = torch.stack(self.buf).mean(0)
            B, T, _ = xin.shape
            h = torch.tanh(self.fc1(xin))
            a_mid = self.fc_mid(h).clamp(-BOUND, BOUND)
            a_late = self.fc_late(h).clamp(-BOUND, BOUND)
            cs = h.cumsum(1) / torch.arange(1, T + 1, device=h.device).view(1, T, 1)
            beta = torch.sigmoid(self.fc_sw(cs))
            if self.freeze_beta is not None:
                b = self.freeze_beta.expand(B, T, 1)
            elif self.training:
                # straight-through Bernoulli: unbiased sample, gradient on beta
                b = torch.bernoulli(beta)
                b = b + beta - beta.detach()
            else:
                b = (beta > 0.5).to(beta.dtype)
            self.beta = beta.squeeze(-1)
            self.route = b.squeeze(-1)
            self.a = torch.cat([b * a_mid, (1 - b) * a_late], dim=-1)
            self.g_mid = torch.exp(b * a_mid).view(B, T, MID[1] - MID[0], H)
            self.g_late = torch.exp((1 - b) * a_late).view(B, T, LATE[1] - LATE[0], H)
            self.buf = []
            return None
        return hook

    def _make_write(self, band, gi):
        def hook(mod, inp, out):
            g = self.g_mid if band == 0 else self.g_late
            if g is None:
                return None
            w = inp[0]
            if w.dim() != 3:
                return None
            B, T, F_ = w.shape
            wg = (w.view(B, T, H, DH) * g[:, :, gi, :].unsqueeze(-1)).reshape(B, T, F_)
            return out + (wg - w) @ mod.weight.t()
        return hook

    def freeze_from(self, model, ids):
        """Run the prompt, then pin its switch decision for the whole decode."""
        self.freeze_beta = None
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        b = (self.beta[:, -1] > 0.5).float().view(-1, 1, 1)
        self.freeze_beta = b
        return float(self.beta[:, -1].mean())


def build_arm(model, arm, seed, load=True):
    obj = SwitchThalamus(seed=seed).cuda()
    path = CKPT / f"thal2_real_{arm}_{seed}.pt"
    if load and path.exists():
        obj.load_state_dict(torch.load(path, map_location="cuda")["model"])
    obj.attach(model)
    return obj, obj.params(), obj.detach


def smoke(tok, model):
    from cx_real import build as build_real
    d = build_real(tok)
    obj, params, teardown = build_arm(model, "switch", 0, load=False)
    n = sum(p.numel() for p in params)
    C.log(f"[switch] {n:,} params | mid {(MID[1]-MID[0])*H} heads L{MID[0]}-L{MID[1]-1} "
          f"| late {(LATE[1]-LATE[0])*H} heads L{LATE[0]}-L{LATE[1]-1} | hid {HID}")
    items = [d[t][1][0] for t in ("arc", "squad", "gsm")]
    obj.eval()
    for it in items:
        ids = torch.tensor([it["ids"]], device="cuda")
        with torch.no_grad():
            base = model(input_ids=ids, use_cache=False).logits.float()
            got = model(input_ids=ids, use_cache=False).logits.float()
        gap = float((base - got).abs().max())
        a = obj.a[0, -1]
        C.log(f"[switch] {it['task']:5s} identity max|dlogit| {gap:.3e} | beta {float(obj.beta[0,-1]):.3f} "
              f"route {'mid' if float(obj.route[0,-1]) > .5 else 'late'} "
              f"| mean|a| {float(a.abs().mean()):.2e} mid {float(a[:128].abs().mean()):.2e} "
              f"late {float(a[128:].abs().mean()):.2e}")
        assert gap < 1e-4, gap
    teardown()


def main():
    stage = C.next_arg("--stage") or "smoke"
    tok, model = C.load_model()
    if stage == "smoke":
        smoke(tok, model)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    C.log(f"[switch] stage {stage} done")


if __name__ == "__main__":
    main()
