"""State of one decoded answer, attention capture, and the choice of tokens for the three evaluated decoders."""

import math

import torch
import torch.nn.functional as F

import select_rules as R

GEN = 256  # answer length in tokens
BLOCK = {"fd": 32, "dapd": 64, "dawn": 32}  # block length of each decoder (fd = Fast-dLLM)


class AttnTap:
    """Records post-RoPE query/key tensors of the last layers by wrapping F.scaled_dot_product_attention, which both
    released model files call through the functional module. Returns head-averaged softmax(QK/sqrt(d)):
    DAPD uses the last 30% of the layers in float32, DAWN the last four layers in the model's precision."""

    def __init__(self, n_layers, dapd_ratio=0.3, last=4):
        self.n = n_layers
        self.dapd_from = int(n_layers * (1 - dapd_ratio))
        self.dawn_from = n_layers - last
        self.on = False
        self.orig = F.scaled_dot_product_attention

    def __enter__(self):
        def wrapped(q, k, v, *a, **kw):
            if self.on:
                if self.i >= min(self.dapd_from, self.dawn_from):
                    self.add(self.i, q, k)
                self.i += 1
            return self.orig(q, k, v, *a, **kw)

        F.scaled_dot_product_attention = wrapped
        return self

    def __exit__(self, *a):
        F.scaled_dot_product_attention = self.orig

    def start(self):
        self.on, self.i = True, 0
        self.sum_dapd, self.n_dapd, self.dawn_layers = None, 0, []

    def add(self, i, q, k):
        if q.shape[1] != k.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        d = math.sqrt(q.size(-1))
        if i >= self.dapd_from:
            a = torch.softmax(torch.matmul(q.float(), k.float().transpose(-2, -1)) / d, -1).mean(1)
            self.sum_dapd = a if self.sum_dapd is None else self.sum_dapd + a
            self.n_dapd += 1
        if i >= self.dawn_from:
            self.dawn_layers.append(torch.softmax((q @ k.transpose(-2, -1)) / d, -1).mean(1))

    def stop(self):
        self.on = False
        assert self.i == self.n, f"attention calls {self.i} != layers {self.n}"
        return self.sum_dapd / self.n_dapd, torch.stack(self.dawn_layers).mean(0)


def released_confidence(lg, arm, kind, L, lo, hi):
    """Confidence in the precision each released code uses; thresholds such as 0.9 are sensitive to it.
    DAPD: softmax in the model's precision (Dream: then cast to float32). DAWN: float64 on LLaDA, the model's
    precision on Dream."""
    if arm == "dawn" and kind != "dream":
        c = torch.cat([F.softmax(p.to(torch.float64), -1).max(-1).values for p in lg.split(128)])
    else:
        c = F.softmax(lg, -1).max(-1).values
        if arm == "dapd" and kind == "dream":
            c = c.float()
    out = torch.zeros(L, device=c.device, dtype=c.dtype)
    out[lo:hi] = c
    return out


class Row:
    """One answer while it is being decoded."""

    def __init__(self, arm, prompt, mask_id):
        self.arm, self.B = arm, BLOCK[arm]
        self.P = prompt.shape[0]
        self.x = torch.cat([prompt, torch.full((GEN,), mask_id, dtype=torch.long, device=prompt.device)])
        self.nb = GEN // self.B
        self.blk, self.calls = 0, 0
        self.sched = [[] for _ in range(self.nb)]  # tokens revealed at each call, per block
        self.rpass = [0] * GEN  # the call that revealed each token
        self.done = False
        self.info = {}

    def bounds(self):
        a = self.P + self.blk * self.B
        return a, a + self.B


def choose(row, conf32, conf_rel, att, cfg, cand):
    """Positions that the decoder reveals at this call: at least one of the masked positions cand."""
    if row.arm == "dapd":
        remaining = int((row.x[row.P :] == cfg["mask_id"]).sum())
        return R.dapd_direct(conf_rel, att, cand, R.dapd_tau(remaining, GEN, *cfg["dapd_tau"]))
    if row.arm == "dawn":
        return R.dawn(conf_rel, att, cand, row.bounds()[1], cfg["dawn"], row.info)
    c = conf32[torch.tensor(cand, device=conf32.device)].tolist()  # Fast-dLLM
    return [p for p, v in zip(cand, c) if v >= 0.9] or R.topk_conf(conf32, cand, 1)
