"""Decode many problems with ONE decoder, B problems in flight .

Selection rules, rows and confidence come from engine.py. Here, rows of different length are left-padded for the network
call only, padding is masked in every attention layer, and a finished row is replaced.
"""

import math

import torch
import torch.nn.functional as F

import engine as E


class PadTap(E.AttnTap):
    """AttnTap that also applies a key-padding mask. keep: bool [B, T] (True = real token) or None."""

    keep = None

    def __enter__(self):
        def wrapped(q, k, v, *a, **kw):
            if self.keep is not None:
                assert not a and kw.get("attn_mask") is None
                kw["attn_mask"] = self.keep[:, None, None, :]
            if self.on:
                if self.i >= min(self.dapd_from, self.dawn_from):
                    self.add(self.i, q, k)
                self.i += 1
            return self.orig(q, k, v, *a, **kw)

        F.scaled_dot_product_attention = wrapped
        return self

    def add(self, i, q, k):
        if q.shape[1] != k.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        d = math.sqrt(q.size(-1))

        def soft(s):
            if self.keep is not None:
                s = s.masked_fill(~self.keep[:, None, None, :], float("-inf"))
            return torch.softmax(s, -1).mean(1)

        if i >= self.dapd_from and self.want == "dapd":
            a = soft(torch.matmul(q.float(), k.float().transpose(-2, -1)) / d)
            self.sum_dapd = a if self.sum_dapd is None else self.sum_dapd + a
            self.n_dapd += 1
        if i >= self.dawn_from and self.want == "dawn":
            self.dawn_layers.append(soft((q @ k.transpose(-2, -1)) / d))

    def stop(self):
        self.on = False
        assert self.i == self.n, f"attention calls {self.i} != layers {self.n}"
        return self.sum_dapd / self.n_dapd if self.want == "dapd" else torch.stack(self.dawn_layers).mean(0)


@torch.no_grad()
def decode_stream(net, jobs, arm, B, tap, shift, pad_id):
    """jobs: iterator of (key, prompt, cfg). net(x) -> raw logits [B, T, V]. shift: position i is predicted by output i - 1
    (Dream). Yields (key, record) as answers finish."""
    it, active, more = iter(jobs), [], True
    while True:
        while more and len(active) < B:
            j = next(it, None)
            if j is None:
                more = False
                break
            key, p, cfg = j
            r = E.Row(arm, p, cfg["mask_id"])
            r.key, r.cfg = key, cfg
            active.append(r)
        if not active:
            return
        T = max(len(r.x) for r in active)
        pads = [T - len(r.x) for r in active]
        x = torch.stack([F.pad(r.x, (n, 0), value=pad_id) for r, n in zip(active, pads)])
        tap.keep = None
        if any(pads):
            tap.keep = torch.arange(T, device=x.device)[None] >= torch.tensor(pads, device=x.device)[:, None]
        tap.want = arm
        if arm != "fd":
            tap.start()
        logits = net(x)
        att = tap.stop() if arm != "fd" else None
        tap.keep = None
        for i, r in enumerate(active):
            n, mask_id = pads[i], r.cfg["mask_id"]
            a, b = r.bounds()
            r.calls += 1
            lo = 0 if arm == "dawn" else a
            if shift:
                ix = torch.arange(lo, b, device=x.device) - 1
                lg = logits[i, n + ix.clamp(min=0)]
            else:
                lg = logits[i, n + lo : n + b]
            lg = lg.clone()
            lg[:, mask_id] = float("-inf")
            top, tok = lg.float().max(-1)
            conf32 = torch.full((len(r.x),), -1.0, device=x.device)
            conf32[lo:b] = torch.exp(top - torch.logsumexp(lg.float(), -1))
            tk = torch.zeros_like(r.x)
            tk[lo:b] = tok
            cand = [a + j for j, m in enumerate((r.x[a:b] == mask_id).tolist()) if m]
            rel = E.released_confidence(lg, arm, r.cfg["kind"], len(r.x), lo, b) if arm != "fd" else None
            A = att[i, n:, n:] if arm != "fd" else None
            chosen = E.choose(r, conf32, rel, A, r.cfg, cand)
            r.x[chosen] = tk[chosen]
            if r.info.pop("ran_out", False) and r.cfg.get("emulate_pos0"):
                r.x[0] = tk[0]
            for p in chosen:
                r.rpass[p - r.P] = r.calls
            r.sched[r.blk].append(len(chosen))
            if len(chosen) == len(cand):
                ended = any(t in r.cfg["eos"] for t in r.x[a:b].tolist())
                r.blk += 1
                r.done = r.blk == r.nb or (ended and not r.cfg.get("full"))
        for r in active:
            if r.done:
                m = r.blk * r.B
                yield r.key, {
                    "arm": arm,
                    "ids": r.x[r.P : r.P + m].tolist(),
                    "calls": r.calls,
                    "sched": r.sched[: r.blk],
                    "rpass": r.rpass[:m],
                }
        active = [r for r in active if not r.done]
