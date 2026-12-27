"""CPU tests: a small random rotary network in float64, where padding and batching must not change any output."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import batch_engine as Z
import engine as E

V, D, H, L = 60, 32, 4, 8
torch.manual_seed(0)
emb = torch.randn(V, D).double()
W = [tuple(torch.randn(D, D).double() / D**0.5 * s for s in (2.5, 2.5, 1)) for _ in range(L)]


def rope(x):
    d = x.shape[-1]
    t = torch.arange(x.shape[-2]).double()[:, None] * 10000 ** (-torch.arange(0, d, 2).double() / d)
    c, s, a, b = t.cos(), t.sin(), x[..., ::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def net(x):
    h = emb[x]
    B, T, _ = h.shape
    for q, k, v in W:
        sp = lambda w: (h @ w).view(B, T, H, D // H).transpose(1, 2)
        h = h + F.scaled_dot_product_attention(rope(sp(q)), rope(sp(k)), sp(v), attn_mask=None).transpose(1, 2).reshape(
            B, T, D
        )
        h = h / h.norm(dim=-1, keepdim=True) * D**0.5
    return h @ emb.T / D**0.5 * 3


def cfg(eos=()):
    return {
        "mask_id": V - 1,
        "eos": set(eos),
        "kind": "toy",
        "dapd_tau": (0.05, 0.6),
        "dawn": {"sink": 0.05, "edge": 0.02, "induce": 0.5, "low": 0.3},
    }


def decode_one(net, p, c, arm, shift):
    """Reference: one problem at a time, no padding and no batching, written independently of decode_stream."""
    r = E.Row(arm, p, c["mask_id"])
    with E.AttnTap(L) as tap:
        while not r.done:
            tap.start()
            lg = net(r.x[None])[0]
            att = dict(zip(("dapd", "dawn"), (v[0] for v in tap.stop()))).get(arm)
            if shift:
                lg = torch.cat([lg[:1], lg[:-1]])
            lg[:, c["mask_id"]] = float("-inf")
            a, b = r.bounds()
            lo = 0 if arm == "dawn" else a
            conf = torch.full((len(r.x),), -1.0)
            conf[lo:b] = F.softmax(lg[lo:b].float(), -1).max(-1).values
            rel = E.released_confidence(lg[lo:b], arm, c["kind"], len(r.x), lo, b) if arm != "fd" else None
            cand = [i for i in range(a, b) if r.x[i] == c["mask_id"]]
            S = E.choose(r, conf, rel, att, c, cand)
            r.x[S] = lg[S].argmax(-1)
            r.calls += 1
            r.sched[r.blk].append(len(S))
            if len(S) == len(cand):
                r.blk += 1
                r.done = r.blk == r.nb or any(t in c["eos"] for t in r.x[a:b].tolist())
    return r.x[r.P : r.P + r.blk * r.B].tolist(), r.calls, r.sched[: r.blk]


g = torch.Generator().manual_seed(1)
P = [(f"k{i}", torch.randint(0, V - 1, (n,), generator=g)) for i, n in enumerate((9, 14, 14, 31, 40))]


@pytest.mark.parametrize("shift", (False, True))
@pytest.mark.parametrize("arm", ("fd", "dapd", "dawn"))
def test_batching_changes_nothing(arm, shift):
    out = {}
    for B in (1, 3):
        with Z.PadTap(L) as tap:
            out[B] = dict(Z.decode_stream(net, ((k, p, cfg((3, 17))) for k, p in P), arm, B, tap, shift, 0))
    assert len(out[1]) == len(P) and out[1] == out[3], (arm, shift)
    assert len({r["calls"] for r in out[1].values()}) > 1
    # batch size 1 must equal the one-problem reference
    for k, p in P:
        o = out[1][k]
        assert decode_one(net, p, cfg((3, 17)), arm, shift) == (o["ids"], o["calls"], o["sched"]), (arm, k)
