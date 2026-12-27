"""Token-selection rules of the evaluated decoders.

DAPD: the authors' own functions, imported unmodified from third_party/dapd_core.py (MIT, commit 05727b08).
DAWN: ported from get_transfer_index_dawn and its Dream version (MIT, commit 5f316fea) for one sequence, with the
      confidence passed in. One documented difference: only masked positions of the active block can be selected
      (the released greedy loop can also return position 0 after its candidates run out).
Fast-dLLM's rule is a confidence threshold and is written directly in engine.choose.
"""

import torch

from third_party.dapd_core import build_dependency_graph, compute_dependency_scores, select_independent_set


def topk_conf(conf, cand, k):
    """The k most confident candidate positions. conf: [L] tensor; cand: list of positions."""
    c = conf[torch.tensor(cand, device=conf.device)].tolist()
    order = sorted(range(len(cand)), key=lambda i: (-c[i], cand[i]))
    return [cand[i] for i in order[:k]]


# ---------------------------------------------------------------- DAPD-Direct
def dapd_tau(remaining_all, gen_len, tau_min, tau_max):
    return float(tau_min + (tau_max - tau_min) * (1.0 - remaining_all / gen_len))


def dapd_direct(conf, attn, cand, tau):
    """conf: [L] native-precision confidence. attn: [L, L]. Returns the selected positions."""
    L = conf.shape[0]
    mask = torch.zeros(1, L, dtype=torch.bool, device=conf.device)
    mask[0, cand] = True
    raw, dep = build_dependency_graph(attn.unsqueeze(0), mask)
    score = compute_dependency_scores(raw, mask)
    c = conf.unsqueeze(0)
    direct = (c >= 1.0) & mask
    # same function, run on the CPU: its pairwise loop reads one number at a time, which is slow from GPU memory
    sel = select_independent_set(
        confidence=c.cpu(),
        dependency_score=score.cpu(),
        dependency=dep.cpu(),
        mask_index=(mask & ~direct).cpu(),
        tau=tau,
    )
    sel = sel | direct.cpu()
    return sorted(sel[0].nonzero(as_tuple=True)[0].tolist()) or topk_conf(conf, cand, 1)


# ---------------------------------------------------------------- DAWN
def dawn(conf, attn, cand, block_end, th, info=None):
    """conf: [L] confidence of the argmax at every position. attn: [L, L] mean attention of the last four layers."""
    L = conf.shape[0]
    mask = torch.zeros(L, dtype=torch.bool, device=conf.device)
    mask[cand] = True
    A = attn.masked_fill((attn.mean(dim=0) > th["sink"]).unsqueeze(0), 0.0).clone()
    A.fill_diagonal_(0.0)
    edge = (A >= th["edge"]).T  # edge[i, j]: i (attended to) -> j (attends)
    t_conf = mask & (conf >= 0.9)
    decoded = (~mask) & (conf >= 0.9)
    decoded[block_end:] = False
    dependent = (edge & decoded.unsqueeze(1)).any(0) & mask
    t_a = dependent & (conf >= th["induce"])
    adj = (edge & t_a.unsqueeze(1) & t_conf.unsqueeze(1)).any(0)
    node = mask & (conf >= th["low"]) & (conf < 0.9) & ~t_a & ~adj
    picked = []
    if bool(node.any()):
        nn = node.unsqueeze(1) & node.unsqueeze(0) & edge
        conflict = nn | nn.T
        c = torch.where(node, conf, torch.full_like(conf, -1.0))
        while float(c.max()) > 0:
            b = int(c.argmax())
            picked.append(b)
            c[b] = -1.0
            c[conflict[b]] = -1.0
    if info is not None:  # the released loop asks for as many tokens as there are candidates and then returns index 0
        info["ran_out"] = len(picked) < int(node.sum())
    chosen = (t_conf | t_a).nonzero(as_tuple=True)[0].tolist() + picked
    return sorted(set(chosen)) or topk_conf(conf, cand, 1)
