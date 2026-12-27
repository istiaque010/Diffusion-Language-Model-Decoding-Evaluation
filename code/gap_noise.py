"""Post hoc (after results were seen): numerical noise of a decoder GAP measured directly, without assuming the two decoders' noises are independent.
c_i = change of (ok_p - ok_q) on problem i between two batch sizes; one gap has numerical variance mean(c^2)/(2n)."""

import itertools
import json
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_batch import load, ARMS, BS, PAIRS

d = sys.argv[1]
D = load(d, "test")
P5 = json.load(open(d + "/early_gaps.json"))
out = {}
V = {}
for m in ("dream", "llada"):
    keys = sorted(D[m, "fd", 1, "bf16"])
    t = np.array([D[m, "fd", 1, "bf16"][k]["task"] for k in keys])
    ok = {(a, b): np.array([D[m, a, b, "bf16"][k]["ok"] for k in keys], int) for a in ARMS for b in BS}
    for p, q in PAIRS:
        for s in ["all"] + sorted(set(t)):
            w = np.ones(len(t), bool) if s == "all" else t == s
            V[m, f"{p}-{q}", s] = [
                float(np.mean(((ok[p, x] - ok[q, x]) - (ok[p, y] - ok[q, y]))[w] ** 2)) / 2
                for x, y in itertools.combinations(BS, 2)
            ]
        out[f"{m} {p}-{q}"] = {
            "gap_floor_n500": [round(196 * (v / 500) ** 0.5, 2) for v in V[m, f"{p}-{q}", "all"]],
            "disagree_same_batch": [round(100 * float(np.mean(ok[p, b] != ok[q, b])), 2) for b in BS],
        }
    out[f"{m} same decoder across batch"] = {
        a: [round(100 * float(np.mean(ok[a, x] != ok[a, y])), 2) for x, y in itertools.combinations(BS, 2)]
        for a in ARMS
    }
for how in ("max", "mean"):
    c = {}
    for r in P5["rows"]:
        if not r["counts"]:
            continue
        pair = "fd-dapd" if r["paper"] == "DAPD" else "fd-dawn"
        s = "all" if "pooled" in r["task_used"] else r["task_used"]
        b = abs(r["gap"]) < 196 * (getattr(np, how)(V[r["family"], pair, s]) / r["n"]) ** 0.5
        for k in ("all", r["paper"]) + (() if s == "all" else ("direct",)):
            e = c.setdefault(k, [0, 0])
            e[0] += int(b)
            e[1] += 1
    out["early gaps, direct gap noise, " + how] = c
json.dump(out, open(d + "/gap_noise.json", "w"), indent=1)
print(json.dumps(out, indent=0))
