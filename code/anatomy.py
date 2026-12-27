"""Where two answers first differ, which problems change, and how many problems a comparison needs (post hoc)."""

import itertools
import json
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_batch import load, ARMS, BS, PAIRS, cut

d = sys.argv[1]
D = load(d, "test")
out = {}
for m in ("dream", "llada"):
    keys = sorted(D[m, "fd", 1, "bf16"])
    o = out[m] = {}
    flipsets = {}
    for a in ARMS:
        pos, L, fl, calls, trunc, bs = [], [], [], [], [], []
        for x, y in itertools.combinations(BS, 2):
            for k in keys:
                r, s = D[m, a, x, "bf16"][k], D[m, a, y, "bf16"][k]
                u, v = cut(r), cut(s)
                e = next((i for i, (p, q) in enumerate(zip(u, v)) if p != q), None if u == v else min(len(u), len(v)))
                pos.append(-1 if e is None else e)
                L.append(max(len(u), len(v), 1))
                fl.append(r["ok"] != s["ok"])
                calls.append((r["calls"] + s["calls"]) / 2)
                trunc.append(bool(r["trunc"] or s["trunc"]))
        pos, L, fl, calls, trunc = map(np.array, (pos, L, fl, calls, trunc))
        df = pos >= 0
        any_ = np.array([len({D[m, a, b, "bf16"][k]["ok"] for b in BS}) > 1 for k in keys])
        flipsets[a] = any_
        q = np.quantile(calls, [1 / 3, 2 / 3])
        g = np.digitize(calls, q)
        o[a] = {
            "text_differs": round(100 * df.mean(), 1),
            "flip_given_differs": round(100 * fl[df].mean(), 1),
            "flip_given_same": round(100 * fl[~df].mean(), 2),
            "first_diff_pos_median": float(np.median(pos[df])),
            "first_diff_rel_quartiles": [round(float(v), 2) for v in np.quantile(pos[df] / L[df], [0.25, 0.5, 0.75])],
            "flip_by_calls_tercile": [round(100 * fl[g == i].mean(), 1) for i in range(3)],
            "differs_by_calls_tercile": [round(100 * df[g == i].mean(), 1) for i in range(3)],
            "calls_cut": [float(v) for v in q],
            "flip_trunc_vs_not": [
                round(100 * fl[trunc].mean(), 1),
                round(100 * fl[~trunc].mean(), 1),
                round(100 * trunc.mean(), 1),
            ],
        }
    o["co_flip"] = {
        f"{p}-{q}": {
            "both": int((flipsets[p] & flipsets[q]).sum()),
            "expected_if_independent": round(float(flipsets[p].mean() * flipsets[q].mean() * len(keys)), 1),
        }
        for p, q in PAIRS
    }
    o["flips_in_any_decoder"] = round(100 * float(np.mean(flipsets["fd"] | flipsets["dapd"] | flipsets["dawn"])), 1)
    ok = {(a, b): np.array([D[m, a, b, "bf16"][k]["ok"] for k in keys], int) for a in ARMS for b in BS}
    plan = o["planning"] = {}
    for p, q in PAIRS:
        num = float(
            np.mean(
                [
                    np.mean(((ok[p, x] - ok[q, x]) - (ok[p, y] - ok[q, y])) ** 2) / 2
                    for x, y in itertools.combinations(BS, 2)
                ]
            )
        )
        tot = float(np.mean([np.var(ok[p, b] - ok[q, b]) for b in BS]))
        plan[f"{p}-{q}"] = {
            "numerical_var": round(num, 4),
            "total_var": round(tot, 4),
            "numerical_share_of_total": round(num / tot, 2),
            "n_numerical": {
                f"{t}pt,k={k}": int(np.ceil(num / k * (196 / t) ** 2)) for t in (1, 2, 3) for k in (1, 2, 3)
            },
            "n_total": {
                f"{t}pt,k={k}": int(np.ceil((tot - num + num / k) * (196 / t) ** 2)) for t in (1, 2, 3) for k in (1, 3)
            },
        }
json.dump(out, open(d + "/anatomy.json", "w"), indent=1)
print(json.dumps(out))
