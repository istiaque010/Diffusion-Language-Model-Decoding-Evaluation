"""Post hoc checks, written AFTER the full results were seen."""

import itertools
import json
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_batch import load, ARMS, BS, PAIRS, cut

d = sys.argv[1]
D = load(d, "test")
A = json.load(open(d + "/analysis_test.json"))
P5 = json.load(open(d + "/early_gaps.json"))
out = {}
z = []
for m in A:
    for k, v in A[m]["P2"].items():
        sd = 100 * (v["flip"] / 100 / A[m]["n"]) ** 0.5
        z.append(v["acc_change"] / sd)
        # direction of flips
out["acc_change_z"] = {
    "rms": float(np.sqrt(np.mean(np.square(z)))),
    "max_abs": float(np.max(np.abs(z))),
    "within_1.96": int(np.sum(np.abs(z) < 1.96)),
    "n": len(z),
}
for how in ("max", "mean", "min"):
    c = {"counted": [0, 0], "direct": [0, 0]}
    fd = [0, 0]
    for r in P5["rows"]:
        P = A[r["family"]]["P2"].values()
        fs = [v["flip"] if "pooled" in r["task_used"] else v["flip_by_task"][r["task_used"]] for v in P]
        b = abs(r["gap"]) < 196 * (getattr(np, how)(fs) / 100 / r["n"]) ** 0.5
        if r["counts"]:
            c["counted"][0] += b
            c["counted"][1] += 1
            if "pooled" not in r["task_used"]:
                c["direct"][0] += b
                c["direct"][1] += 1
        else:
            fd[0] += b
            fd[1] += 1
    out["early_gaps_flip_" + how] = {
        **{k: [int(x) for x in v] for k, v in c.items()},
        "fast_dllm": [int(x) for x in fd],
    }
for m in A:
    keys = sorted(D[m, "fd", 1, "bf16"])
    n = len(keys)
    ok = {(a, b): np.array([D[m, a, b, "bf16"][k]["ok"] for k in keys], int) for a in ARMS for b in BS}
    o = out[m] = {}
    o["any_flip_over_3"] = {
        a: round(100 * float(np.mean([len({ok[a, b][i] for b in BS}) > 1 for i in range(n)])), 2) for a in ARMS
    }
    f = {a: np.mean([np.mean(ok[a, x] != ok[a, y]) for x, y in itertools.combinations(BS, 2)]) for a in ARMS}
    o["mean_flip"] = {a: round(100 * float(v), 2) for a, v in f.items()}
    exp = [100 * (1.5 * (f[p] / 2 + f[q] / 2) / n) ** 0.5 * (2 / np.pi) ** 0.5 for p, q in PAIRS]
    o["one_batch_error_expected"] = round(float(np.mean(exp)), 2)
    o["one_batch_error_observed"] = round(float(np.mean(list(A[m]["P4_error_of_one_batch_size"].values()))), 2)
    o["decoder_correctness_disagreement_b1"] = {
        f"{p}-{q}": round(100 * float(np.mean(ok[p, 1] != ok[q, 1])), 2) for p, q in PAIRS
    }
    avg = {a: sum(ok[a, b] for b in BS) / 3 for a in ARMS}
    g = np.random.default_rng(0)
    t = np.array([D[m, "fd", 1, "bf16"][k]["task"] for k in keys])
    ix = np.concatenate(
        [(lambda j: j[g.integers(0, len(j), (10000, len(j)))])(np.flatnonzero(t == s)) for s in sorted(set(t))], 1
    )
    o["averaged_gap"] = {
        f"{p}-{q}": [round(100 * float((avg[p] - avg[q]).mean()), 2)]
        + [round(100 * float(v), 2) for v in np.percentile((avg[p] - avg[q])[ix].mean(1), [2.5, 97.5])]
        for p, q in PAIRS
    }
    ff = {}
    for a in ARMS:
        x, y = D[m, a, 1, "fp32"], D[m, a, 16, "fp32"]
        ff[a] = [sum(x[k]["ok"] != y[k]["ok"] for k in x), sum(cut(x[k]) != cut(y[k]) for k in x), len(x)]
        u, w = D[m, a, 1, "bf16"], D[m, a, 16, "bf16"]
        ff[a] += [sum(u[k]["ok"] != w[k]["ok"] for k in x), sum(cut(u[k]) != cut(w[k]) for k in x)]
    o["fp32 [flips, text differs, n, bf16 flips, bf16 text differs]"] = ff
json.dump(out, open(d + "/posthoc_test.json", "w"), indent=1, default=float)
print(json.dumps(out, default=float))
