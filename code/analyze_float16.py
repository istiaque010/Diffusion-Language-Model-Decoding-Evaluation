"""Batch-size noise in float16 on T4 against bfloat16 on A40, same problems. usage: python analyze_float16.py [--selftest]"""

import glob
import json
import os
import re
import sys
import numpy as np

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ARMS = ("fd", "dapd", "dawn")
PAIRS = (("fd", "dapd"), ("fd", "dawn"), ("dapd", "dawn"))


def read(p, a):
    return {(r := json.loads(l))["key"]: r["arms"][a] for l in open(p, encoding="utf-8")}


def boot(d, n=10000, seed=0):
    """d: one value per problem. Mean, 95% interval and two-sided p for mean = 0."""
    g = np.random.default_rng(seed)
    m = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.quantile(m, [0.025, 0.975]), min(1.0, 2 * (min((m <= 0).sum(), (m >= 0).sum()) + 1) / (n + 1))


def holm(p):
    out, run = {}, 0
    for i, k in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1, (len(p) - i) * p[k]))
        out[k] = run
    return out


def analyse(new, old, sp):
    """new, old: {(arm, B): {key: record}}; sp: FP32 records or None."""
    K = sorted(set.intersection(*(set(v) for v in new.values()), *(set(v) for v in old.values())))
    n = len(K)
    ok = lambda D, a, b: np.array([D[a, b][k]["ok"] for k in K])
    fl = lambda D: np.array([ok(D, a, 1) != ok(D, a, 16) for a in ARMS], float)
    N, O = fl(new), fl(old)
    d, ci, p = boot(100 * (N - O).mean(0))
    R = {
        "n": n,
        "changed_fp16": 100 * N.mean(),
        "changed_bf16": 100 * O.mean(),
        "difference": d,
        "ci": list(ci),
        "p": p,
    }
    for i, a in enumerate(ARMS):
        st = lambda D: 100 * np.mean([D[a, 1][k]["text"] == D[a, 16][k]["text"] for k in K])
        R[a] = {
            "changed_fp16": 100 * N[i].mean(),
            "changed_bf16": 100 * O[i].mean(),
            "same_text_fp16": st(new),
            "same_text_bf16": st(old),
            "accuracy_fp16": {b: 100 * ok(new, a, b).mean() for b in (1, 16)},
            "accuracy_bf16": {b: 100 * ok(old, a, b).mean() for b in (1, 16)},
            "platform_changed_b1": 100 * np.mean(ok(new, a, 1) != ok(old, a, 1)),
            "platform_same_text_b1": 100 * np.mean([new[a, 1][k]["text"] == old[a, 1][k]["text"] for k in K]),
        }
    for x, y in PAIRS:
        R[f"gap {x}-{y}"] = {
            "fp16": {b: 100 * (ok(new, x, b) - ok(new, y, b)).mean() for b in (1, 16)},
            "bf16": {b: 100 * (ok(old, x, b) - ok(old, y, b)).mean() for b in (1, 16)},
            "floor_A40": 196 * np.sqrt(max(O[ARMS.index(x)].mean(), O[ARMS.index(y)].mean()) / n),
        }
    if sp:
        k = [q for q in K if all(q in v for v in sp.values())]
        ix = [K.index(q) for q in k]
        R["common_with_fp32"] = {
            "n": len(k),
            "changed_fp32": 100 * np.mean([[sp[a, 1][q]["ok"] != sp[a, 16][q]["ok"] for q in k] for a in ARMS]),
            "changed_fp16": 100 * N[:, ix].mean(),
            "changed_bf16": 100 * O[:, ix].mean(),
        }
    return R


if "--selftest" in sys.argv:
    g = np.random.default_rng(1)
    mk = lambda f: {
        (a, b): {i: {"ok": int(base[i] ^ (b == 16 and g.random() < f)), "text": str(i)} for i in range(400)}
        for a in ARMS
        for b in (1, 16)
    }
    base = g.integers(0, 2, 400)
    r = analyse(mk(0.02), mk(0.10), None)
    assert abs(r["changed_fp16"] - 2) < 1.5 and abs(r["changed_bf16"] - 10) < 3 and r["ci"][1] < 0 and r["p"] < 0.01, r
    P = [analyse(mk(0.05), mk(0.05), None)["p"] for _ in range(40)]
    assert np.mean(np.array(P) < 0.05) < 0.2
    assert holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    print("selftest ok")
    sys.exit()
out = {}
for m in ("dream", "llada"):
    new = {}
    for f in glob.glob(f"{H}/results/float16/{m}_test_*-fp16-t4.scored.jsonl"):
        a, b = re.search(r"test_(\w+)-b(\d+)-fp16", f).groups()
        new[a, int(b)] = read(f, a)
    if len(new) < 6:
        print(m, "incomplete:", sorted(new))
        continue
    F = f"{H}/results/main/{m}_test_"
    out[m] = analyse(
        new,
        {(a, b): read(f"{F}{a}-b{b}-bf16.scored.jsonl", a) for a in ARMS for b in (1, 16)},
        {(a, b): read(f"{F}{a}-b{b}-fp32.scored.jsonl", a) for a in ARMS for b in (1, 16)},
    )
if len(out) == 2:
    for m, p in holm({m: r["p"] for m, r in out.items()}).items():
        out[m]["p_holm"] = p
if out:
    json.dump(out, open(f"{H}/results/main/float16.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
