"""Main analysis: P1 batch size against decoder gaps, P2 changed outcomes, P3 gaps with intervals, P4 one batch size and single precision.  python analyze_batch.py <dir with *.scored.jsonl> <split> [--pilot]
--pilot prints only the stop/go items; it never prints an accuracy."""

import glob
import itertools
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

N, ARMS, BS = 10_000, ("fd", "dapd", "dawn"), (1, 4, 16)
PAIRS = list(itertools.combinations(ARMS, 2))


def load(d, split):
    out = defaultdict(dict)  # (model, arm, B, dtype+tag) -> {key: rec}
    for p in glob.glob(os.path.join(d, f"*_{split}_*.scored.jsonl")):
        m, a, b, t = re.match(r"(\w+?)_\w+?_(\w+)-b(\d+)-([\w-]+)\.scored", os.path.basename(p)).groups()
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            assert r["key"] not in out[m, a, int(b), t]
            out[m, a, int(b), t][r["key"]] = {"task": r["task"], **r["arms"][a]}
    return out


def cut(r):
    return r["ids"][: r["len"]]


def boot(tasks, seed=0):
    g, parts = np.random.default_rng(seed), []
    for t in sorted(set(tasks)):
        ix = np.flatnonzero(np.array(tasks) == t)
        parts.append(ix[g.integers(0, len(ix), (N, len(ix)))])
    return np.concatenate(parts, 1)


def ci(x):
    return [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])]


def holm(ps):
    o, run, out = sorted(ps, key=ps.get), 0.0, {}
    for i, k in enumerate(o):
        run = max(run, min(1.0, ps[k] * (len(ps) - i)))
        out[k] = run
    return out


def flips(D, m, a, b1, b2, t1, t2=None, keys=None):
    x, y = D[m, a, b1, t1], D[m, a, b2, t2 or t1]
    ks = sorted(keys or set(x) & set(y))
    return {
        "n": len(ks),
        "correctness_changed": round(100 * float(np.mean([x[k]["ok"] != y[k]["ok"] for k in ks])), 2),
        "same_text": round(100 * float(np.mean([cut(x[k]) == cut(y[k]) for k in ks])), 2),
    }


def pilot(D, models):
    for m in models:
        for a in ARMS:
            print(m, a, "repeat b16:", flips(D, m, a, 16, 16, "bf16", "bf16-rep"))
        for a in ARMS:
            ks = set(D[m, a, 1, "fp32"])
            print(
                m,
                a,
                "b1 vs b16: fp32",
                flips(D, m, a, 1, 16, "fp32"),
                "| bf16 same problems",
                flips(D, m, a, 1, 16, "bf16", keys=ks),
            )
        mx = []
        for a in ARMS:
            f = {f"{x}-{y}": flips(D, m, a, x, y, "bf16") for x, y in itertools.combinations(BS, 2)}
            mx.append(max(v["correctness_changed"] for v in f.values()))
            print(m, a, f)
        print(m, "item 4, mean over decoders of the largest change (%):", round(float(np.mean(mx)), 2))


def full(D, models, d, split):
    res, ps = {}, {}
    for m in models:
        keys = sorted(D[m, "fd", 1, "bf16"])
        for a in ARMS:
            for b in BS:
                assert sorted(D[m, a, b, "bf16"]) == keys, (m, a, b)
        tasks = [D[m, "fd", 1, "bf16"][k]["task"] for k in keys]
        tk, bi = np.array(tasks), boot(tasks)
        ok = {(a, b): np.array([100.0 * D[m, a, b, "bf16"][k]["ok"] for k in keys]) for a in ARMS for b in BS}
        r = res[m] = {
            "n": len(keys),
            "acc": {f"{a}/b{b}": round(v.mean(), 2) for (a, b), v in ok.items()},
            "calls": {
                f"{a}/b{b}": round(float(np.mean([D[m, a, b, "bf16"][k]["calls"] for k in keys])), 1)
                for a in ARMS
                for b in BS
            },
        }
        gap = {(p, b): ok[p[0], b] - ok[p[1], b] for p in PAIRS for b in BS}
        # P1
        stat, null, det = [], [], {}
        for p in PAIRS:
            for x, y in itertools.combinations(BS, 2):
                c = gap[p, x] - gap[p, y]
                bs = c[bi].mean(1)
                se = bs.std() or 1e-9
                stat.append(abs(c.mean()) / se)
                null.append(np.abs(bs - c.mean()) / se)
                det[f"{p[0]}-{p[1]}: b{x} vs b{y}"] = {"change": round(c.mean(), 2), "ci95": ci(bs)}
        ps[m] = (1 + int((np.max(null, 0) >= max(stat)).sum())) / (N + 1)
        r["P1"] = {"max_t": round(float(max(stat)), 3), "p": ps[m], "changes": det}
        # P2
        r["P2"] = {}
        for a in ARMS:
            for x, y in itertools.combinations(BS, 2):
                dd = ok[a, x] - ok[a, y]
                f = (dd != 0).astype(float)
                fb = f[bi].mean(1)
                r["P2"][f"{a}: b{x} vs b{y}"] = {
                    "flip": round(100 * f.mean(), 2),
                    "flip_ci": ci(100 * fb),
                    "acc_change": round(dd.mean(), 2),
                    "acc_change_ci": ci(dd[bi].mean(1)),
                    "floor_n500": round(196 * (f.mean() / 500) ** 0.5, 2),
                    "floor_ci": ci(196 * (fb / 500) ** 0.5),
                    "same_text": flips(D, m, a, x, y, "bf16")["same_text"],
                    "flip_by_task": {t: round(100 * f[tk == t].mean(), 1) for t in sorted(set(tasks))},
                }
        # P3
        r["P3"] = {}
        for t in ["all"] + sorted(set(tasks)):
            sel = np.ones(len(tk), bool) if t == "all" else tk == t
            bt = bi if t == "all" else boot(["x"] * int(sel.sum()))
            for p in PAIRS:
                v = {}
                for b in BS:
                    g = gap[p, b][sel]
                    c = ci(g[bt].mean(1))
                    v[f"b{b}"] = {"gap": round(g.mean(), 2), "ci95": c, "clear": bool(c[0] > 0 or c[1] < 0)}
                s = {np.sign(x["gap"]) for x in v.values()}
                r["P3"][f"{t}: {p[0]}-{p[1]}"] = {
                    **v,
                    "winner_changes": bool(1 in s and -1 in s),
                    "clearness_changes": len({x["clear"] for x in v.values()}) > 1,
                }
        # P4: one batch size as an estimate of the mean gap of the other two
        e = [abs(gap[p, b].mean() - np.mean([gap[p, c].mean() for c in BS if c != b])) for p in PAIRS for b in BS]
        r["P4_error_of_one_batch_size"] = {
            f"b{b}": round(float(np.mean([e[i * 3 + j] for i in range(3)])), 2) for j, b in enumerate(BS)
        }
        r["P4_fp32"] = {
            a: {
                "fp32": flips(D, m, a, 1, 16, "fp32"),
                "bf16": flips(D, m, a, 1, 16, "bf16", keys=set(D[m, a, 1, "fp32"])),
            }
            for a in ARMS
            if (m, a, 1, "fp32") in D
        }
    for m, p in holm(ps).items():
        res[m]["P1"]["p_holm"] = p
    json.dump(res, open(os.path.join(d, f"analysis_{split}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    D = load(sys.argv[1], sys.argv[2])
    models = sorted({k[0] for k in D})
    pilot(D, models) if "--pilot" in sys.argv else full(D, models, sys.argv[1], sys.argv[2])
