"""Exploratory: paired, configuration-aware analysis of decoder gaps from saved outcomes.  python code/paired.py"""

import itertools
import json
import os
import sys
import numpy as np

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(H, "code"))


def vnum(D):
    """Numerical variance of one single-configuration mean of D (problems x configurations), assuming independent errors between problems."""
    return D.var(1, ddof=1).sum() / len(D) ** 2


def shared_T(D):
    """Observed variance of the mean over configurations divided by its value under independent errors (about 1 without shared shifts)."""
    return D.mean(0).var(ddof=1) / vnum(D)


def perm_T(Ds, reps, g):
    """Permutation p-value for sum of T over the arrays Ds; configuration labels are permuted per problem, jointly over arrays."""
    n, k = Ds[0].shape
    v = [vnum(D) for D in Ds]
    obs = sum(shared_T(D) for D in Ds)
    c = 0
    r = np.arange(n)[:, None]
    for _ in range(reps):
        p = g.random((n, k)).argsort(1)
        c += sum(D[r, p].mean(0).var(ddof=1) / w for D, w in zip(Ds, v)) >= obs - 1e-12
    return obs / len(Ds), (c + 1) / (reps + 1)


def n_needed(var, gap, power):
    from statistics import NormalDist as N

    return int(np.ceil((N().inv_cdf(0.975) + (N().inv_cdf(power) if power else 0)) ** 2 * var * 1e4 / gap**2))


def zsig(x):
    """x: reps x n. Two-sided 5% paired z-test on the mean."""
    s = x.std(1, ddof=1) / x.shape[1] ** 0.5
    m = x.mean(1)
    return np.abs(m) > 1.96 * np.maximum(s, 1e-12), m


def main():
    from analyze_batch import load, ARMS, BS, PAIRS

    raw = load(H + "/results/main", "test")
    out = {}
    g = np.random.default_rng(7)
    A = json.load(open(H + "/results/main/analysis_test.json"))
    for m in ("dream", "llada"):
        keys = sorted(raw[m, "fd", 1, "bf16"])
        n = len(keys)
        o = out[m] = {}
        Y = {a: np.array([[raw[m, a, b, "bf16"][k]["ok"] for b in BS] for k in keys], float) for a in ARMS}
        for a in ARMS:
            for j, b in enumerate(BS):
                assert abs(100 * Y[a][:, j].mean() - A[m]["acc"][f"{a}/b{b}"]) < 0.006  # E1
        G = {f"{p}-{q}": Y[p] - Y[q] for p, q in PAIRS}
        o["R1_Fpair_n500"] = {k: round(196 * (vnum(D) * n / 500) ** 0.5, 2) for k, D in {**G, **Y}.items()}
        o["R2_T"] = {k: [round(float(v), 3) for v in perm_T([D], 2000, g)] for k, D in {**G, **Y}.items()}
        o["R2_joint_T_p"] = [round(float(v), 4) for v in perm_T(list(Y.values()), 10000, g)]
        r3 = o["R3_within"] = {}
        for k, D in {**G, **Y}.items():
            hit = []
            for _ in range(1000):
                p = g.permutation(n)
                a, b = p[: n // 2], p[n // 2 :]
                for h in range(3):
                    x, y = [c for c in range(3) if c != h]
                    f = np.mean((D[a, x] - D[a, y]) ** 2)
                    hit += [abs((D[b, c] - D[b, h]).mean()) <= 1.96 * (f / len(b)) ** 0.5 for c in (x, y)]
            r3[k] = round(100 * float(np.mean(hit)), 1)
        r4 = o["R4"] = {}
        for p, q in PAIRS:
            D = G[f"{p}-{q}"]
            F = (
                1.96
                * (
                    max(
                        np.mean(Y[a][:, i] != Y[a][:, j])
                        for a in (p, q)
                        for i, j in itertools.combinations(range(3), 2)
                    )
                    / 500
                )
                ** 0.5
            )
            for lab in ("null", "observed"):
                R = 4000
                ix = g.integers(0, n, (R, 500))
                x = D[ix]
                if lab == "null":
                    x = x * g.choice([-1.0, 1.0], (R, 500, 1))
                one, mu = zsig(x[:, :, 0])
                av, ma = zsig(x.mean(2))
                others = [zsig(x[:, :, c]) for c in range(3)]
                v = np.array([np.sign(mm) * s for s, mm in others])
                r4[f"{p}-{q} {lab}"] = {
                    "gap>=1": round(100 * float((np.abs(mu) >= 0.01 - 1e-9).mean()), 1),
                    "gap>F": round(100 * float((np.abs(mu) > F).mean()), 1),
                    "interval_1": round(100 * float(one.mean()), 1),
                    "interval_avg3": round(100 * float(av.mean()), 1),
                    "verdict_differs_between_batch_sizes": round(100 * float((v.max(0) != v.min(0)).mean()), 1),
                }
        o["R5"] = {
            k: {
                f"{t}pt k={c}": [n_needed(tot - num + num / c, t, w) for w in (0, 0.8, 0.9)]
                for t in (1, 2, 3)
                for c in (1, 3)
            }
            for k, D in G.items()
            for num, tot in [(D.var(1, ddof=1).mean(), float(np.mean(D.var(0))))]
        }
    S = json.load(open(H + "/literature/survey.json"))["rows"]
    P = sorted({r["paper"] for r in S})
    B = {p: np.array([[r["below"], r["below_low"], 1] for r in S if r["paper"] == p]).sum(0) for p in P}
    M = np.array([B[p] for p in P])
    s = M[g.integers(0, len(P), (10000, len(P)))].sum(1)
    lo = [(M.sum(0) - M[i]) for i in range(len(P))]
    out["R6"] = {
        n_: {
            "share": round(100 * M[:, j].sum() / M[:, 2].sum(), 1),
            "ci_papers": [round(float(v), 1) for v in np.percentile(100 * s[:, j] / s[:, 2], [2.5, 97.5])],
            "leave_one_out": [round(100 * f(l[j] / l[2] for l in lo), 1) for f in (min, max)],
        }
        for j, n_ in enumerate(("F(n)", "smallest"))
    }
    json.dump(out, open(H + "/results/main/paired.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
