"""Result figures: forest (decoder gaps), noise (changed outcomes), survey_scatter (published gaps), protocols (precision and averaging). All values come from results/ and literature/."""

import glob
import json
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(H, "code"))
from analyze_batch import load, cut

A = json.load(open(H + "/results/main/analysis_test.json"))
AN = json.load(open(H + "/results/main/anatomy.json"))
SV = json.load(open(H + "/literature/survey.json"))["rows"]
# Colours: MUTED palette for results, Muted Professional for the diagram
D = load(H + "/results/main", "test")
plt.rcParams.update(
    {
        "axes.titleweight": "bold",
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "mathtext.fontset": "stix",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.titlesize": 8,
        "legend.fontsize": 7.5,
        "hatch.linewidth": 0.5,
    }
)
INK, MUT, GR = "#000000", "#404040", "#C5CAD0"
C = {"fd": "#4C78A8", "dapd": "#D39A50", "dawn": "#458F89"}
BL, B1, RD = "#426B8A", "#64429A", "#A3313A"
CB = {1: "#9279B5", 4: "#709B68", 16: "#BF6267"}
RND, OTH, K3 = "#D18170", "#ACD6E2", ("#D18170", "#C17FA3", "#58A6BD")
NM = {"fd": "Fast-dLLM", "dapd": "DAPD", "dawn": "DAWN"}
MM = {"dream": "Dream", "llada": "LLaDA"}
MK = {"fd": "o", "dapd": "s", "dawn": "^"}
LS = {"fd": "-", "dapd": "--", "dawn": ":"}
PR = ["fd-dapd", "fd-dawn", "dapd-dawn"]
PN = [f"{NM[p.split('-')[0]]} $-$ {NM[p.split('-')[1]]}" for p in PR]
SH = {"fd-dapd": "FD$-$DP", "fd-dawn": "FD$-$DW", "dapd-dawn": "DP$-$DW"}


def clean(a):
    [a.spines[s].set_visible(False) for s in ("top", "right")]
    a.tick_params(length=2, width=0.5)


def save(f, n, *dirs):
    for d in dirs:
        for e in ("pdf", "png"):
            f.savefig(f"{H}/{d}/{n}.{e}", dpi=220, bbox_inches="tight", pad_inches=0.01)
    plt.close(f)


# 1 forest: decoder gaps with intervals at each batch size
def forest(size, stack, dirs):
    f, ax = plt.subplots(
        *((2, 1) if stack else (1, 2)),
        figsize=size,
        sharex=True,
        sharey=not stack,
        gridspec_kw={"hspace": 0.22, "wspace": 0.06},
    )
    for a, m in zip(ax, MM):
        a.axvline(0, color=MUT, lw=0.7, zorder=1)
        for i, p in enumerate(PR):
            if i % 2 == 0:
                a.axhspan(i - 0.5, i + 0.5, color="#F3F5F8", lw=0, zorder=0)
            for j, b in enumerate((1, 4, 16)):
                r = A[m]["P3"]["all: " + p][f"b{b}"]
                y = i + (j - 1) * 0.26
                assert r["clear"] == (r["ci95"][0] > 0 or r["ci95"][1] < 0)
                a.plot(r["ci95"], [y, y], color=CB[b], lw=1.5, zorder=2, solid_capstyle="butt")
                a.plot(
                    r["gap"],
                    y,
                    "osD"[j],
                    ms=[5, 4.6, 4.4][j],
                    mew=1.1,
                    mec=CB[b],
                    mfc=CB[b] if r["clear"] else "white",
                    zorder=3,
                )
        a.set_yticks(range(3), PN)
        a.set_ylim(2.5, -0.5)
        a.set_xlim(-5.2, 6.4)
        a.set_title(MM[m], pad=3)
        clean(a)
        if not stack or a is ax[-1]:
            a.set_xlabel("Accuracy gap (points)", labelpad=1.5)
    h = [
        Line2D([], [], marker=k, color=CB[b], mfc="white", ms=4.6, lw=1.5, label=f"$B={b}$")
        for k, b in zip("osD", (1, 4, 16))
    ] + [Line2D([], [], marker="o", ls="", color=INK, ms=4, label="interval excludes 0")]
    f.legend(
        handles=h,
        loc="upper center",
        bbox_to_anchor=(0.42 if stack else 0.5, 0.0 if stack else -0.17),
        ncol=2 if stack else 4,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    save(f, "forest", *dirs)


forest((5.6, 1.12), False, ["figures"])
# 2 noise: changed outcomes, divergence, variance split
f, ax = plt.subplots(1, 3, figsize=(6.7, 1.5), gridspec_kw={"width_ratios": [1.05, 1.15, 0.85], "wspace": 0.68})
a = ax[0]
for i, m in enumerate(MM):
    for j, d in enumerate(C):
        for k, (x, y) in enumerate(((1, 4), (1, 16), (4, 16))):
            r = A[m]["P2"][f"{d}: b{x} vs b{y}"]
            X = i * 3.7 + j * 1.05 + (k - 1) * 0.27
            lo, hi = r["flip_ci"]
            a.plot([X, X], [lo, hi], color=C[d], lw=1)
            a.plot(X, r["flip"], MK[d], color=C[d], ms=3.6)
a.set_xticks([1.05, 4.75], MM.values(), fontsize=8)
a.set_ylim(0, 15)
a.set_yticks([0, 5, 10, 15])
a.set_ylabel("Changed outcomes (%)", labelpad=2)
a.set_title("(a) Changed outcomes", pad=4)
clean(a)
a.tick_params(axis="x", length=0)
a = ax[1]
keys = {m: sorted(D[m, "fd", 1, "bf16"]) for m in MM}
T = np.arange(0, 257)
for m, col in zip(MM, (1, 0.0)):
    for d in C:
        e = []
        for k in keys[m]:
            u, v = cut(D[m, d, 1, "bf16"][k]), cut(D[m, d, 16, "bf16"][k])
            e.append(
                10**6 if u == v else next((i for i, (p, q) in enumerate(zip(u, v)) if p != q), min(len(u), len(v)))
            )
        e = np.array(e)
        s = np.array([(e >= t).mean() * 100 for t in T])
        assert abs((e == 10**6).mean() * 100 - A[m]["P2"][f"{d}: b1 vs b16"]["same_text"]) < 0.01
        a.plot(T, s, color=C[d], ls="-" if m == "dream" else (0, (3, 1.5)), lw=1.2)
        a.plot(T[[-1]], s[[-1]], MK[d], color=C[d], ms=3.6, clip_on=False, mfc=C[d] if m == "dream" else "white")
        print("identical through token 20/50/100/256", m, d, [round(float(s[t]), 1) for t in (20, 50, 100, 256)])
a.set_xlim(0, 256)
a.set_ylim(0, 100)
a.set_xticks([0, 64, 128, 192, 256])
a.set_xlabel("Answer tokens compared", labelpad=1.5)
a.set_ylabel("Identical answers (%)", labelpad=2)
a.set_title("(b) Divergence, batch 1 vs. 16", pad=4)
clean(a)
a.legend(
    handles=[
        Line2D([], [], color=MUT, lw=1.2, label="Dream"),
        Line2D([], [], color=MUT, lw=1.2, ls=(0, (3, 1.5)), label="LLaDA"),
    ],
    frameon=False,
    loc="upper right",
    handlelength=1.9,
    borderaxespad=0.1,
)
a = ax[2]
y = 0
yt, yl = [], []
for m in MM:
    for p in PR:
        r = AN[m]["planning"][p]
        n, t = r["numerical_var"], r["total_var"]
        a.barh(y, n, height=0.68, color=RND, lw=0)
        a.barh(y, t - n, left=n, height=0.68, color=OTH, lw=0)
        a.text(t + 0.004, y, f"{100 * r['numerical_share_of_total']:.0f}%", va="center", fontsize=7.5)
        yt.append(y)
        yl.append(SH[p])
        y += 1
    y += 0.5
a.set_yticks(yt, yl, fontsize=7.2)
a.set_ylim(y - 0.9, -0.6)
a.set_xlim(0, 0.23)
a.set_xlabel("Variance of the gap, per problem", labelpad=1.5)
a.set_title("(c) Rounding share", pad=4)
clean(a)
for t, yy in zip(MM.values(), (1, 4.5)):
    a.text(-0.64, yy, t, rotation=90, va="center", ha="center", fontsize=8, transform=a.get_yaxis_transform())
f.legend(
    handles=[Line2D([], [], color=C[d], marker=MK[d], ms=4, lw=1.1, label=NM[d]) for d in C]
    + [
        Rectangle((0, 0), 1, 1, color=RND, label="rounding"),
        Rectangle((0, 0), 1, 1, color=OTH, label="other variation between problems"),
    ],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.05),
    ncol=5,
    frameon=False,
    columnspacing=1.4,
    handletextpad=0.5,
    handlelength=1.5,
)
save(f, "noise", "figures")


# 3 protocols: precision, averaging
def wil(k, n, z=1.96):
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * max(0, c - h), 100 * (c + h)


for full in (True,):
    TT = ("bf16", "fp16", "fp32") if full else ("bf16", "fp32")
    f, ax = plt.subplots(1, 2, figsize=(3.05, 1.3), gridspec_kw={"width_ratios": [0.8, 1.15], "wspace": 0.55})
    a = ax[0]
    tot = {}
    for t in ("bf16", "fp32"):
        n = ok = tx = 0
        for m in MM:
            for d in C:
                r = A[m]["P4_fp32"][d][t]
                n += r["n"]
                ok += round(r["n"] * r["correctness_changed"] / 100)
                tx += round(r["n"] * (100 - r["same_text"]) / 100)
        tot[t] = n, ok, tx
    if full:  # float16 on T4: the same problems as single precision
        n = ok = tx = 0
        chk = [0, 0]
        for m in MM:
            for d in C:
                R = {}
                for B in (1, 16):
                    R[B] = {
                        (q := json.loads(l))["key"]: q["arms"][d]
                        for g in glob.glob(f"{H}/results/float16/{m}_test_{d}-b{B}-fp16-t4.scored.jsonl")
                        for l in open(g, encoding="utf-8")
                    }
                K = sorted(D[m, d, 1, "fp32"])
                assert set(K) <= set(R[1]) & set(R[16])
                n += len(K)
                ok += sum(R[1][k]["ok"] != R[16][k]["ok"] for k in K)
                tx += sum(R[1][k]["text"] != R[16][k]["text"] for k in K)
                Q = [D[m, d, B, "bf16"] for B in (1, 16)]
                chk[0] += sum(Q[0][k]["ok"] != Q[1][k]["ok"] for k in K)
                chk[1] += sum(Q[0][k]["text"] != Q[1][k]["text"] for k in K)
        tot["fp16"] = n, ok, tx
        assert (n, *chk) == tot["bf16"], (n, chk, tot)
    print("precision (n, outcomes, texts)", tot)
    for i, w in enumerate((2, 1)):
        for j, t in enumerate(TT):
            n, k = tot[t][0], tot[t][w]
            lo, hi = wil(k, n)
            X = i + (j - (len(TT) - 1) / 2) * (0.3 if full else 0.36)
            a.bar(
                X,
                100 * k / n,
                width=0.26 if full else 0.32,
                color={"bf16": RND, "fp16": "#D9B35F", "fp32": "#58A6BD"}[t],
                lw=0,
                label={"bf16": "bfloat16", "fp16": "float16", "fp32": "single"}[t] if i == 0 else None,
            )
            a.plot([X, X], [lo, hi], color=MUT, lw=0.8)
            a.text(X, hi + 2, str(k), ha="center", fontsize=7.4)
    a.set_xticks([0, 1], ["text", "outcome"])
    a.set_ylim(0, 100)
    a.set_ylabel("Changed (%)", labelpad=1)
    a.set_title("(a) Precision", pad=4)
    a.legend(frameon=False, loc="upper right", handlelength=0.9, borderaxespad=0, handletextpad=0.4)
    clean(a)
    a.tick_params(axis="x", length=0)
    a = ax[1]
    n = np.geomspace(100, 5000, 100)
    q = max(A["dream"]["P2"][k]["flip"] for k in A["dream"]["P2"] if k.startswith("dawn")) / 100
    for k, l in ((1, "-"), (2, "--"), (3, ":")):
        F = 196 * np.sqrt(q / n / k)
        a.plot(n, F, color=K3[k - 1], ls=l, lw=1.6, label=f"$k={k}$")
    a.set_xscale("log")
    a.set_xticks([164, 500, 1319, 5000], ["164", "500", "1.3k", "5k"])
    a.minorticks_off()
    a.set_xlim(100, 5000)
    a.set_ylim(0, 6)
    a.set_xlabel("Problems $n$", labelpad=1.5)
    a.set_ylabel("Floor (points)", labelpad=4)
    a.set_title("(b) Averaging $k$ batch sizes", pad=4)
    a.axhline(0.9, color="#303030", lw=0.8)
    a.text(108, 0.8, "median gap", fontsize=7.2, color=INK, va="top")
    a.legend(frameon=False, loc="upper right", handlelength=1.7, borderaxespad=0)
    clean(a)
    save(f, "protocols", "figures")
print("f used", q)
# 4 published gaps against the noise floor
f, a = plt.subplots(figsize=(3.03, 1.45))
g = np.random.default_rng(1)
ns = [100, 164, 257, 500, 1319, 5000]
mn = sorted({r["n"] for r in SV})
assert mn == ns
fl = {m: [max(A[m]["P2"][k]["flip"] for k in A[m]["P2"] if k.startswith(d)) / 100 for d in C] for m in A}
lo, hi = min(min(v) for v in fl.values()), max(max(v) for v in fl.values())
x = np.geomspace(75, 7000, 100)
a.fill_between(x, 0, 196 * np.sqrt(lo / x), color=GR, lw=0)
a.fill_between(x, 196 * np.sqrt(lo / x), 196 * np.sqrt(hi / x), color="#E8EAED", lw=0)
a.plot(x, 196 * np.sqrt(lo / x), color=MUT, lw=0.7)
a.plot(x, 196 * np.sqrt(hi / x), color=MUT, lw=0.7, ls="--")
top = 8.6
for r in SV:
    v = abs(r["gap"])
    a.plot(
        r["n"] * np.exp(g.uniform(-0.15, 0.15)),
        min(v, top),
        "^" if v > top else "o",
        ms=2.7,
        mew=0.6,
        mec="#4C78A8",
        mfc="white" if r["below"] else "#4C78A8",
        clip_on=False,
        zorder=3,
    )
a.set_xscale("log")
a.set_xlim(75, 7000)
a.set_ylim(0, top)
a.set_xticks([164, 500, 1319, 5000], ["164\nHumanEval", "500\nMATH-500\nMBPP", "1,319\nGSM8K", "5,000\nMATH"])
a.minorticks_off()
a.set_ylabel("Published gap (points)", labelpad=2)
clean(a)
save(f, "survey_scatter", "figures")
print("beyond axis", sum(abs(r["gap"]) > top for r in SV), "floor band f", lo, hi)
# the approach diagram is in plot_method.py
