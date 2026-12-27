"""Accuracies copied from arXiv HTML tables on 2026-12-25. Rule: main table comparing the proposed decoder with >=1 competing fast decoder;
best proposed variant minus best competing fast decoder; length 256 (or the shortest reported) if several. Entries: bench -> (proposed, best competing).
"""

import json
import os

H = os.path.dirname(os.path.abspath(__file__))
N = {"GSM8K": 1319, "MATH500": 500, "MATH": 5000, "HumanEval": 164, "MBPP": 500}
L, D = "llada", "dream"
R = [  # paper, arXiv, table, family, model, {bench: (proposed, best competing)}, n overrides
    ("OSDT", "2511.02077", "1", L, "LLaDA", dict(GSM8K=(76.00, 75.00), HumanEval=(40.85, 43.29)), {}),
    (
        "STaRR",
        "2601.04205",
        "1",
        L,
        "LLaDA-8B",
        dict(GSM8K=(73.6, 75.8), MBPP=(28.2, 29.2), MATH500=(35.1, 33.4), HumanEval=(30.2, 37.1)),
        {},
    ),
    (
        "STaRR",
        "2601.04205",
        "1",
        D,
        "Dream-7B",
        dict(GSM8K=(75.0, 74.2), MBPP=(57.2, 53.8), MATH500=(37.9, 37.9), HumanEval=(29.7, 49.2)),
        {},
    ),
    (
        "PVF",
        "2601.12247",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(79.75, 79.62), HumanEval=(46.66, 47.56), MATH=(40.24, 40.90)),
        {},
    ),
    (
        "PVF",
        "2601.12247",
        "1",
        D,
        "Dream-Instruct",
        dict(GSM8K=(79.20, 79.92), HumanEval=(62.66, 59.15), MATH=(43.66, 43.46)),
        {},
    ),
    (
        "DOS",
        "2603.15340",
        "2",
        L,
        "LLaDA-Instruct",
        dict(HumanEval=(45.12, 29.88), MBPP=(38.80, 26.60), GSM8K=(84.61, 38.51), MATH500=(41.00, 21.40)),
        {},
    ),
    (
        "DOS",
        "2603.15340",
        "2",
        D,
        "Dream-Instruct",
        dict(HumanEval=(58.54, 29.27), MBPP=(51.00, 41.20), GSM8K=(79.98, 31.84), MATH500=(45.40, 15.40)),
        {},
    ),
    (
        "DepCap",
        "2604.15750",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(79.2, 78.3), MATH500=(40.4, 40.2), MBPP=(41.0, 41.2), HumanEval=(43.3, 43.3)),
        {},
    ),
    (
        "DepCap",
        "2604.15750",
        "1",
        D,
        "Dream-Base",
        dict(GSM8K=(75.0, 75.1), MATH500=(41.0, 41.0), MBPP=(52.8, 53.2), HumanEval=(50.6, 55.5)),
        {},
    ),
    (
        "DepCap",
        "2604.15750",
        "1",
        L,
        "LLaDA-1.5",
        dict(GSM8K=(82.2, 82.1), MATH500=(42.2, 40.0), MBPP=(40.6, 40.2), HumanEval=(42.1, 42.1)),
        {},
    ),
    (
        "NI Sampling",
        "2604.18471",
        "2",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(77.18, 77.33), MATH=(31.67, 31.68), HumanEval=(37.20, 37.20), MBPP=(37.40, 38.00)),
        {},
    ),
    (
        "NI Sampling",
        "2604.18471",
        "2",
        L,
        "LLaDA-1.5",
        dict(GSM8K=(80.67, 81.58), MATH=(32.98, 33.18), HumanEval=(42.68, 42.68), MBPP=(38.60, 38.40)),
        {},
    ),
    (
        "LEAP",
        "2605.10980",
        "2",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(78.0, 78.8), HumanEval=(42.7, 42.7), MBPP=(37.0, 40.2), MATH=(32.4, 33.1)),
        {},
    ),
    (
        "LEAP",
        "2605.10980",
        "2",
        D,
        "Dream-Instruct",
        dict(GSM8K=(76.9, 77.6), HumanEval=(54.3, 55.5), MBPP=(53.0, 59.6), MATH=(40.0, 42.1)),
        {},
    ),
    (
        "Suffix Anchoring",
        "2605.28181",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(76.88, 72.78), MATH500=(29.00, 28.60)),
        {},
    ),
    ("Suffix Anchoring", "2605.28181", "1", L, "LLaDA-1.5", dict(GSM8K=(75.59, 75.51), MATH500=(33.40, 31.00)), {}),
    (
        "CLAD",
        "2605.29607",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(77.79, 78.32), MATH=(31.92, 32.80), MBPP=(30.20, 32.00), HumanEval=(40.24, 41.46)),
        {},
    ),
    (
        "CLAD",
        "2605.29607",
        "1",
        D,
        "Dream-Instruct",
        dict(GSM8K=(73.69, 75.89), MATH=(37.34, 38.12), MBPP=(54.00, 56.20), HumanEval=(54.27, 56.71)),
        {},
    ),
    (
        "AXON",
        "2606.04236",
        "1",
        L,
        "LLaDA-1.5",
        dict(HumanEval=(44.51, 43.29), MBPP=(39.20, 38.80), GSM8K=(81.50, 80.82), MATH=(33.24, 33.38)),
        {},
    ),
    (
        "AXON",
        "2606.04236",
        "1",
        L,
        "LLaDA-Instruct",
        dict(HumanEval=(42.68, 40.85), MBPP=(32.40, 30.80), GSM8K=(79.30, 78.39), MATH=(32.76, 32.98)),
        {},
    ),
    (
        "AXON",
        "2606.04236",
        "1",
        D,
        "Dream-Instruct",
        dict(HumanEval=(57.30, 57.32), MBPP=(55.80, 55.40), GSM8K=(76.12, 75.20), MATH=(38.50, 38.24)),
        {},
    ),
    (
        "SSM",
        "2608.23167",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(79.38, 79.76), MATH=(32.04, 33.54), HumanEval=(48.17, 46.34), MBPP=(45.20, 42.40)),
        {},
    ),
    (
        "SSM",
        "2608.23167",
        "1",
        D,
        "Dream-Base",
        dict(GSM8K=(75.44, 75.51), MATH=(34.48, 35.36), HumanEval=(53.04, 53.04), MBPP=(55.60, 56.20)),
        {},
    ),
    (
        "PACE",
        "2609.26249",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(82.00, 82.60), MATH500=(34.00, 34.20), HumanEval=(49.39, 44.51), MBPP=(41.60, 37.80)),
        {},
    ),
    (
        "PACE",
        "2609.26249",
        "1",
        D,
        "Dream-Instruct",
        dict(GSM8K=(80.06, 80.14), MATH500=(43.40, 42.60), HumanEval=(61.00, 59.76), MBPP=(56.00, 56.20)),
        {},
    ),
    (
        "RPD",
        "2609.36452",
        "1",
        D,
        "Dream-Instruct",
        dict(HumanEval=(60.98, 60.37), MBPP=(58.40, 58.20), GSM8K=(81.80, 81.73), MATH500=(45.80, 46.00)),
        {},
    ),
    (
        "RPD",
        "2609.36452",
        "1",
        L,
        "LLaDA-Instruct",
        dict(HumanEval=(43.90, 43.90), MBPP=(40.60, 40.20), GSM8K=(78.85, 79.15), MATH500=(38.80, 39.00)),
        {},
    ),
    (
        "DEMASK",
        "2604.02560",
        "1",
        D,
        "Dream-7B",
        dict(GSM8K=(82.8, 82.0), HumanEval=(54.9, 55.5), MBPP=(57.6, 58.2)),
        {},
    ),
    (
        "KLASS",
        "2511.05664",
        "1",
        L,
        "LLaDA-Instruct",
        dict(MATH500=(33.8, 32.6), GSM8K=(76.50, 75.21), HumanEval=(40.85, 40.24), MBPP=(47.86, 47.08)),
        dict(MBPP=257),
    ),
    (
        "KLASS",
        "2511.05664",
        "1",
        D,
        "Dream-Instruct",
        dict(MATH500=(43.20, 41.80), GSM8K=(79.43, 76.70), HumanEval=(59.35, 59.35), MBPP=(64.59, 62.65)),
        dict(MBPP=257),
    ),
    (
        "Streaming-dLLM",
        "2601.17917",
        "1",
        D,
        "Dream-Base",
        dict(HumanEval=(54.3, 54.3), GSM8K=(74.0, 74.0), MBPP=(56.4, 56.4), MATH=(37.6, 37.6)),
        {},
    ),
    (
        "Streaming-dLLM",
        "2601.17917",
        "2",
        L,
        "LLaDA-1.5",
        dict(HumanEval=(39.0, 40.2), GSM8K=(80.8, 80.7), MBPP=(37.8, 38.2), MATH=(33.7, 32.6)),
        {},
    ),
    (
        "C4",
        "2607.28166",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(64.0, 72.0), MATH=(33.0, 35.0), HumanEval=(42.1, 40.9), MBPP=(45.9, 47.1)),
        dict(GSM8K=100, MATH=100, MBPP=257),
    ),
    (
        "C4",
        "2607.28166",
        "1",
        D,
        "Dream-Instruct",
        dict(GSM8K=(85.0, 33.0), MATH=(42.0, 33.0), HumanEval=(43.3, 25.6), MBPP=(56.0, 53.0)),
        dict(GSM8K=100, MATH=100, MBPP=257),
    ),
    (
        "Soft tokens",
        "2609.37391",
        "2",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(73.24, 72.33), MATH500=(23.60, 24.40), HumanEval=(45.12, 41.47), MBPP=(36.20, 34.60)),
        {},
    ),
    (
        "Soft tokens",
        "2609.37391",
        "2",
        L,
        "LLaDA-1.5",
        dict(GSM8K=(71.80, 72.25), MATH500=(24.00, 21.00), HumanEval=(43.90, 39.02), MBPP=(35.80, 35.00)),
        {},
    ),
    (
        "Soft tokens",
        "2609.37391",
        "2",
        D,
        "Dream-7B",
        dict(GSM8K=(78.17, 77.03), MATH500=(22.40, 21.80), HumanEval=(50.61, 46.34), MBPP=(47.00, 45.00)),
        {},
    ),
    ("CAPDEC", "2612.08309", "5", L, "LLaDA-8B", dict(HumanEval=(31.0, 18.0)), {}),
    ("CAPDEC", "2612.08309", "5", D, "DreamCoder-7B", dict(HumanEval=(59.0, 39.0)), {}),
    (
        "LoPA",
        "2512.16229",
        "1",
        D,
        "Dream-7B",
        dict(MBPP=(54.8, 55.6), MATH=(37.0, 37.6), HumanEval=(53.0, 55.5), GSM8K=(73.3, 72.6)),
        {},
    ),
    (
        "DPad",
        "2508.14148",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(79.76, 78.54), MATH=(33.42, 33.40), HumanEval=(47.56, 43.29), MBPP=(40.40, 15.00)),
        {},
    ),
    (
        "DPad",
        "2508.14148",
        "2",
        L,
        "LLaDA-1.5",
        dict(GSM8K=(80.89, 80.82), MATH=(34.08, 33.60), HumanEval=(44.51, 39.63), MBPP=(41.60, 38.60)),
        {},
    ),
    (
        "DPad",
        "2508.14148",
        "3",
        D,
        "Dream-Base",
        dict(GSM8K=(75.28, 75.51), MATH=(34.44, 35.12), HumanEval=(52.44, 53.05), MBPP=(54.80, 55.40)),
        {},
    ),
    (
        "SlowFast",
        "2506.10848",
        "1",
        L,
        "LLaDA-8B",
        dict(GSM8K=(69.59, 69.60), MATH=(29.64, 30.52), MBPP=(41.00, 40.80), HumanEval=(33.54, 32.32)),
        {},
    ),
    (
        "SlowFast",
        "2506.10848",
        "1",
        D,
        "Dream-7B",
        dict(GSM8K=(76.50, 73.09), MATH=(38.24, 34.14), MBPP=(54.60, 49.40), HumanEval=(35.36, 32.92)),
        {},
    ),
    (
        "CreditDecoding",
        "2510.06133",
        "1",
        L,
        "LLaDA-Instruct",
        dict(HumanEval=(36.59, 34.15), GSM8K=(77.18, 78.47), MATH=(37.24, 37.04)),
        {},
    ),
    (
        "CreditDecoding",
        "2510.06133",
        "1",
        L,
        "LLaDA-MoE",
        dict(HumanEval=(51.22, 51.22), GSM8K=(74.98, 74.45), MATH=(36.28, 35.84)),
        {},
    ),
    (
        "FreeDave",
        "2510.00294",
        "2",
        L,
        "LLaDA-Instruct",
        dict(MATH500=(36.80, 37.40), GSM8K=(78.62, 78.85), MBPP=(36.20, 36.00), HumanEval=(35.98, 35.98)),
        {},
    ),
    (
        "FreeDave",
        "2510.00294",
        "3",
        D,
        "Dream-Instruct",
        dict(MATH500=(46.40, 44.60), GSM8K=(79.23, 79.83), MBPP=(54.00, 53.00), HumanEval=(56.10, 54.88)),
        {},
    ),
    (
        "DiCo",
        "2602.23792",
        "1",
        L,
        "LLaDA-Instruct",
        dict(GSM8K=(75.21, 72.86), MATH500=(38.00, 37.00), MBPP=(31.40, 28.00), HumanEval=(37.20, 26.83)),
        {},
    ),
    (
        "DiCo",
        "2602.23792",
        "1",
        D,
        "Dream-Instruct",
        dict(GSM8K=(63.38, 50.80), MATH500=(36.40, 22.00), MBPP=(54.80, 33.80), HumanEval=(23.17, 17.07)),
        {},
    ),
]
# stated in the paper for its inference or evaluation: batch size, precision, GPU; any interval, deviation or test on ACCURACY anywhere in the paper
Y = {
    "OSDT": "B-G-",
    "STaRR": "--G-",
    "PVF": "--G-",
    "DOS": "B-G-",
    "DepCap": "--G-",
    "NI Sampling": "--G-",
    "LEAP": "B-G-",
    "Suffix Anchoring": "--G-",
    "CLAD": "--G-",
    "AXON": "--G-",
    "SSM": "--G-",
    "PACE": "B-GS",
    "RPD": "BPG-",
    "DEMASK": "BPGS",
    "KLASS": "--GS",
    "Streaming-dLLM": "--G-",
    "C4": "BPG-",
    "Soft tokens": "----",
    "CAPDEC": "--G-",
    "LoPA": "-PG-",
    "DPad": "--G-",
    "SlowFast": "--G-",
    "CreditDecoding": "--G-",
    "FreeDave": "-PG-",
    "DiCo": "--G-",
    "DAPD": "--G-",
    "DAWN": "--GS",
}
EXCLUDED = {
    "2509.26432 AdaBlock-dLLM": "accuracy table not readable as text",
    "2601.07351 EvoToken": "fine-tuned model, no competing fast decoder",
    "2508.19982 Prophet": "no competing decoder in the main table",
    "2605.09820 DyStruct": "structural length adjustment, not a fast decoder",
    "2511.21103": "no accuracy table",
    "2611.04152 PACT": "accuracies only in figures",
    "2610.17375 PIG": "no accuracy table at a fixed operating point",
    "2610.16516": "format anchoring, not a fast decoder",
    "2612.06600": "analysis paper",
    "2601.15593": "analysis paper",
    "2610.24795": "analysis paper",
    "2606.02544 SimSD": "other models",
    "2604.08302 DMax": "other models",
    "2606.08048 PoE-Bridge": "uses an additional autoregressive model",
    "2611.19560 SemMask": "training method",
    "2606.26120 Dynamic-dLLM": "main table not readable as text",
    "2505.22618 Fast-dLLM": "no competing fast decoder; reported apart",
}
rows = [
    {
        "paper": p,
        "arxiv": a,
        "table": t,
        "family": f,
        "model": m,
        "bench": b,
        "n": n.get(b, N[b]),
        "method": x,
        "best_other": y,
        "gap": round(x - y, 2),
    }
    for p, a, t, f, m, g, n in R
    for b, (x, y) in g.items()
]
for g in json.load(open(H + "/published_gaps.json", encoding="utf-8")):
    if g["counts"] and g["bench"] in N:
        rows.append(
            {
                "paper": g["paper"],
                "arxiv": {"DAPD": "2603.12996", "DAWN": "2602.06953"}[g["paper"]],
                "table": g["table"][-1],
                **{k: g[k] for k in ("family", "model", "bench", "n", "method", "best_other", "gap")},
            }
        )
assert set(Y) == {r["paper"] for r in rows}
A = json.load(open(H + "/../results/main/analysis_test.json"))
V = {}
import sys

sys.path.insert(0, H + "/../code")
import numpy as np
import itertools
from analyze_batch import load, BS

Dt = load(H + "/../results/main", "test")
for m in (L, D):  # least noisy pair (Fast-dLLM, DAWN), direct gap noise: lower bound of the floor
    ks = sorted(Dt[m, "fd", 1, "bf16"])
    t = np.array([Dt[m, "fd", 1, "bf16"][k]["task"] for k in ks])
    ok = {(a, b): np.array([Dt[m, a, b, "bf16"][k]["ok"] for k in ks], int) for a in ("fd", "dawn") for b in BS}
    for s in ["all"] + sorted(set(t)):
        w = np.ones(len(t), bool) if s == "all" else t == s
        g = {b: ok["fd", b] - ok["dawn", b] for b in BS}
        V[m, s] = max(float(np.mean((g[x] - g[y])[w] ** 2)) / 2 for x, y in itertools.combinations(BS, 2))
for r in rows:
    s = {"MATH": "math", "MATH500": "math", "HumanEval": "humaneval", "MBPP": "mbpp"}.get(r["bench"], "all")
    P = A[r["family"]]["P2"].values()
    f = max(v["flip"] if s == "all" else v["flip_by_task"][s] for v in P) / 100
    r["floor"] = round(196 * (f / r["n"]) ** 0.5, 2)
    r["floor_low"] = round(196 * (V[r["family"], s] / r["n"]) ** 0.5, 2)
    r["below"] = abs(r["gap"]) < r["floor"]
    r["below_low"] = abs(r["gap"]) < r["floor_low"]
out = {"rows": rows, "reporting": Y, "excluded": EXCLUDED}
S = out["summary"] = {}


def c(q):
    return [sum(r["below"] for r in q), sum(r["below_low"] for r in q), len(q)]


S["papers"], S["all"], S["positive_gaps"] = len(Y), c(rows), c([r for r in rows if r["gap"] > 0])
S["negative_or_zero"] = c([r for r in rows if r["gap"] <= 0])
S["without_GSM8K"] = c([r for r in rows if r["bench"] != "GSM8K"])
S["without_DAPD_DAWN"] = c([r for r in rows if r["paper"] not in ("DAPD", "DAWN")])
S["by_bench"] = {b: c([r for r in rows if r["bench"] == b]) for b in N}
S["by_paper"] = {p: c([r for r in rows if r["paper"] == p]) for p in Y}
S["median_abs_gap"] = float(np.median([abs(r["gap"]) for r in rows]))
S["papers_at_least_half_below"] = [
    sum(v[0] >= v[2] / 2 for v in S["by_paper"].values()),
    sum(v[1] >= v[2] / 2 for v in S["by_paper"].values()),
]
S["paper_mean_share"] = [round(float(np.mean([v[i] / v[2] for v in S["by_paper"].values()])), 3) for i in (0, 1)]
S["reporting"] = {
    k: sum(ch in v for v in Y.values()) for k, ch in dict(batch="B", precision="P", gpu="G", uncertainty="S").items()
}
S["batch_and_precision_and_gpu"] = sum(v.startswith("BPG") for v in Y.values())
json.dump(out, open(H + "/survey.json", "w"), indent=1)
print(json.dumps(S, indent=0))
