"""Published accuracies copied from arXiv HTML on 2026-12-24. Writes published_gaps.json."""

import json
import os

N = {"GSM8K": 1319, "MATH500": 500, "MATH": 5000, "HumanEval": 164, "MBPP": 500, "IFEval": 541}
out = []


def add(paper, table, fam, model, bench, ours, others, main=True):
    out.append(
        {
            "paper": paper,
            "table": table,
            "family": fam,
            "model": model,
            "bench": bench,
            "n": N[bench],
            "method": ours,
            "best_other": max(others),
            "gap": round(ours - max(others), 2),
            "counts": main,
        }
    )


B = ["HumanEval", "MBPP", "GSM8K", "MATH500", "IFEval"]
D = {
    "LLaDA": [
        [37.2, 20.6, 76.8, 28.0, 58.3],
        [37.2, 19.4, 76.1, 28.2, 57.0],
        [37.8, 26.0, 75.6, 26.4, 58.4],
        [36.6, 40.4, 71.7, 29.0, 62.0],
        [37.2, 37.2, 70.9, 27.2, 57.3],
    ],
    "Dream": [
        [43.3, 30.6, 47.7, 17.5, 18.2],
        [45.7, 30.6, 44.5, 13.0, 7.1],
        [59.8, 34.4, 45.1, 13.0, 7.1],
        [42.1, 46.4, 56.0, 25.4, 39.2],
        [43.3, 48.2, 59.4, 26.4, 38.7],
    ],
}
for m, r in D.items():
    for i, b in enumerate(B):
        add("DAPD", "Table 3", m.lower(), m, b, max(r[3][i], r[4][i]), [r[j][i] for j in range(3)])
B = ["GSM8K", "MATH", "HumanEval", "MBPP"]
W = {
    "LLaDA-8B-Instruct": [
        [78.39, 32.98, 40.85, 30.00],
        [76.12, 32.32, 36.59, 27.00],
        [77.33, 32.42, 39.63, 30.80],
        [77.94, 32.36, 40.24, 30.80],
    ],
    "LLaDA-1.5": [
        [80.74, 33.38, 42.68, 38.80],
        [77.63, 31.80, 39.63, 30.00],
        [80.14, 32.44, 42.07, 39.20],
        [80.82, 31.80, 42.07, 37.60],
    ],
    "Dream-v0-Base-7B": [
        [73.84, 34.38, 39.63, 53.80],
        [72.00, 32.80, 42.68, 55.80],
        [72.55, 34.48, 36.59, 53.60],
        [73.54, 34.00, 39.63, 53.20],
    ],
    "Dream-v0-Instruct-7B": [
        [75.20, 38.24, 57.32, 55.60],
        [71.72, 34.66, 54.88, 56.80],
        [73.24, 38.10, 54.27, 55.00],
        [73.16, 38.22, 54.88, 55.80],
    ],
}
for m, r in W.items():
    for i, b in enumerate(B):
        add("DAWN", "Table 1", m.split("-")[0].lower(), m, b, r[3][i], [r[j][i] for j in range(3)])
F = {
    ("Table 1", "llada", "LLaDA-Instruct"): [
        ("GSM8K", 79.3, 78.5),
        ("GSM8K", 77.5, 77.2),
        ("MATH", 33.5, 33.2),
        ("MATH", 37.2, 36.0),
        ("HumanEval", 41.5, 43.3),
        ("HumanEval", 43.9, 44.5),
        ("MBPP", 29.4, 28.2),
        ("MBPP", 14.8, 13.8),
    ],
    ("Table 2", "dream", "Dream-Base"): [
        ("GSM8K", 75.0, 74.8),
        ("GSM8K", 76.0, 74.0),
        ("MATH", 38.4, 37.6),
        ("MATH", 39.8, 39.3),
        ("HumanEval", 49.4, 54.3),
        ("HumanEval", 54.3, 54.3),
        ("MBPP", 56.6, 56.4),
        ("MBPP", 55.6, 55.2),
    ],
}
for (t, f, m), r in F.items():
    for b, base, x in r:
        add("Fast-dLLM", t, f, m, b, x, [base], False)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "published_gaps.json"), "w"), indent=1)
for p in ("DAPD", "DAWN", "Fast-dLLM"):
    g = [abs(o["gap"]) for o in out if o["paper"] == p]
    print(p, len(g), "gaps; |gap| <= 1 point:", sum(x <= 1 for x in g), "; <= 2:", sum(x <= 2 for x in g))
