"""The 26 gaps published in the DAPD and DAWN papers, selected before the runs, against the noise floor.  python early_gaps.py <analysis_test.json>"""

import json
import os
import sys

A = json.load(open(sys.argv[1]))
G = json.load(
    open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "literature", "published_gaps.json"),
        encoding="utf-8",
    )
)
TASK = {"MATH": "math", "MATH500": "math", "HumanEval": "humaneval", "MBPP": "mbpp"}
rows = []
for g in G:
    P = A[g["family"]]["P2"]
    name = next(
        (
            t
            for t in next(iter(P.values()))["flip_by_task"]
            if TASK.get(g["bench"].split(" ")[0].replace("-", ""), "?") in t.lower()
        ),
        None,
    )
    f = max(v["flip_by_task"][name] if name else v["flip"] for v in P.values()) / 100
    fl = 196 * (f / g["n"]) ** 0.5
    rows.append(
        {
            **g,
            "task_used": name or "pooled (extrapolated)",
            "flip": round(100 * f, 1),
            "floor": round(fl, 2),
            "below": abs(g["gap"]) < fl,
        }
    )
out = {"rows": rows}
for k, sel in {
    "counted": [r for r in rows if r["counts"]],
    "counted_not_extrapolated": [r for r in rows if r["counts"] and "pooled" not in r["task_used"]],
    **{p: [r for r in rows if r["paper"] == p] for p in dict.fromkeys(r["paper"] for r in rows)},
}.items():
    out[k] = {"below": sum(r["below"] for r in sel), "n": len(sel)}
    print(k, out[k])
for r in rows:
    print(
        r["paper"],
        r["model"],
        r["bench"],
        r["n"],
        r["gap"],
        r["flip"],
        r["floor"],
        "BELOW" if r["below"] else "",
        r["task_used"],
    )
json.dump(out, open(os.path.join(os.path.dirname(sys.argv[1]), "early_gaps.json"), "w"), indent=1)
