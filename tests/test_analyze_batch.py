"""Synthetic data: no batch effect must rarely be significant; a true decoder-specific effect must be found."""

import contextlib
import io
import json
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import analyze_batch as Z


def run(seed, eff):
    g = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as d:
        base = g.random(1163)
        for a in Z.ARMS:
            for b in Z.BS:
                with open(f"{d}/dream_test_{a}-b{b}-bf16.scored.jsonl", "w") as f:
                    for i in range(1163):
                        u = base[i] if g.random() < 0.85 else g.random()
                        ok = int(u < 0.5 + (eff if (a, b) == ("dapd", 16) else 0))
                        f.write(
                            json.dumps(
                                {
                                    "key": f"k{i}",
                                    "task": ["math", "mbpp"][i % 2],
                                    "arms": {a: {"ok": ok, "ids": [i, ok], "len": 2, "calls": 5}},
                                }
                            )
                            + "\n"
                        )
        with contextlib.redirect_stdout(io.StringIO()):
            return Z.full(Z.load(d, "test"), ["dream"], d, "test")["dream"]


def test_null_and_true_effect(monkeypatch):
    monkeypatch.setattr(Z, "N", 1000)
    p0 = [run(s, 0)["P1"]["p"] for s in range(20)]
    r = run(99, 0.08)
    print(
        "null p < .05:",
        sum(p < 0.05 for p in p0),
        "of 20; effect p:",
        r["P1"]["p"],
        r["P2"]["dapd: b1 vs b16"]["acc_change"],
    )
    assert sum(p < 0.05 for p in p0) <= 4 and r["P1"]["p"] < 0.01
