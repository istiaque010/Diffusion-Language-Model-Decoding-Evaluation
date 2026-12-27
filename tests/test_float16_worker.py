"""CPU test: the two-GPU wrappers of the float16 worker (Rows, Tap) must give exactly the main engine's output on the toy network."""

import os

import torch

import test_batch as T
import batch_engine as Z

HERE = os.path.dirname(os.path.abspath(__file__))
w = open(os.path.join(HERE, "..", "float16", "worker.py"), encoding="utf-8").read()
ns = {"torch": torch, "Z": Z, "dev": "cpu"}
exec(w[w.index("BAD = [0, 0]") : w.index("LAST = [None]")], ns)  # class Rows
exec(w[w.index("class Tap(") : w.index("probs = [p for p")], ns)  # class Tap


def test_wrappers_equal_engine():
    for shift in (False, True):
        for arm in ("fd", "dapd", "dawn"):
            for B in (1, 3):
                r = []
                for tap_class, f in ((Z.PadTap, T.net), (ns["Tap"], lambda x: ns["Rows"](T.net(x)))):
                    with tap_class(T.L) as tap:
                        jobs = ((k, p, T.cfg((3, 17))) for k, p in T.P[1:4])
                        r.append(dict(Z.decode_stream(f, jobs, arm, B, tap, shift, 0)))
                assert r[0] == r[1], (arm, B, shift)
    assert ns["BAD"][0] > 0 and ns["BAD"][1] == 0
