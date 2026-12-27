"""python build.py <slug> <split> <n> <hours> <arm:B,...> [bf16|fp16] [dream|llada] [finished files,...]: writes float16/<slug>/{main.py,kernel-metadata.json} with the study code embedded.
Needs the environment variable KAGGLE_USERNAME."""

import base64
import io
import json
import os
import sys
import tarfile

H = os.path.dirname(os.path.abspath(__file__))
slug, split, n, hours, conds = sys.argv[1:6]
dt = sys.argv[6] if len(sys.argv) > 6 else "bf16"
kind = sys.argv[7] if len(sys.argv) > 7 else "dream"
b = io.BytesIO()
with tarfile.open(fileobj=b, mode="w:gz") as t:
    for f in ("batch_engine.py", "engine.py", "select_rules.py", "problems.py", "grade.py", "ref", "third_party"):
        t.add(os.path.join(H, "..", "code", f), f, filter=lambda x: None if "__pycache__" in x.name else x)
    for f in sys.argv[8].split(",") if len(sys.argv) > 8 else []:  # finished outputs of an earlier session
        t.add(f, "prior/" + os.path.basename(f))
src = open(os.path.join(H, "worker.py"), encoding="utf-8").read()
d = os.path.join(H, slug)
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "main.py"), "w", encoding="utf-8", newline="\n").write(
    f"CODE = '{base64.b64encode(b.getvalue()).decode()}'\nSPLIT, NP, HOURS, CONDS = {split!r}, {int(n)}, {float(hours)}, {conds!r}\nDT, KIND = {dt!r}, {kind!r}\n"
    + src
)
json.dump(
    {
        "id": f"{os.environ['KAGGLE_USERNAME']}/{slug}",
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    },
    open(os.path.join(d, "kernel-metadata.json"), "w"),
    indent=1,
)
