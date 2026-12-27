"""Recompute every analysis, figure and table from the saved outputs in results/ (CPU only, about a minute)."""

import subprocess
import sys

R = "results/main"
STEPS = [
    ["code/analyze_batch.py", R, "test"],
    ["code/early_gaps.py", f"{R}/analysis_test.json"],
    ["code/posthoc.py", R],
    ["code/gap_noise.py", R],
    ["code/anatomy.py", R],
    ["code/analyze_float16.py"],
    ["literature/survey.py"],
    ["code/paired.py"],
    ["code/plot_results.py"],
    ["code/plot_method.py"],
    ["code/make_tables.py"],
]
for s in STEPS:
    print("running", " ".join(s), flush=True)
    subprocess.run([sys.executable, "-X", "utf8", *s], check=True, stdout=subprocess.DEVNULL)
print("done: see results/main/*.json, figures/ and tables/results.md")
