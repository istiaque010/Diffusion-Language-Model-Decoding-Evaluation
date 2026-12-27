"""Score decoded answers. WARNING: this executes model-written code (subprocess, 10 s limit, memory limit, empty environment,
temporary directory). These limits are not a sandbox: run it only on a disposable Linux machine or container.

  python grade.py results/main/dream_test_fd-b1-bf16.jsonl   -> results/main/dream_test_fd-b1-bf16.scored.jsonl
"""

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import problems as A


def code_of(text, entry=None, head=""):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S)
    if entry:
        for b in blocks:
            if f"def {entry}" in b:
                return head + "\n" + b
    body = blocks[0] if blocks else text
    if entry and f"def {entry}" not in body:
        return head + "\n" + body
    return body


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def run_code(src):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w", encoding="utf-8").write(src)
        try:
            r = subprocess.run(
                [sys.executable, "-I", p],
                cwd=d,
                env={},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                preexec_fn=limits,
            )
            return int(r.returncode == 0)
        except subprocess.TimeoutExpired:
            return 0


def math_ok(args):
    gold, text = args
    from math_verify import parse, verify

    try:
        return int(bool(verify(parse(gold), parse(text))))
    except Exception:
        return 0


def main(path):
    from transformers import AutoTokenizer

    kind = os.path.basename(path).split("_")[0]
    name, rev = A.MODELS[kind]
    tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=True)
    eos = set(json.load(open(path.replace(".jsonl", ".meta.json")))["eos"])
    split = os.path.basename(path).split("_")[1]
    probs = {k: (t, r) for t, k, r in A.load_problems(split)}
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    mjobs, cjobs = [], []
    for d in recs:
        task, r = probs[d["key"]]
        for arm, o in d["arms"].items():
            ids = o["ids"]
            stop = next((j for j, t in enumerate(ids) if t in eos), len(ids))
            o["len"], o["trunc"] = stop, int(stop == len(ids))
            o["text"] = tok.decode(ids[:stop], skip_special_tokens=True)
            rp = o["rpass"]
            same = [(ids[j] == ids[j + 1]) for j in range(stop - 1) if rp[j] == rp[j + 1]]
            diff = [(ids[j] == ids[j + 1]) for j in range(stop - 1) if rp[j] != rp[j + 1]]
            o["same_n"], o["same_d"], o["diff_n"], o["diff_d"] = len(same), sum(same), len(diff), sum(diff)
            if task == "math":
                mjobs.append((o, r["solution"], o["text"]))
            elif task == "humaneval":
                head = r["prompt"].split(f"def {r['entry_point']}")[0]
                src = code_of(o["text"], r["entry_point"], head)
                cjobs.append((o, src + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n"))
            else:
                src = code_of(o["text"])
                cjobs.append(
                    (o, src + "\n" + (r.get("test_setup_code") or "") + "\n" + "\n".join(r["test_list"]) + "\n")
                )
    with ProcessPoolExecutor(os.cpu_count() or 4) as ex:
        for (o, _, _), ok in zip(mjobs, ex.map(math_ok, [(g, t) for _, g, t in mjobs], chunksize=8)):
            o["ok"] = ok
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        for (o, _), ok in zip(cjobs, ex.map(run_code, [s for _, s in cjobs])):
            o["ok"] = ok
    # the reference solutions must pass, otherwise the grader is broken
    chk = [
        (
            run_code(r["prompt"] + r["canonical_solution"] + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n")
            if t == "humaneval"
            else run_code(r["code"] + "\n" + (r.get("test_setup_code") or "") + "\n" + "\n".join(r["test_list"]))
        )
        for t, r in list(probs.values())[:80]
        if t != "math"
    ]
    print(f"reference code passes: {sum(chk)}/{len(chk)}", flush=True)
    with open(path.replace(".jsonl", ".scored.jsonl"), "w", encoding="utf-8") as f:
        for d in recs:
            f.write(json.dumps(d) + "\n")
    print("GRADED", path, len(recs), flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
