"""python run_batch.py --model dream --split test --out results/main --conds fd:1:bf16,dapd:16:bf16 [--sub 60]
One file per condition: <model>_<split>_<decoder>-b<B>-<dtype>[tag].jsonl. Finished problems are skipped on restart."""

import argparse
import json
import os
import random
import time

import torch

import batch_engine as Z
import problems as A

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--conds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sub", type=int, default=0, help="fixed random subset with prompts of at most 300 tokens")
ap.add_argument("--n", type=int, default=0, help="fixed stratified random set of n problems")
ap.add_argument("--tag", default="")
ap.add_argument("--fidelity", default="", help="reference file: compare batch size 1 with the released decoders")
ap.add_argument("--fidonly", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
conds = [c.split(":") for c in a.conds.split(",")]
dt = {"bf16": torch.bfloat16, "fp32": torch.float32}
assert len({c[2] for c in conds}) == 1, "one precision per process"
torch_dtype = dt[conds[0][2]]
from transformers import AutoModel, AutoTokenizer  # noqa: E402

name, rev = A.MODELS[a.model]
tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=True)
m = AutoModel.from_pretrained(name, revision=rev, trust_remote_code=True, torch_dtype=torch_dtype).to("cuda").eval()
if a.model == "llada":
    mask_id, layers, shift = 126336, m.config.n_layers, False
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), 126081} - {None}
    net = lambda x: m(x).logits
else:
    mask_id, layers, shift = m.config.mask_token_id, m.config.num_hidden_layers, True
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    net = lambda x: m.lm_head(m.model(x, return_dict=True).last_hidden_state)
pad = min(eos)
probs = [p for p in A.load_problems(a.split) if p[1] != "mbpp/493"]
enc = {k: A.encode(tok, t, r) for t, k, r in probs}
if a.n:
    he = [p for p in probs if p[0] == "humaneval"]
    ma, mb = ([p for p in probs if p[0] == t] for t in ("math", "mbpp"))
    g = random.Random(3)
    k = (a.n - len(he)) // 2
    probs = he + g.sample(ma, k) + g.sample(mb, a.n - len(he) - k)
if a.sub and not a.fidonly:
    probs = [p for p in probs if len(enc[p[1]]) <= 300]
    random.Random(2).shuffle(probs)
    probs = probs[: a.sub]
probs.sort(key=lambda p: (len(enc[p[1]]), p[1]))
task = {k: t for t, k, _ in probs}


def jobs(ps, **extra):
    for t, k, _ in ps:
        yield k, enc[k], {**A.config(a.model, t, mask_id, eos), **extra}


with Z.PadTap(layers) as tap:
    if a.fidelity:
        ref = {(d["arm"], d["key"]): d for d in json.load(open(a.fidelity))}
        for arm in ("dapd", "dawn"):
            ps = [p for p in probs if (arm, p[1]) in ref]
            s = n = 0
            for k, o in Z.decode_stream(net, jobs(ps, emulate_pos0=True, full=True), arm, 1, tap, shift, pad):
                s += sum(x == y for x, y in zip(o["ids"], ref[arm, k]["released"]))
                n += 256
            print(f"FIDELITY {a.model} {arm} {s}/{n} = {s / n:.3f}", flush=True)
            assert len(ps) == 10 and s / n >= 0.9
    for arm, B, dn in ([] if a.fidonly else conds):
        path = f"{a.out}/{a.model}_{a.split}_{arm}-b{B}-{dn}{a.tag}.jsonl"
        have = {json.loads(l)["key"] for l in open(path, encoding="utf-8")} if os.path.exists(path) else set()
        json.dump(
            {
                "model": A.MODELS[a.model],
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "eos": sorted(eos),
                "resumed_from": len(have),
                "batch": int(B),
                "dtype": dn,
            },
            open(path.replace(".jsonl", ".meta.json"), "w"),
        )
        todo = [p for p in probs if p[1] not in have]
        t0, n = time.time(), 0
        with open(path, "a", encoding="utf-8") as f:
            for k, o in Z.decode_stream(net, jobs(todo), arm, int(B), tap, shift, pad):
                f.write(
                    json.dumps({"key": k, "task": task[k], "seed": 0, "plen": len(enc[k]), "arms": {arm: o}}) + "\n"
                )
                f.flush()
                n += 1
                if n % 100 == 0:
                    print(f"  {arm} b{B} {n}/{len(todo)} {(time.time() - t0) / n:.2f} s each", flush=True)
        print(
            f"COND {a.model} {arm} b{B} {dn}{a.tag} n={n} {(time.time() - t0) / max(1, n):.2f} s/problem "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
            flush=True,
        )
print("BATCH_DONE", flush=True)
