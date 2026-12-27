import base64
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import time

if "CHILD" not in os.environ:  # a GPU fault kills the process: restart it, finished answers are kept
    me = globals().get("__file__", "/kaggle/src/script.py")
    env = {**os.environ, "CHILD": "1", "CUDA_LAUNCH_BLOCKING": "1", "T0": str(time.time())}
    for k in range(4):
        rc = subprocess.run([sys.executable, me], env=env).returncode
        print("CHILD EXIT", rc, "attempt", k + 1, flush=True)
        if rc == 0:
            break
    sys.exit(rc)
T0 = float(os.environ["T0"])
W = "/kaggle/working"
C = "/tmp/acl"
os.makedirs(C, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall(C)
for f in (os.listdir(f"{C}/prior") if os.path.isdir(f"{C}/prior") else []):  # conditions finished in an earlier session
    if not os.path.exists(f"{W}/{f}"):
        open(f"{W}/{f}", "wb").write(open(f"{C}/prior/{f}", "rb").read())
print(
    subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout,
    flush=True,
)
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers==4.48.1",
        "tokenizers<0.22",
        "accelerate==1.4.0",
        "math-verify==0.8.0",
        "latex2sympy2_extended==1.10.2",
        "antlr4-python3-runtime==4.11.0",
    ],
    check=True,
)
os.chdir(C)
sys.path.insert(0, C)
import torch
import batch_engine as Z
import problems as A
from transformers import AutoModel, AutoTokenizer

name, rev = A.MODELS[KIND]
tok = AutoTokenizer.from_pretrained(name, revision=rev, trust_remote_code=True)
m = AutoModel.from_pretrained(
    name,
    revision=rev,
    trust_remote_code=True,
    torch_dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[DT],
    device_map="auto",
    max_memory={0: "9GiB", 1: "12GiB"},
).eval()
print(
    "loaded",
    round(time.time() - T0),
    "s",
    torch.__version__,
    torch.cuda.device_count(),
    torch.cuda.get_device_name(0),
    flush=True,
)
dev = "cuda:0"
dream = KIND == "dream"
if dream:
    layers, mask_id, eos = (
        m.config.num_hidden_layers,
        m.config.mask_token_id,
        {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")},
    )
else:
    layers, mask_id, eos = (
        m.config.n_layers,
        126336,
        {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), 126081} - {None},
    )
CHK = {}
BAD = [0, 0]  # rows read, rows with non-finite logits (float16 can overflow)


class Rows:  # logits stay on the GPU that made them; only the rows a decoder reads are moved
    def __init__(self, y):
        self.y = y

    def __getitem__(self, ix):
        i, r = ix
        o = self.y[i, r.to(self.y.device) if torch.is_tensor(r) else r].to(dev)
        BAD[0] += 1
        BAD[1] += int(not bool(torch.isfinite(o).all()))
        return o


LAST = [None]
if hasattr(m, "_hf_hook"):
    m._hf_hook.io_same_device = False


def net(x):
    if LAST[0] is not None:
        LAST[0].y = None  # free the previous logits before the next call
    LAST[0] = Rows(m.lm_head(m.model(x, return_dict=True).last_hidden_state) if dream else m(x).logits)
    return LAST[0]


class Tap(
    Z.PadTap
):  # the model spans two GPUs: the padding mask follows each layer, attention averages are taken on the first GPU
    def __enter__(self):
        super().__enter__()
        inner = torch.nn.functional.scaled_dot_product_attention

        def moved(q, *a, **kw):
            if self.keep is not None:
                self.keep = self.keep.to(q.device)
            return inner(q, *a, **kw)

        torch.nn.functional.scaled_dot_product_attention = moved
        return self

    def add(self, i, q, k):
        kp = self.keep
        self.keep = None if kp is None else kp.to(dev)
        super().add(i, q.to(dev), k.to(dev))
        self.keep = kp


probs = [p for p in A.load_problems(SPLIT) if p[1] != "mbpp/493"]
enc = {
    k: A.encode(tok, t, r).to(dev) if torch.is_tensor(A.encode(tok, t, r)) else A.encode(tok, t, r) for t, k, r in probs
}
if SPLIT == "test":  # same rule and order as the FP32 subset
    probs = [p for p in probs if len(enc[p[1]]) <= 300]
    random.Random(2).shuffle(probs)
    assert set(json.load(open("ref/fp32_keys.json"))[KIND]) <= {
        p[1] for p in probs[:NP]
    }, "FP32 problems not in the subset"
    print("FP32 subset ok", len(probs), flush=True)
else:
    random.Random(4).shuffle(probs)
probs = sorted(probs[:NP], key=lambda p: (len(enc[p[1]]), p[1]))
task = {k: t for t, k, _ in probs}
meta = {
    "model": [name, rev],
    "gpu": torch.cuda.get_device_name(0),
    "gpus": torch.cuda.device_count(),
    "torch": torch.__version__,
    "dtype": DT,
    "launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
    "done": {},
}
with Tap(layers) as tap:
    ref = {(d["arm"], d["key"]): d for d in json.load(open("ref/fidelity_%s_pos0.json" % KIND))}
    if SPLIT == "dev" and DT == "bf16":
        for arm in ("dawn",):
            ps = [p for p in A.load_problems("dev") if (arm, p[1]) in ref][:2]
            for k, o in Z.decode_stream(
                net,
                (
                    (k, A.encode(tok, t, r), {**A.config(KIND, t, mask_id, eos), "emulate_pos0": True, "full": True})
                    for t, k, r in ps
                ),
                arm,
                1,
                tap,
                dream,
                min(eos),
            ):
                print(
                    "released-code agreement on this GPU",
                    arm,
                    k,
                    sum(x == y for x, y in zip(o["ids"], ref[arm, k]["released"])),
                    "/ 256",
                    flush=True,
                )
    for f in (
        sorted(os.listdir(f"{C}/prior"))
        if os.path.isdir(f"{C}/prior") and not os.path.exists(f"{W}/check.json")
        else []
    ):
        if not f.endswith("-b1-fp16-t4.jsonl"):
            continue  # answers made without CUDA_LAUNCH_BLOCKING: rerun every 25th, keep the file only if all are identical
        old = {d["key"]: d for d in map(json.loads, open(f"{C}/prior/{f}"))}
        arm = f.split("_")[2].split("-")[0]
        ps = [p for p in probs if p[1] in old][12::25]
        new = dict(
            Z.decode_stream(
                net, ((p[1], enc[p[1]], A.config(KIND, p[0], mask_id, eos)) for p in ps), arm, 1, tap, dream, min(eos)
            )
        )
        same = {k: o["ids"] == old[k]["arms"][arm]["ids"] for k, o in new.items()}
        CHK[arm] = same
        print("RECHECK", arm, sum(same.values()), "of", len(same), "identical", flush=True)
        if not all(same.values()):
            [os.remove(f"{W}/{x}") for x in (f, f.replace(".jsonl", ".meta.json")) if os.path.exists(f"{W}/{x}")]
    if CHK:
        json.dump(CHK, open(f"{W}/check.json", "w"))
    for cond in CONDS.split(","):
        arm, B = cond.split(":")
        t0, n = time.time(), 0
        path = f"{W}/{KIND}_{SPLIT}_{arm}-b{B}-{DT}-t4.jsonl"
        have = [json.loads(l)["key"] for l in open(path)] if os.path.exists(path) else []
        assert len(have) == len(set(have)) and set(have) <= set(task)
        todo = [p for p in probs if p[1] not in set(have)]
        n = 0
        print(cond, "already finished", len(have), "to do", len(todo), flush=True)
        if not todo:
            meta["done"][cond] = len(have)
            continue
        resumed = (
            json.load(open(path.replace(".jsonl", ".meta.json"))).get("resumed_at", []) + [len(have)] if have else []
        )
        json.dump(
            {
                "resumed_at": resumed,
                "model": [name, rev],
                "gpu": meta["gpu"],
                "torch": meta["torch"],
                "eos": sorted(eos),
                "batch": int(B),
                "dtype": DT,
            },
            open(path.replace(".jsonl", ".meta.json"), "w"),
        )
        with open(path, "a") as f:
            for k, o in Z.decode_stream(
                net,
                ((p[1], enc[p[1]], A.config(KIND, p[0], mask_id, eos)) for p in todo),
                arm,
                int(B),
                tap,
                dream,
                min(eos),
            ):
                f.write(
                    json.dumps({"key": k, "task": task[k], "seed": 0, "plen": len(enc[k]), "arms": {arm: o}}) + "\n"
                )
                f.flush()
                n += 1
                if n % 20 == 0:
                    print(arm, B, n, round((time.time() - t0) / n, 2), "s each", flush=True)
                if time.time() - T0 > HOURS * 3600:
                    print("TIME LIMIT", flush=True)
                    break
        meta["done"][cond] = len(have) + n
        print(
            "COND",
            arm,
            "b" + B,
            "n",
            n,
            round((time.time() - t0) / max(1, n), 2),
            "s each; rows read",
            BAD[0],
            "non-finite",
            BAD[1],
            "; peak GB",
            [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())],
            flush=True,
        )
json.dump(meta, open(f"{W}/meta.json", "w"))
del m
torch.cuda.empty_cache()
r = subprocess.run(
    [sys.executable, "grade.py"] + [f"{W}/{f}" for f in os.listdir(W) if f.endswith("-t4.jsonl")],
    capture_output=True,
    text=True,
)
print(r.stdout[-1500:], r.stderr[-1500:])
print("KAGGLE_DONE", flush=True)
