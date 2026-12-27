"""Models, benchmarks, prompts and the released decoder settings, all with fixed revisions."""

import random

MODELS = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
}
DATA = {
    "math": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "humaneval": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"),
    "mathtrain": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"),
}
SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
# the authors' released settings per model and task (DAPD exp/dapd README and scripts; DAWN eval_instruct.sh)
DAPD_TAU = {
    "llada": {"math": (0.005, 0.05), "humaneval": (0.01, 0.05), "mbpp": (0.01, 0.02)},
    "dream": {t: (0.005, 0.01) for t in ("math", "humaneval", "mbpp")},
}
DAWN_TH = {
    "llada": {
        t: {"sink": 0.01, "edge": 0.07, "induce": 0.7, "low": lo}
        for t, lo in (("math", 0.75), ("humaneval", 0.8), ("mbpp", 0.7))
    },
    "dream": {t: {"sink": 0.03, "edge": 0.10, "induce": 0.75, "low": 0.8} for t in ("math", "humaneval", "mbpp")},
}


def prompt_text(task, r):
    if task == "math":
        return r["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    if task == "humaneval":
        return (
            "Write a solution to the following problem and make sure that it passes the tests:\n```python\n"
            + r["prompt"]
            + "\n```\nReturn the complete function in one Python code block."
        )
    return (
        "You are an expert Python programmer, and here is your task:\n"
        + r["text"]
        + "\nYour code should pass these tests:\n"
        + "\n".join(r["test_list"])
        + "\nReturn the complete function in one Python code block."
    )


def load_problems(split, n_dev=40):
    from datasets import load_dataset

    out = []
    if split == "dev":
        rng = random.Random(0)
        pool = []
        for s in SUBJECTS:
            d = load_dataset(DATA["mathtrain"][0], s, revision=DATA["mathtrain"][1], split="train")
            pool += [(f"mathtrain/{s}/{i}", r) for i, r in enumerate(d)]
        out += [("math", k, dict(r)) for k, r in rng.sample(pool, n_dev)]
        d = load_dataset(DATA["mbpp"][0], "full", revision=DATA["mbpp"][1], split="validation")
        out += [("mbpp", f"mbpp/{r['task_id']}", dict(r)) for r in list(d)[:n_dev]]
        return out
    d = load_dataset(DATA["humaneval"][0], revision=DATA["humaneval"][1], split="test")
    out += [("humaneval", r["task_id"], dict(r)) for r in d]
    d = load_dataset(DATA["math"][0], revision=DATA["math"][1], split="test")
    out += [("math", f"math500/{r['unique_id']}", dict(r)) for r in d]
    d = load_dataset(DATA["mbpp"][0], "full", revision=DATA["mbpp"][1], split="test")
    out += [("mbpp", f"mbpp/{r['task_id']}", dict(r)) for r in d]
    random.Random(1).shuffle(out)  # tasks mixed, so a stopped run is not one-sided
    return out


def config(kind, task, mask_id, eos):
    return {"mask_id": mask_id, "eos": eos, "kind": kind, "dapd_tau": DAPD_TAU[kind][task], "dawn": DAWN_TH[kind][task]}


def encode(tok, task, r):
    s = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text(task, r)}], add_generation_prompt=True, tokenize=False
    )
    return tok(s, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to("cuda")
