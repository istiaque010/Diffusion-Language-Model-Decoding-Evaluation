# Diffusion Language Model Decoding Evaluation

**Is a reported accuracy gain between two fast decoders larger than the numerical noise of the evaluation?**

Fast decoders for masked diffusion language models are usually compared by greedy accuracy at a single batch size. In half precision, however, the batch size changes rounding, and a tiny rounding difference can redirect a whole answer. This repository measures that effect, turns it into a **noise floor** for accuracy gaps, and compares published gaps with it. It contains the code, all model outputs with their scores, the survey data, and the scripts that produce every result below.

![One network call, how the decoder uses it, a real trace, and the noise floor](figures/method.png)

## Main findings

We decode 1,163 problems (MATH-500, HumanEval, MBPP) with three decoders (Fast-dLLM, DAPD, DAWN) on two models (LLaDA-8B-Instruct, Dream-v0-Instruct-7B) at batch sizes 1, 4 and 16.

1. **No decoder is favored.** We find no evidence that the batch size changes the gap between two decoders systematically (p = 0.71 for Dream and 0.51 for LLaDA).
2. **Single outcomes do change.** Between two batch sizes, 3 to 12% of the problems switch between correct and wrong. On a 500-problem benchmark, this can hide or create a gap of about 2 to 3 points.
3. **Most published gaps are below this floor.** Of 211 accuracy gaps from 27 papers, 163 (77%) lie below the noise floor, or 128 (61%) with our smallest estimate. Only 7 of the papers state a batch size.
4. **Precision matters.** In single precision, 1 of 300 outcomes changes, against 21 of 300 in bfloat16 on the same problems. In float16 on a second GPU type, about 2% of outcomes change.

A gap below the floor is **inconclusive**: it does not show that two decoders are equal. A gap above the floor still needs a paired test over problems.

![Changed outcomes, divergence of answers, and the share of rounding in the variance of a gap](figures/noise.png)

| Model | Decoder | B=1 | B=4 | B=16 | Changed outcomes (%) | Noise floor at 500 problems |
| --- | --- | --- | --- | --- | --- | --- |
| Dream | Fast-dLLM | 52.3 | 51.2 | 51.6 | 5.5 to 6.5 | 2.2 points |
| Dream | DAPD | 49.0 | 49.4 | 48.2 | 9.2 to 11.1 | 2.9 points |
| Dream | DAWN | 51.0 | 50.3 | 50.3 | 6.5 to 7.6 | 2.4 points |
| LLaDA | Fast-dLLM | 36.6 | 37.3 | 37.0 | 3.1 to 4.6 | 1.9 points |
| LLaDA | DAPD | 35.1 | 34.8 | 35.1 | 8.7 to 12.0 | 3.0 points |
| LLaDA | DAWN | 35.6 | 35.2 | 35.4 | 5.1 to 6.7 | 2.3 points |

Accuracy in % at batch size B, bfloat16, NVIDIA A40. More tables, with 95% intervals: [tables/results.md](tables/results.md).

## Use the noise floor in your own evaluation

1. Decode the same *n* problems at two batch sizes, with everything else fixed.
2. Count the share *f* of problems whose outcome (correct or wrong) changes.
3. Compute the floor in accuracy points:

$$F(n) = 1.96 \times 100 \sqrt{f/n}$$

```python
def noise_floor(correct_a, correct_b):
    """Outcomes (0 or 1) of the same problems at two batch sizes. Returns the floor in accuracy points."""
    n = len(correct_a)
    f = sum(x != y for x, y in zip(correct_a, correct_b)) / n
    return 1.96 * 100 * (f / n) ** 0.5
```

For example, *f* = 7.6% and *n* = 500 give a floor of 2.4 points. If two decoders have different *f*, use the larger one. When you report a comparison, state the batch size, the precision, the GPU, the floor, and a paired interval.

## Reproduce the results

| Level | What you do | What you need |
| --- | --- | --- |
| 1 | Recompute all numbers, figures and tables from our saved model outputs | Any computer, about a minute |
| 2 | Run the tests of the decoders and the statistics | Any computer, a few minutes |
| 3 | Decode and score the answers again | Linux and a large NVIDIA GPU, many hours |

Start with Level 1. It is enough to check every number reported here.

### Level 1: recompute the results from the saved outputs

**Step 1. Get the code and install the packages** (Python 3.12):

```bash
git clone https://github.com/istiaque010/Diffusion-Language-Model-Decoding-Evaluation.git
cd Diffusion-Language-Model-Decoding-Evaluation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Step 2. Run everything:**

```bash
python reproduce.py
```

The last line should be `done: see results/main/*.json, figures/ and tables/results.md`. A NumPy warning "Mean of empty slice" during `anatomy.py` is expected.

**Step 3. Check that nothing changed:**

```bash
git diff --stat -- results literature tables
```

No output means that your numbers are identical to ours. On Windows, Git may print warnings about line endings (CRLF and LF); they can be ignored. Random seeds are fixed. The figure files can differ in a few bytes, because PDF files store their creation time.

**Which script produces which result**

| Result | Expected value | Script | Output |
| --- | --- | --- | --- |
| Batch size does not favor a decoder | p = 0.71 (Dream), 0.51 (LLaDA) | `code/analyze_batch.py` | `analysis_test.json`, key `P1` |
| Changed outcomes and noise floors | 3 to 12%; 1.9 to 3.0 points at *n* = 500 | `code/analyze_batch.py` | `analysis_test.json`, key `P2` |
| Decoder gaps with 95% intervals | see [tables/results.md](tables/results.md) | `code/analyze_batch.py` | `analysis_test.json`, key `P3` |
| Published gaps below the floor | 163 of 211; smallest estimate 128 | `literature/survey.py` | `literature/survey.json`, key `summary` |
| Single precision against bfloat16 | 1 and 21 of 300 outcomes change | `code/posthoc.py` | `posthoc_test.json`, key `fp32 …` |
| float16 against bfloat16 | Dream 2.0 and 9.2%; LLaDA 2.2 and 6.0% | `code/analyze_float16.py` | `float16.json` |
| Where answers start to differ; variance split | see figure `noise` | `code/anatomy.py` | `anatomy.json` |
| Paired floor and required number of problems | keys `R1` and `R5` | `code/paired.py` | `paired.json` |

Outputs without a folder are in `results/main/`.

| Figure | Shows | Script |
| --- | --- | --- |
| `figures/method` | The approach and a real example | `code/plot_method.py` |
| `figures/forest` | Decoder gaps with intervals at each batch size | `code/plot_results.py` |
| `figures/noise` | Changed outcomes, divergence, variance split | `code/plot_results.py` |
| `figures/survey_scatter` | Published gaps against the noise floor | `code/plot_results.py` |
| `figures/protocols` | Effect of precision and of averaging batch sizes | `code/plot_results.py` |

To run one analysis alone, use the commands listed in `reproduce.py`, in the same order: later scripts read the files of earlier ones.

### Level 2: run the tests

```bash
python -m pytest tests
```

All 14 tests should pass. They run the decoders on a small random network in double precision and check that batching and padding do not change any answer, that batch size 1 equals a separate one-problem implementation, and that the statistical tests behave correctly on synthetic data.

### Level 3: decode the answers again

You need Linux and an NVIDIA GPU that holds an 8B model in bfloat16. We used an A40 with 48 GB; single precision needs about twice as much memory for the weights. The whole study took about 60 hours on A40 GPUs. Models and benchmarks are downloaded from Hugging Face at fixed revisions.

> **Warning.** `grade.py` executes code written by a language model. Its time and memory limits are not a sandbox. Run it only on a disposable machine or in a container.

**Step 1. Install the GPU packages** in a new environment:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-gpu.txt
```

**Step 2. Decode in bfloat16.** Each condition is written as `decoder:batch size:precision`. Decoders are `fd` (Fast-dLLM), `dapd` and `dawn`. An interrupted run continues where it stopped.

```bash
for model in dream llada; do
  for d in fd dapd dawn; do
    python code/run_batch.py --model $model --split test --out rerun --conds $d:1:bf16,$d:4:bf16,$d:16:bf16
  done
done
```

For a shorter check, run one model only.

**Step 3. Decode the single-precision subset** (optional; 60 problems for Dream, 40 for LLaDA):

```bash
C=fd:1:fp32,fd:16:fp32,dapd:1:fp32,dapd:16:fp32,dawn:1:fp32,dawn:16:fp32
python code/run_batch.py --model dream --split test --out rerun --conds $C --sub 60
python code/run_batch.py --model llada --split test --out rerun --conds $C --sub 40
```

**Step 4. Score the answers and analyze them:**

```bash
python code/grade.py rerun/*-bf16.jsonl      # and rerun/*-fp32.jsonl after Step 3
python code/analyze_batch.py rerun test
```

The analysis needs all nine bfloat16 conditions of a model. It writes `rerun/analysis_test.json`, which has the same format as `results/main/analysis_test.json`, so the two files can be compared directly.

**What to expect.** Your answers will not match ours token by token on other hardware or software, because half-precision rounding differs. That is the effect studied here. Accuracies should agree within about the noise floor, and the share of changed outcomes should be of similar size.

**Float16 runs** (optional). These used two T4 GPUs on Kaggle. `float16/build.py` packs the code into one Kaggle script; set `KAGGLE_USERNAME` first:

```bash
python float16/build.py dream-fp16 test 250 11 fd:1,fd:16 fp16 dream   # name, split, problems, hours, conditions
```

Repeat it for `dapd` and `dawn`, and for `llada` with 200 problems. The worker also scores the answers. Put its `*.scored.jsonl` files in `results/float16/` and run `python code/analyze_float16.py`. The worker sets `CUDA_LAUNCH_BLOCKING=1`, because our first runs at batch size 16 crashed on the T4 without it.

## Repository layout

| Path | Content |
| --- | --- |
| `code/engine.py`, `select_rules.py`, `batch_engine.py` | The three decoders and batched decoding with padding |
| `code/problems.py` | Models, benchmarks, prompts and decoder settings |
| `code/run_batch.py`, `grade.py` | Decoding and scoring |
| `code/analyze_batch.py` | Main analysis: changed outcomes, floors, gaps with intervals |
| `code/early_gaps.py` | The 26 gaps from the DAPD and DAWN papers that were selected before the runs |
| `code/posthoc.py`, `gap_noise.py`, `anatomy.py`, `paired.py` | Analyses added after the main results were seen (post hoc) |
| `code/analyze_float16.py` | float16 against bfloat16 on the same problems |
| `code/plot_*.py`, `make_tables.py` | Figures and tables |
| `float16/` | Worker and builder for the two-GPU float16 runs |
| `literature/survey.py`, `survey.json` | The 211 published gaps, exclusions, and what each paper reports |
| `literature/survey_audit.csv` | For each gap, where both numbers were found in the source table |
| `results/main/`, `results/float16/` | Scored outputs, run settings and analysis files |
| `tests/` | CPU tests |

### Output format

Each line of a `*.scored.jsonl` file is one problem. File names give the model, split, decoder, batch size and precision, for example `dream_test_fd-b16-bf16.scored.jsonl`.

| Field | Meaning |
| --- | --- |
| `key`, `task`, `plen` | Problem ID, benchmark, prompt length in tokens |
| `arms.<decoder>.ids`, `text` | Answer as tokens and as text |
| `arms.<decoder>.ok` | 1 if the answer is correct, otherwise 0 |
| `arms.<decoder>.calls`, `sched`, `rpass` | Number of network calls, tokens revealed per call, and the call that revealed each token |

Problem statements are not included; `problems.py` downloads them by ID.

## Scope

- The results cover two models of 7 to 8B parameters, three decoders, greedy decoding with 256 tokens, and three benchmarks. Measure *f* again for other settings.
- The float16 runs differ from the main runs in precision, GPU type and software version together, so they do not isolate the effect of precision.
- For GSM8K, which we did not decode, the survey uses the rate of changed outcomes pooled over our three benchmarks.
- The survey reads accuracy tables from arXiv papers. If you find an error in an entry, please open an issue.

## Third-party work

| Work | Use here | License |
| --- | --- | --- |
| [DAPD](https://arxiv.org/abs/2603.12996) | Selection functions, copied unmodified in `code/third_party/dapd_core.py` | MIT, `LICENSE_DAPD` |
| [DAWN](https://arxiv.org/abs/2602.06953) | Selection rule, ported in `code/select_rules.py` | MIT, `LICENSE_DAWN` |
| [Fast-dLLM](https://arxiv.org/abs/2505.22618) | Confidence threshold rule, reimplemented | |
| [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct), [Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | Models, not included | MIT, Apache 2.0 |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | Benchmarks, not included | none stated, MIT, CC BY 4.0 |

## License

The code in this repository is released under the [MIT License](LICENSE). Third-party files keep their own licenses.
