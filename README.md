# GRPO-Zero

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
[![Tests](https://img.shields.io/badge/tests-53%20passing-brightgreen)](tests/)
[![GPU run](https://img.shields.io/badge/GPU%20run-RTX%20A6000-76b900)](results/RUN_2026-10-29.md)
[![GSM8K pass@1](https://img.shields.io/badge/GSM8K%20pass%401-47.2%25%20%28%2B4.4%29-blue)](results/RUN_2026-10-29.md)

**GRPO written from scratch: reinforcement learning with a verifiable reward that teaches a small LLM to do grade-school math better.**

GRPO-Zero trains **Qwen2.5-0.5B-Instruct** on **GSM8K** with **Group Relative Policy Optimization**, the RL algorithm behind DeepSeekMath and DeepSeek-R1. The reward is a deterministic answer checker, so there is no learned reward model, no critic network and no library trainer. Rollouts, group-relative advantages, the PPO-style clipped objective and the KL penalty to a frozen reference are all written by hand in [`src/grpo.py`](src/grpo.py). Hugging Face TRL is used only to cross-check the math in tests.

<p align="center">
  <img src="results/figures/before_after.png" width="70%" alt="Before vs after GRPO: 42.76% to 47.16% pass@1 on the full GSM8K test set">
</p>

> ### Headline: +4.4 points on the full GSM8K test set, from a real GPU run
> On **2026-10-29**, 200 GRPO steps with LoRA on **1x NVIDIA RTX A6000 (48 GB)** raised greedy pass@1 from **42.76% (564/1319)** to **47.16% (622/1319)**. The gain is statistically significant (exact McNemar, p ≈ 0.0005), and every number below comes from files committed in [`results/`](results/).

## Contents

- [What the project is](#what-the-project-is)
- [How GRPO works here](#how-grpo-works-here)
- [The verifier (reward)](#the-verifier-reward)
- [GPU run results](#gpu-run-results)
- [Proof of the GPU run](#proof-of-the-gpu-run)
- [Earlier run: Kaggle T4](#earlier-run-kaggle-t4)
- [Run it yourself](#run-it-yourself)
- [Repo layout](#repo-layout)
- [References](#references)

## What the project is

**Goal:** reproduce the core RLVR (RL from Verifiable Rewards) finding on a budget: **RL against a deterministic verifier measurably improves reasoning accuracy.** The result is reported as a baseline → trained pass@1 delta on the full GSM8K test set, using the same model, prompts, decoding and verifier for both rows.

**Why it's interesting:**

- **No reward model.** The reward is a small, unit-tested program that checks the final answer. The model can't game a learned judge.
- **No critic.** GRPO replaces PPO's value network with a **group baseline**. For each prompt it samples a group of G completions, scores them and normalizes rewards within the group. That's simpler and lighter on memory, which is why GRPO is the standard choice for verifiable-reward reasoning training.
- **Fits on one GPU.** LoRA, a reference model that reuses the same weights with the adapter switched off, bf16 and gradient checkpointing keep the whole loop on a single card.

```
GSM8K prompt ──▶ sample G=8 completions ──▶ verifier scores each (0/1 + 0.1 format bonus)
                        │
                        ▼
        group-relative advantage A_i = (r_i − mean) / (std + ε)      (no critic)
                        │
                        ▼
     clipped PPO-style policy update  +  KL penalty to frozen reference (k3 estimator)
                        │
                        ▼
              LoRA adapter update (bf16, grad checkpointing, resumable)
```

## How GRPO works here

Implemented in [`src/grpo.py`](src/grpo.py). For each prompt, sample a group of G completions {o_1, …, o_G} and score each with the verifier to get rewards r_i.

**1. Group-relative advantage.** The baseline is the group mean, so no critic is needed:

```text
A_i = (r_i - mean(r)) / (std(r) + eps)
```

Every token in completion i gets the same advantage A_i. If every completion in a group gets the same reward, A_i ≈ 0 and that prompt contributes nothing this step.

**2. PPO-style clipped policy loss**, with `rho_t = exp(logpi_theta(o_t) - logpi_theta_old(o_t))`:

```text
L_pol = -(1/G) Σ_i (1/|o_i|) Σ_t min( rho_t·A_i , clip(rho_t, 1-ε, 1+ε)·A_i )
```

**3. KL penalty to a frozen reference.** This uses the unbiased, low-variance "k3" estimator, which is never negative:

```text
KL_t = exp(logpi_ref(o_t) - logpi_theta(o_t)) - (logpi_ref(o_t) - logpi_theta(o_t)) - 1
```

**Total:** `L = L_pol + β·KL`, averaged per sequence and then over the batch.

**Memory levers:** LoRA policy, a frozen reference that is the same model with the adapter disabled (no second copy in memory), bf16, gradient checkpointing, micro-batched log-prob and gradient passes, capped completion length, and **resumable checkpoints** so a run survives GPU-quota disconnects.

## The verifier (reward)

[`src/verifier.py`](src/verifier.py) is deterministic and unit-tested. It extracts the final answer: the number after the last `####`, else the contents of `\boxed{}`, else the last number in the text. It normalizes commas, `$`, `%`, signs, decimals and fractions, then compares the result to the gold answer:

```
reward = 1.0 if correct else 0.0   +   0.1 if the answer is in #### / \boxed{} format
```

The format bonus doesn't depend on correctness, so it shapes output style without inflating the correctness signal.

## GPU run results

**Run of 2026-10-29 on 1x RTX A6000:** a full-test-set baseline eval, 200 GRPO steps (LoRA, lr 1e-5), then an eval of the trained policy. Both rows use greedy pass@1 on the **full GSM8K test set** (n=1319) with the same model, prompts and verifier.

| Setting | Model | Metric | n | Accuracy |
|---|---|---|---|---|
| Before: baseline (untrained) | Qwen2.5-0.5B-Instruct | pass@1 (greedy) | 1319 | **42.76%** (564/1319) |
| After: GRPO-trained (LoRA) | Qwen2.5-0.5B-Instruct + LoRA | pass@1 (greedy) | 1319 | **47.16%** (622/1319) |
| **Delta** | | | | **+4.4 pts** (~10% relative) |

### Run setup

| | |
|---|---|
| Hardware | 1x NVIDIA RTX A6000 (48 GB), lab machine `tottori` |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, bf16 |
| Adapter | LoRA r=16, alpha=32, dropout 0.05, on all attention and MLP projections |
| Trainable params | 8,798,208 / 502,830,976 (1.75%) |
| GRPO | 200 steps, 8 prompts/step × group size 8 (64 rollouts/step), temp 1.0, KL coef 0.04, clip 0.2, 1 PPO epoch |
| Learning rate | 1e-5 (config default is 1e-6) |
| Training time | ~28 s/step, 200 steps in 5574 s (~1.5 h) |
| Eval time (1319 problems) | baseline 1138 s (~19 min), trained 2235 s (~37 min) |

### What changed, problem by problem

<p align="center"><img src="results/figures/per_problem.png" width="85%" alt="Per-problem outcome: 163 fixed, 105 broken, net +58"></p>

| | Problems |
|---|---|
| Correct before and after | 459 |
| **Fixed by GRPO** (wrong → right) | **163** |
| Broken by GRPO (right → wrong) | 105 |
| Wrong before and after | 592 |

The net +58 is significant on a paired test (exact McNemar on the 268 discordant problems, p ≈ 0.0005). The trained model also puts its answer in the `####` / `\boxed{}` format far more often: **96.6%** of completions, against 79.1% before training.

### Training curves

The share of correct rollouts rose from **24.5%** (steps 0–19) to **45.6%** (steps 180–199). KL to the frozen base stayed small, ending around 0.025, with a few short spikes (the largest was ~0.14 at step 123).

![GRPO training curves: correct rollouts and KL vs step](results/figures/training_curves.png)

### Training dynamics

Mean reward went from 0.31 to 0.55 (20-step averages at start and end). Completions got **shorter** while getting more accurate (~319 → ~285 tokens). The PPO clip fraction stayed below 1%, and the gradient norm settled from ~0.7 to ~0.3 apart from a few isolated spikes. That is a stable, on-policy run.

![Training dynamics: reward, completion length, clip fraction, gradient norm](results/figures/training_dynamics.png)

### Before vs after: real outputs

Same question, same greedy decoding, taken directly from [`results/baseline_completions_full.json`](results/baseline_completions_full.json) and [`results/trained_completions.json`](results/trained_completions.json).

<details>
<summary><b>Example 1: punches per fight (GSM8K test index 516)</b> (gold answer: 375)</summary>

**Question:** On average Joe throws 25 punches per minute.  A fight lasts 5 rounds of 3 minutes.  How many punches did he throw?

**Before (baseline), predicted 125 ❌**

```text
Joe throws 25 * 5 = 125 punches in total.
Therefore, the answer is 125.
```

**After GRPO, predicted 375 ✅**

```text
To determine the total number of punches Joe threw, we need to follow these steps:

1. Calculate the duration of one round.
2. Multiply the duration of one round by the number of rounds in the fight.

First, let's find the duration of one round:
\[ \text{Duration of one round} = 3 \text{ minutes} \]

Next, calculate the total duration of the fight:
\[ \text{Total duration of the fight} = 5 \text{ rounds} \times 3 \text{ minutes/round} = 15 \text{ minutes} \]

Now, multiply the duration of one round by the number of rounds in the fight:
\[ \text{Total number of punches} = 15 \text{ minutes} \times 25 \text{ punches/minute} = 375 \text{ punches} \]

So, the total number of punches Joe threw is \( \boxed{375} \).
```

</details>

<details>
<summary><b>Example 2: arm wrestling (GSM8K test index 305)</b> (gold answer: 4)</summary>

**Question:** John arm wrestles 20 people.  He beats 80%.  How many people did he lose to?

**Before (baseline), predicted 12 ❌**

```text
12
```

**After GRPO, predicted 4 ✅**

```text
To determine how many people John lost to, we need to follow these steps:

1. Calculate the number of people John beat.
2. Subtract this number from the total number of people he arm wrestled.

First, let's calculate the number of people John beat:
\[ \text{Number of people beaten} = 80\% \times 20 = 0.80 \times 20 = 16 \]

Next, subtract the number of beaten people from the total number of people:
\[ \text{Number of people lost} = 20 - 16 = 4 \]

So, John lost to \( \boxed{4} \) people.
```

</details>

## Proof of the GPU run

These are screenshots of the terminal on the lab GPU machine (`vivek@tottori`, over SSH in tmux), taken right after the evals finished.

**`metrics.json` as written on the GPU box after both evals:** `baseline_full` 0.4276 vs `trained` 0.4716, `device: cuda`, n=1319.

<p align="center"><img src="results/screenshots/metrics_json.png" width="85%" alt="metrics.json on the lab GPU machine"></p>

**End of the full-test-set baseline eval:** running accuracy over all 1319 problems, ending at `pass@1 = 0.4276 (564/1319)` after 1138 s.

<p align="center"><img src="results/screenshots/baseline_eval.png" width="85%" alt="Baseline eval log on the lab GPU machine"></p>

**Raw artifacts from the run (all committed):**

| File | What it is |
|---|---|
| [`results/metrics.json`](results/metrics.json) | pass@1 for `baseline_full` and `trained` (plus an older n=100 dev subset) |
| [`results/train_log_lr1e5.json`](results/train_log_lr1e5.json) | per-step reward, accuracy, loss, KL, clip fraction, grad norm and completion length for all 200 steps |
| [`results/baseline_completions_full.json`](results/baseline_completions_full.json) | every baseline completion on the 1319 test problems |
| [`results/trained_completions.json`](results/trained_completions.json) | every trained-policy completion on the same problems |
| [`results/logs/train.log`](results/logs/train.log) | training stdout (`Done. 200 steps in 5574s`) |
| [`results/logs/baseline_eval.log`](results/logs/baseline_eval.log), [`results/logs/trained_eval.log`](results/logs/trained_eval.log) | eval stdout (`pass@1 = 0.4276` / `0.4716`) |
| [`results/RUN_2026-10-29.md`](results/RUN_2026-10-29.md) | full write-up with exact commands |

All figures are regenerated from these files with `python scripts/make_report_figures.py`.

> Note: the older `baseline` entry in `metrics.json` (0.47, n=100, Apple MPS) comes from a 100-problem dev subset and isn't comparable. Compare `baseline_full` with `trained`.

## Earlier run: Kaggle T4

Before the A6000 run there was a GPU run on a Kaggle **Tesla T4** ([`results/kaggle-t4-2026-10-15/`](results/kaggle-t4-2026-10-15/)). The T4 has no native bf16, so each step took ~215 s, and the 4.5 h kernel cap stopped training at step 75 of 200. The step-70 adapter evaluated at **43.29%** against a **43.97%** baseline (−0.68 pts, within noise).

![Kaggle T4 run: reward and KL vs step](results/kaggle-t4-2026-10-15/reward_curve.png)

That run showed the bottleneck: too few steps at lr 1e-6, with KL stuck around 0.001, so the policy barely moved. The A6000 run fixed both, with the full 200 steps and lr raised to 1e-5, and the gain appeared:

<p align="center"><img src="results/figures/gpu_runs.png" width="75%" alt="Kaggle T4 vs RTX A6000 runs"></p>

(The two baselines differ by about a point, 43.97% vs 42.76%, most likely because of different GPU numerics in greedy decoding (the T4 emulates bf16). Each run's delta is measured against its own baseline on the same hardware.)

## Run it yourself

**Dev, verifier and small eval (CPU or Apple MPS):**
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/                          # 53 tests
.venv/bin/python -m src.eval --n 100 --tag baseline           # baseline pass@1
```

**Training on a CUDA GPU (the A6000 run):**
```bash
python -m src.train --config configs/grpo_gsm8k.yaml --resume --lr 1e-5 \
    --save-dir checkpoints/grpo_lora_lr1e5 --log results/train_log_lr1e5.json
python -m src.eval --config configs/grpo_gsm8k.yaml --n 1319 --tag trained \
    --adapter checkpoints/grpo_lora_lr1e5 --save-completions results/trained_completions.json
python -m src.eval --config configs/grpo_gsm8k.yaml --n 1319 --tag baseline_full \
    --save-completions results/baseline_completions_full.json
python scripts/make_report_figures.py
```

**Colab:** open [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) and set Runtime → GPU. It clones the repo, then runs the tests, the overfit sanity check, the baseline, GRPO training and the trained eval, and plots the curves.

**Analysis:** [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) reads `results/` and shows the baseline-vs-trained delta, the reward/KL curves and the problems the trained policy fixed.

Everything is driven by [`configs/grpo_gsm8k.yaml`](configs/grpo_gsm8k.yaml), and the code picks the device automatically (`cuda → mps → cpu`). Training is resumable: pass `--resume` to continue from `checkpoints/…/training_state.pt` after a disconnect.

## Repo layout

```
src/verifier.py   RLVR reward: answer extraction + scoring (unit-tested)
src/data.py       GSM8K loader + Qwen2.5 chat prompt template
src/grpo.py       rollout, group advantages, per-token logprobs, clipped loss + KL, train step
src/train.py      training loop + reward/KL logging + resumable LoRA checkpointing
src/eval.py       pass@1 / pass@k, base model or trained adapter
configs/          grpo_gsm8k.yaml
tests/            verifier + GRPO-math unit tests (model-free, 53 tests)
notebooks/        colab_train.ipynb (end-to-end on a GPU), analysis.ipynb (before/after + curves)
scripts/          run_train.sh, run_eval.sh, plot_curves.py, make_report_figures.py (README figures)
results/          A6000 run: metrics, completions, train log, logs/, figures/, screenshots/
results/kaggle-t4-2026-10-15/   earlier Kaggle T4 run (70 of 200 steps)
```

## References

- Shao et al., 2024. **DeepSeekMath**: introduces GRPO. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- DeepSeek-AI, 2025. **DeepSeek-R1**: RLVR for reasoning. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Cobbe et al., 2021. **GSM8K**: Training Verifiers to Solve Math Word Problems. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
