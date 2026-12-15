# ECOS: Exploration-Calibrated On-Policy Self-Distillation

**Accepted at AAAI 2027** · [Paper](https://arxiv.org/abs/2612.09310) · [PDF](paper/ECOS.pdf) · [Try on CPU](#try-calibration-on-cpu) · [Training](#training) · [Evaluation](#evaluation) · [Use ECOS in your trainer](#using-the-calibration-elsewhere)

Chengxiang Huang<sup>1</sup>, Haopeng Zhang<sup>1</sup>, Rui Dai<sup>1</sup>, Kaikui Liu<sup>1</sup>, Xiangxiang Chu<sup>1</sup>, and Piotr Koniusz<sup>2,3</sup>

<sup>1</sup> Amap Alibaba · <sup>2</sup> University of New South Wales · <sup>3</sup> CSIRO

[![Watch the 51-second ECOS paper overview. How does ECOS keep a student model exploring during self-distillation?](assets/ecos-demo.svg)](assets/ecos-overview.mp4)

A model can learn from a version of itself that gets to see the answer key. The student tries the problem on its own. The teacher reads the student’s work and scores each possible next token.

Amplifying the teacher’s preferences can help the student learn. In some runs, just a few updates were enough for the model to start repeating nearly identical short answers. **ECOS checks each training target before the update.** It estimates how much the target would reduce the entropy of a whole answer, including the effect on later choices. It adjusts the target only when the predicted drop exceeds a limit derived from the original teacher.

On Qwen3-1.7B physics, the best run reached 57.5% accuracy with or without ECOS. Across five matched seeds, the lowest score rose from 25% to 45%. On Qwen3-4B chemistry, the mean barely changed and the spread grew. [See all five pairs in Table 2](https://arxiv.org/html/2612.09310v1#S5.T2).

## Try calibration on CPU

From the repository root, use Python 3.10 and run the following commands. No model weights are needed.

```bash
python -m pip install -e '.[check]'
python examples/calibration_cpu.py
```

```text
16 synthetic samples | seed 0 | sharpen 5 | omega 1
observe | flagged 3 | changed []
project | flagged 3 | changed [2, 6, 9]
```

Both modes flag the same three samples. `observe` returns the original targets. `project` applies the corrections to samples 2, 6 and 9 (zero-based IDs). The test uses synthetic inputs. Full training requires GPUs.

<details>
<summary>See the 16 input scores and try another batch</summary>

![Inputs 2, 6 and 9 fall below their own bounds. The output dots move back to the zero line.](assets/target-calibration.png)

Each bar shows the predicted change in entropy relative to that sample’s lower bound. For a second example, run `python examples/calibration_cpu.py --sharpen 3`. Sample 4 now needs an adjustment too. The argument changes the synthetic inputs. The calibration parameter ω stays at 1.

[Example script](examples/calibration_cpu.py) · [Calibration code](src/ecos/entropy_flux.py)

</details>

## Training methods

This repository includes training and evaluation code for ECOS and two baselines.

| Method   | `--method` | Target used in the forward-KL loss                                   |
|----------|------------|----------------------------------------------------------------------|
| OPSD     | `opsd`     | privileged teacher distribution                                      |
| ExOPSD   | `exopsd`   | reward-extrapolated target (entropy flux is logged, not enforced)    |
| ECOS     | `ecos`     | reward-extrapolated target, calibrated with the entropy-flux budget  |

## Repository layout

```
configs/
  default.yaml           shared training settings
  paper.yaml             per-setting omega / learning rate / epochs used in the paper
  deepspeed/zero2.json   DeepSpeed ZeRO-2 config
data/README.md           input formats and benchmark split sizes
examples/data/           small synthetic physics and tool-use splits
examples/calibration_cpu.py   compare observe and project on synthetic targets
scripts/
  train.sh               launch training on the local GPUs, then evaluate the final checkpoint
  eval.sh                evaluate a checkpoint
  run_table.sh           run all five tasks x three seeds for one method and model
src/ecos/
  entropy_flux.py        entropy-flux estimate and target calibration (the ECOS method)
  trainer.py             OPSD / ExOPSD / ECOS loss on top of the on-policy distillation trainer
  distil_trainer.py      on-policy self-distillation trainer (rollouts with vLLM, EMA teacher)
  distil_config.py       trainer arguments
  data.py                prompts and data loading
  train.py               training entry point
  evaluate.py            evaluation entry point
  metrics.py             answer checking
tests/                   CPU unit tests for the calibration
```

## Installation

Use Python 3.10 for the examples below. The calibration tests and data checks run on CPU.

```bash
python -m pip install -e '.[check]'
python -m pytest -q
python -m ecos.train --method ecos --model Qwen/Qwen3-1.7B --task physics --data_root examples/data --dry_run
```

The dry run reads two synthetic training examples and prints the resolved configuration. It does not download a model. Full training and evaluation use Linux, NVIDIA GPUs and the CUDA training stack.

```bash
conda create -n ecos python=3.10 -y
conda activate ecos
pip install -r requirements.txt -c constraints/linux-py310.txt
pip install flash-attn --no-build-isolation
pip install -e .
```

The [Linux constraints](constraints/linux-py310.txt) pin the training dependencies resolved for this source release. The original GPU environment was not archived with the code. If FlashAttention is unavailable, skip its installation and add `--set attn_implementation=sdpa` to the training command.

## Training

`scripts/train.sh` launches `torchrun` on all visible GPUs, trains, and then evaluates the last
checkpoint with vLLM. Models are loaded from the Hugging Face Hub or from a local directory.
Prepare the task files before running the benchmark. [Data formats and split sizes](data/README.md)

```bash
bash scripts/train.sh --method ecos --model Qwen/Qwen3-1.7B --task physics --seed 42
```

Arguments:

- `--method`: `opsd`, `exopsd` or `ecos`
- `--task`: `biology`, `chemistry`, `material`, `physics` or `tooluse`
- `--model`: e.g. `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, or a local path
- `--seed`: random seed (the paper uses 42, 43, 44; the five-seed study uses 42-46)
- `--num_gpus`: number of GPUs (default: all visible GPUs)
- `--output_dir`: default `outputs/<method>/<model>/<task>/seed<seed>`
- `--data_root`: directory containing the prepared task splits (default `data/`)
- `--no_eval`: skip the evaluation after training
- `--set KEY=VALUE`: override any field of `configs/default.yaml`, e.g. `--set omega=0.06`

For the Qwen3 models used in the paper, the extrapolation strength `omega`, learning rate and number
of epochs are read from `configs/paper.yaml`; other models fall back to `configs/default.yaml`.
The paper runs used 8 GPUs with one prompt per GPU and four gradient-accumulation steps
(32 prompts per update), a maximum completion length of 1024 tokens, and the EMA teacher updated
after every optimizer step with rate 0.01.

### Reproducing the tables

Main results (three seeds per task):

```bash
bash scripts/run_table.sh ecos Qwen/Qwen3-1.7B
bash scripts/run_table.sh exopsd Qwen/Qwen3-1.7B
bash scripts/run_table.sh opsd Qwen/Qwen3-1.7B
```

Five-seed stability study (ExOPSD and ECOS share the same `omega` within each setting):

```bash
for seed in 42 43 44 45 46; do
  for method in exopsd ecos; do
    bash scripts/train.sh --method $method --model Qwen/Qwen3-1.7B --task physics --seed $seed --set omega=0.05
    bash scripts/train.sh --method $method --model Qwen/Qwen3-4B --task chemistry --seed $seed --set omega=0.06
  done
done
```

Ablations (`--method ecos` only):

| Ablation                          | Override                        |
|-----------------------------------|---------------------------------|
| w/o future-prefix term            | `--set flux_variant=no_future`  |
| w/o teacher-relative reference    | `--set flux_variant=no_reference` |
| w/o microbatch baseline           | `--set flux_variant=no_baseline` |
| clip to teacher                   | `--set calibration=clip`        |
| linear mix                        | `--set calibration=mix`         |

## Evaluation

```bash
bash scripts/eval.sh --model_path outputs/ecos/qwen3-1.7b/physics/seed42/checkpoint-100 \
    --task physics --output_dir outputs/eval/physics --tp_size 8
```

Use the checkpoint directory produced by your run. Decoding is greedy with at most 1024 new tokens. SciKnowEval answers are scored by exact match of
the option label; a ToolUse response is correct only if its tool calls and arguments match the
reference. Evaluation writes aggregate accuracy and counts to `eval_results.json`. Pass `--save_details` to save prompts, references and predictions locally in `eval_details.json`.

## Logged quantities

Besides the trainer's standard metrics, ExOPSD and ECOS runs log:

- `flux/unsafe_frac`: fraction of trajectories whose extrapolated target exceeds the entropy budget
- `flux/teacher`, `flux/extrapolated`, `flux/calibrated`, `flux/bound`: mean entropy flux of the
  teacher target, the extrapolated target, the target actually used, and the teacher-relative budget
- `flux/correction_kl`: per-token KL between the calibrated and the extrapolated target
- `flux/dual_mean`, `flux/dual_max`: tilt strength on calibrated trajectories
- `flux/completion_entropy`: mean summed token entropy of the sampled completions

For ExOPSD the calibration is only computed, never applied, so `flux/calibrated` reports what ECOS
would have used for the same batch.

## Using the calibration elsewhere

`ecos.calibrate_target` only needs log-probabilities that an OPSD trainer already computes:

```python
from ecos import calibrate_target

target_logps, stats = calibrate_target(
    student_logps,      # [B, T, V] float32, detached
    teacher_logps,      # [B, T, V] float32
    ext_logps,          # [B, T, V] float32, contiguous; calibrated in place
    sampled_ids,        # [B, T] sampled completion tokens
    completion_mask,    # [B, T] valid completion positions
    target_mask,        # [B, T] positions supervised by the loss
    omega=0.1,
)
```

`mode="observe"` computes the statistics without changing the target. With `omega=0` the target
reduces to the teacher distribution and the method reduces to OPSD.

## Data and upstream code

The paper uses prepared SciKnowEval and ToolUse splits. Small synthetic splits are included for checking the loader and evaluation format. The [data guide](data/README.md) gives the schemas and the split sizes used in the paper.

The on-policy trainer is adapted from Self-Distillation and Hugging Face TRL. The original ECOS code uses the MIT License. The two adapted trainer files retain Apache License 2.0. The paper and external data and models have separate terms. [ECOS license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
