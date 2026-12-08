# Third-party notices

## Code included in this repository

The ECOS Authors license the original implementation under the [MIT License](LICENSE). Two adapted files retain their upstream copyright headers and their Apache License 2.0 notices.

| Distributed file | Upstream source |
| --- | --- |
| `src/ecos/distil_config.py` | [Self-Distillation configuration](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/distil_config.py) |
| `src/ecos/distil_trainer.py` | [Self-Distillation trainer](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/distil_trainer.py) |

Both files build on Hugging Face TRL and carry the copyright of the HuggingFace Team. Their headers identify them as modified for ECOS. The distribution includes the [full Apache License 2.0](LICENSES/Apache-2.0.txt). [TRL v0.24.0](https://github.com/huggingface/trl/tree/v0.24.0)

## Packages installed separately

The core calibration uses PyTorch. The training and evaluation commands also use vLLM, Transformers, TRL, Accelerate, Datasets, DeepSpeed, PEFT, NumPy and PyYAML. The tests use pytest. FlashAttention is optional when training with SDPA. See the packages and versions in the [training requirements](requirements.txt).

The full Linux GPU environment can pull in components with additional terms, including LGPL-licensed frozendict, pycountry and Python-SoXR, FFmpeg in OpenCV wheels, MPL-licensed components, and NVIDIA libraries with their own terms. A wheel bundle or container distribution needs a review of the packages and libraries in that particular build. [frozendict](https://pypi.org/project/frozendict/) · [pycountry](https://pypi.org/project/pycountry/) · [Python-SoXR](https://github.com/dofuuz/python-soxr) · [OpenCV wheel licensing](https://github.com/opencv/opencv-python#licensing) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/eula/)

## Paper, models and data

The [paper](paper/ECOS.pdf) carries its own copyright notice. Model checkpoints and benchmark records are obtained separately under their respective terms. The [data guide](data/README.md) identifies the upstream datasets and the format expected by ECOS.
