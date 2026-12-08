# Benchmark data

The paper evaluates four SciKnowEval subjects and a ToolAlpaca-derived tool-use task. Supply your prepared splits locally to reproduce the benchmark. The small, independently written [examples](../examples/data/) exercise both input formats.

Each task has a `train.jsonl` and a `test.jsonl` file, with one JSON object per line. The following counts describe the prepared paper splits.

| Directory under the data root | Training examples | Test examples |
| --- | ---: | ---: |
| `sciknow_biology/` | 540 | 60 |
| `sciknow_chemistry/` | 1,896 | 204 |
| `sciknow_material/` | 842 | 93 |
| `sciknow_physics/` | 720 | 80 |
| `tooluse/` | 4,046 | 97 |

**Science tasks.** Each training record contains a `messages` list ending in the user's question and a correct `answer` label. An optional `output_text` supplies a reference solution for the teacher. Test records contain `prompt` and `answer`. [Example training file](../examples/data/sciknow_physics/train.jsonl) · [Example test file](../examples/data/sciknow_physics/test.jsonl)

**Tool use.** Each record contains a `prompt` string and a `golden_answer` list. Each expected call has an `Action` name and an `Action_Input` string containing a JSON object. Training records can also provide `golden_response`, a list of demonstration strings. The evaluator compares the predicted calls to these labels locally. [Example training file](../examples/data/tooluse/train.jsonl) · [Example test file](../examples/data/tooluse/test.jsonl)

The release includes a reworded default ToolUse teacher instruction. To replay the paper's wording, place the original teacher template in `tooluse/teacher_prompt.txt` next to the training split. Its two placeholders are `$orig_content` and `$output_text`. A run that uses the default instruction or different splits can produce different scores. [Original upstream template](https://github.com/idanshen/Self-Distillation/blob/d77573212fa0a3ae2eeb64b9b44db1c251f75e3e/main.py)

The source datasets have their own terms. Their upstream releases may use different splits and reference solutions from those used in the paper. [SciKnowEval](https://github.com/HICAI-ZJU/SciKnowEval) · [ToolAlpaca](https://github.com/tangqiaoyu/ToolAlpaca)
