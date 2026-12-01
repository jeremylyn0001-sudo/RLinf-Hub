# τ²-bench Retail

[English](README.md) | [简体中文](README.zh-CN.md)

This stateful RLinf ToolWorker wraps the [τ²-bench](https://github.com/sierra-research/tau2-bench) text Retail environment for English and Chinese. It runs each episode in its own simulator and uses the upstream terminal reward. The worker targets RLinf commit `28dea4ba95a40111eb9e2c227d86fb63d329d083`.

## Installation

Use a Python 3.12 RLinf environment at the pinned revision. Follow the [RLinf installation guide](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) for the base environment. From the Hub root, install the pinned τ²-bench dependency and make its task data available:

```bash
export GIT_LFS_SKIP_SMUDGE=1
python -m pip install --src "$PWD/.retail-src" -r envs/tau2_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/.retail-src/tau2/data"
export PYTHONPATH="$PWD/envs/tau2_bench${PYTHONPATH:+:$PYTHONPATH}"
```

## Usage

List the supported task IDs for the language you want to run:

```bash
python -m tau2_retail --language zh
```

The output lists IDs such as `66_zh_identity`. Use `--language en` for English task IDs.

Use [the worker config](configs/retail_worker.yaml) for the constructor arguments. Set `TAU2_USER_MODEL` to a LiteLLM model identifier and configure the corresponding provider credentials. Some tasks also need the upstream judge provider. Register the launched `RetailToolWorker` with `tool_worker_info()` in the RLinf driver, and send all requests for an episode to the same worker using the same `session_id`.

| Request | Arguments | Result |
|---|---|---|
| `session_start` | `language`, `task_id`, `seed` | Policy prompt, tool schemas, and initial messages |
| `execute` | `assistant`: τ²-bench text assistant message, with `tool_calls` if applicable | New tool or customer messages, `done`, and a reward only when the episode ends |
| `session_end` | None | Close the episode and release its state |

Set `tool_name` to `tau2_retail` on each `ToolChannelRequest`. Responses are keyed by `session_id`; send one in-flight request per session. Tool execution errors appear as tool messages. Malformed requests return `success=False`.

## Single-GPU rollout

Use a local Llama 3.2 Instruct checkpoint and a CUDA-enabled PyTorch environment with `transformers` and `accelerate`. The 4-bit checkpoint used in the GPU check also needs `bitsandbytes`. Set `TAU2_USER_MODEL` and its provider credentials as above, and set `RETAIL_MODEL_PATH` to your local checkpoint directory.

```bash
python -m tau2_retail.rollout --model-path "$RETAIL_MODEL_PATH" \
  --tensor-parallel-size 1 --language en --task-id 34
```

Use `--language zh --task-id 66_zh_identity` for the Chinese example. The command drives `RetailSession` in-process and prints a JSON trajectory with the conversation, per-turn prompt and generated token IDs, and the result from Retail. At the assistant turn limit, an unfinished episode closes with `done: false` and `reward: null`. The sampler uses greedy decoding. A tensor-parallel width greater than one raises an explicit error before loading weights.

## Synchronous GRPO training

Use the pinned RLinf **agentic** environment (including the dependencies imported by its `AgentRunner`), SGLang, and an unquantized local Llama 3.2 Instruct checkpoint. Set `RETAIL_MODEL_PATH`, `TAU2_USER_MODEL`, and any required customer and semantic-judge provider credentials. Do not use the 4-bit checkpoint from the single-GPU inference example as the training checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 LITELLM_LOCAL_MODEL_COST_MAP=True python -m tau2_retail.train
```

[The training recipe](configs/retail_train.yaml) runs synchronous FSDP actor training with SGLang and trajectory-level GRPO. It samples four episodes per task and defaults to two updates across the two example tasks. Override `data.train_tasks`, `runner.max_epochs`, `runner.max_steps`, and `runner.save_interval` for a longer run. The tool worker defaults to one in-flight call. Set `tools.retail.max_inflight=4` to opt into overlap across different sessions; calls to the same session stay ordered.

## Verification

Run the CPU tests from the Hub root. They use real Retail tasks and tools, and replace the customer and judge model calls with deterministic fixtures:

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest -q envs/tau2_bench/tests
```

The offline tests cover English and Chinese rewards, session isolation and shutdown, the RLinf request and actor-mask contracts, and a local rollout with scripted policy completions. See [experiment status](EXPERIMENTS.md#english) for GPU results and remaining work.
