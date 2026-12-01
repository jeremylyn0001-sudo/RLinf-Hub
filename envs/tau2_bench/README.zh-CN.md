# τ²-bench Retail

[English](README.md) | [简体中文](README.zh-CN.md)

这个 RLinf ToolWorker 封装了 [τ²-bench](https://github.com/sierra-research/tau2-bench) 的中英文文字客服环境。每个会话使用独立的模拟订单数据库，结束后沿用上游评分规则。对应的 RLinf 提交为 `28dea4ba95a40111eb9e2c227d86fb63d329d083`。

## 安装

按 [RLinf 安装指南](https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html) 准备指定版本的 Python 3.12 环境。在 Hub 根目录安装固定版本的 τ²-bench，并设置任务数据路径：

```bash
export GIT_LFS_SKIP_SMUDGE=1
python -m pip install --src "$PWD/.retail-src" -r envs/tau2_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/.retail-src/tau2/data"
export PYTHONPATH="$PWD/envs/tau2_bench${PYTHONPATH:+:$PYTHONPATH}"
```

## 使用

按语言列出可以交给 worker 的任务 ID：

```bash
python -m tau2_retail --language zh
```

输出包含 `66_zh_identity` 等任务 ID。用 `--language en` 查看英文任务。

构造 worker 时参考[配置文件](configs/retail_worker.yaml)。把 `TAU2_USER_MODEL` 设为 LiteLLM 模型标识，并配置对应服务的凭据。部分任务还需要上游评分模型的服务凭据。在 RLinf 启动脚本里用 `tool_worker_info()` 注册已启动的 `RetailToolWorker`。同一会话的请求必须使用同一个 `session_id`，发给同一个 worker。

| 请求 | 参数 | 返回 |
|---|---|---|
| `session_start` | `language`、`task_id`、`seed` | 客服规则、工具定义和初始消息 |
| `execute` | `assistant`：τ²-bench 的文字客服消息，按需附 `tool_calls` | 新的工具或顾客消息、`done`，以及仅在结束时返回的奖励 |
| `session_end` | 无 | 关闭会话并释放状态 |

每条 `ToolChannelRequest` 的 `tool_name` 都填 `tau2_retail`。响应按 `session_id` 返回；同一会话一次只发一个请求。工具业务错误以工具消息返回，格式错误的请求返回 `success=False`。

## 单卡 rollout

使用本地 Llama 3.2 Instruct 权重，以及装有 `transformers` 和 `accelerate` 的 CUDA PyTorch 环境。实测的 4-bit 权重还需要 `bitsandbytes`。按上文配置 `TAU2_USER_MODEL` 和对应服务凭据，并把 `RETAIL_MODEL_PATH` 设为本地权重目录。

```bash
python -m tau2_retail.rollout --model-path "$RETAIL_MODEL_PATH" \
  --tensor-parallel-size 1 --language en --task-id 34
```

中文示例使用 `--language zh --task-id 66_zh_identity`。命令在当前进程驱动 `RetailSession`，输出 JSON 轨迹，包括会话消息、每轮输入和生成的 token ID，以及 Retail 返回的结果。达到客服轮数上限时，未结束的会话会关闭，返回 `done: false` 和 `reward: null`。首版采用贪心解码。张量并行度大于 1 时，程序在加载权重前报错。

## 同步 GRPO 训练

使用固定版本的 RLinf **agentic** 环境（包括 `AgentRunner` 导入的依赖）、SGLang 和本地非量化 Llama 3.2 Instruct 权重。设置 `RETAIL_MODEL_PATH`、`TAU2_USER_MODEL`，以及顾客和语义评分服务所需的凭据。单卡推理示例的 4-bit 权重不用于训练。

```bash
CUDA_VISIBLE_DEVICES=0 LITELLM_LOCAL_MODEL_COST_MAP=True python -m tau2_retail.train
```

[训练配置](configs/retail_train.yaml) 使用同步 FSDP Actor、SGLang 和按轨迹计算优势的 GRPO。默认用两个示例任务，每个任务采样四条会话，共做两步更新。正式实验可覆盖 `data.train_tasks`、`runner.max_epochs`、`runner.max_steps` 和 `runner.save_interval`。工具网关默认串行；可设置 `tools.retail.max_inflight=4` 并行处理不同会话，同一会话仍按顺序执行。

## 验证

在 Hub 根目录运行 CPU 测试。测试使用真实的 Retail 任务和工具，只用固定响应替代顾客和评分模型的调用：

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest -q envs/tau2_bench/tests
```

离线测试覆盖中英文奖励、会话隔离和关闭、RLinf 请求与 Actor 损失掩码协议，以及固定客服输出的本地 rollout。GPU 实测和待办见[实验进度](EXPERIMENTS.md#中文)。
