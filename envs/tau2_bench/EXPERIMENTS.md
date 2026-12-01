# Retail experiment status — 2026-12-02

[English](#english) | [简体中文](#中文)

## English

### Code

- `RetailSession` and `RetailToolWorker` execute English and Chinese tasks with isolated state and upstream terminal scoring. `RetailAgentLoopWorker` passes action-token ranges, episode rewards, and trajectory IDs to RLinf. Customer messages and tool results are context, not actions.
- [`tau2_retail.train`](tau2_retail/train.py) and [`retail_train.yaml`](configs/retail_train.yaml) connect the existing workers to RLinf's synchronous FSDP actor, trajectory GRPO, and SGLang weight synchronization. The trainer does not implement a separate optimizer.
- The gateway can overlap independent sessions and drains in-flight work before cleanup. It stays serial by default because the four-way experiment did not show a reliable speedup.

### Verified

| Check | Result |
|---|---|
| Offline contracts | 16 passed, including task metadata, actor masks, cross-session overlap, and shutdown with active requests. |
| Frozen model, Transformers `TP=2` | Two RTX 5090s; Llama 3.2 3B exported to BF16 from cached 4-bit weights. English `34` and Chinese `66_zh_identity` both retrieved a synthetic order. Both ended at the two-turn limit without a task score. |
| Frozen model, RLinf + SGLang `TP=2` | English `34`; both ranks loaded weights. Query and response used the actual tool result, produced two training rows, and ended with `user_stop`. Offline customer and judge; task reward 0. |
| Synchronous single-GPU training smoke | A tiny randomly initialized Llama with the Retail tokenizer, two tasks × two sampled episodes, eight new tokens per turn, and offline providers. Both the serial baseline and four-way candidate completed two steps. Rewards and gradient norms were all zero; this alone does not prove parameter movement. |
| Synthetic reward-difference check | Two single-GPU updates with injected rewards 0 and 1 within each group. Gradient norms were 1.468 and 1.435; the actor changed 1,351,825 and 1,662,669 BF16 parameter values. Step 2 ran after a second weight sync; no independent engine-side readback was done. |

The AutoDL runner used the pinned RLinf revision, PyTorch `2.11.0+cu130`, Transformers `5.6.1`, Ray `2.60.1`, and SGLang `0.5.12.post1`. The isolated RLinf copy needed two compatibility changes: skip non-module `sys.modules` entries in its SGLang patcher and defer Megatron-only type imports in `AgentRunner` for the FSDP-only environment. Actor attention used SDPA after a FlashAttention 4 compatibility failure. These changes were not made to upstream RLinf by this branch.

### Performance

| Measurement | Serial baseline | Four-way candidate |
|---|---:|---:|
| Gateway-only median: four bilingual lookup episodes, 700 ms simulated customer wait, three timed runs after warmup | 6.10 s | 6.04 s |
| Single-GPU training rollout time, two steps (one run per configuration) | 9.97 s / 5.35 s | 12.56 s / 12.11 s |
| Single-GPU training step time, same runs | 12.46 s / 6.86 s | 15.16 s / 13.66 s |

These are small smoke measurements, not a throughput claim. The gateway probe includes scenario loading, tools, and session close; the training runs also include actual generation. The training timings do not isolate the concurrency effect. The standalone engine comparison produced no usable throughput pair: vLLM 0.34.0 timed out before initialization, and the SGLang probe rejected minimum-generation handling with its tokenizer disabled. Neither outcome measures serving speed.

### Next

1. Verify a nonzero reward difference with real bilingual task outcomes, confirm actor weights change, and read back the new policy from the next rollout. Then run the single-node `TP=2` training and weight-sync regression.
2. Measure vLLM against SGLang on the same GPU, checkpoint, eager/graph and cache settings, sampling workload and concurrency. Compare completed episodes/s, output tokens/s, p50/p95 latency and GPU time separately from gateway/provider time; include weight-sync time in the training comparison.
3. Profile the bottleneck before changing kernels or scheduling. Run 20–50 updates with a held-out bilingual evaluation only after the training loop and performance baseline are stable.

## 中文

### 代码进度

- 已接通中英文 Retail 会话、工具执行和上游终局评分。AgentLoop 把采样 token、会话奖励和轨迹归属交给 RLinf；顾客消息和工具结果只作上下文。
- 已加入[训练入口](tau2_retail/train.py)和 [Hydra 配置](configs/retail_train.yaml)，复用 RLinf 的同步 FSDP Actor、轨迹级 GRPO 和 SGLang 权重同步，不另写优化器。
- 工具网关支持不同会话并发，同一会话仍按序执行，关闭时等待已接收的请求。四路并发没有显示稳定收益，所以默认仍为串行。

### 实验结果

| 验证 | 结果 |
|---|---|
| 离线测试 | 16 项通过，涵盖任务元数据、Actor 损失掩码、会话并发和关闭。 |
| Transformers `TP=2` 冻结权重 | 双 RTX 5090，Llama 3.2 3B 从缓存的 4-bit 权重导出 BF16。英文 `34` 和中文 `66_zh_identity` 均成功查单，两轮截断，无终局分数。 |
| RLinf + SGLang `TP=2` 冻结权重 | 英文 `34`，两卡加载权重，查单后根据返回继续生成，产出两条训练序列，以 `user_stop` 结束。顾客和评分均为离线替身，任务奖励为 0。 |
| 单卡同步训练冒烟 | 使用随机初始化的微型 Llama、Retail tokenizer 和离线顾客／评分；两个任务各采样两条会话，每轮最多 8 个新 token。串行和四路并发均跑完两步，但奖励和梯度均为零，不能据此证明参数变化。 |
| 合成奖励差异检查 | 单卡两步，组内注入 0 和 1 的奖励。梯度范数为 1.468 和 1.435，Actor 分别改变 1,351,825 和 1,662,669 个 BF16 参数值。第二步在再次同步后完成，但未独立读取推理端权重。 |

AutoDL 使用固定 RLinf 提交、PyTorch `2.11.0+cu130`、Transformers `5.6.1`、Ray `2.60.1`、SGLang `0.5.12.post1`。实验副本跳过了 SGLang 补丁扫描中的非模块条目，将 `AgentRunner` 的 Megatron 类型导入改为仅供类型检查，并用 SDPA 避开 FlashAttention 4 兼容问题；这些修改未写入上游 RLinf。

### 性能对照

| 测量 | 串行基线 | 四路并发 |
|---|---:|---:|
| 纯网关：四条中英文查单、模拟顾客等待 700 ms，预热后 3 次中位数 | 6.10 秒 | 6.04 秒 |
| 单卡训练 rollout，两步（每个配置只跑一次） | 9.97 / 5.35 秒 | 12.56 / 12.11 秒 |
| 同次训练每步总耗时 | 12.46 / 6.86 秒 | 15.16 / 13.66 秒 |

这是小样本冒烟对照，不能用来宣称吞吐提升。纯网关包含场景加载、工具调用和会话关闭；训练计时另外包含真实 GPU 生成，无法单独归因于并发。独立引擎测试没有产生可比吞吐：vLLM 0.34.0 在初始化前超时，SGLang 探针的最少生成长度与关闭 tokenizer 的配置冲突。两者均不能作为速度结论。

### 待办

1. 用真实中英文任务产生组内奖励差异，实测非零梯度、参数变化及下一轮 rollout 读回新权重；再验证单机双卡训练同步。
2. 用相同 GPU、权重、图捕获／缓存设置、采样负载和并发度对比 vLLM 与 SGLang。单列 episode/s、输出 token/s、p50/p95 延迟、GPU 时间和工具／顾客时间，训练对照另外计入权重同步。
3. 定位瓶颈后再改调度或内核；训练闭环和性能基线稳定后，再做 20–50 步与中英文留出评测。
