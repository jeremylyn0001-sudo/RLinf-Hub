# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch a frozen-checkpoint Retail rollout on RLinf's SGLang backend."""

import json
from typing import TYPE_CHECKING

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

if TYPE_CHECKING:
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult


def configure_placement(cfg: DictConfig) -> int:
    """Place one tensor-parallel rollout replica on the requested node."""
    width = cfg.rollout.tensor_parallel_size
    if type(width) is not int or width < 1:
        raise ValueError("rollout.tensor_parallel_size must be a positive integer")
    with open_dict(cfg.cluster.component_placement):
        cfg.cluster.component_placement["rollout,reward"] = (
            f"0-{width - 1}" if width > 1 else "0"
        )
    return width


def run(cfg: DictConfig) -> "DynamicRolloutResult":
    """Return RLinf's packed result without starting an actor or optimizer."""
    from rlinf.scheduler import Channel, Cluster, NodePlacementStrategy
    from rlinf.utils.placement import ModelParallelEvalComponentPlacement
    from rlinf.workers.agent.tool_worker import ToolChannelInfo

    from .agent_loop import RetailAgentLoopWorker
    from .tool_worker import RETAIL_TOOL, RetailToolWorker

    width = configure_placement(cfg)
    task = OmegaConf.to_container(cfg.task, resolve=True, throw_on_missing=True)
    worker_args = OmegaConf.to_container(
        cfg.tools.retail, resolve=True, throw_on_missing=True
    )
    cluster = Cluster(cluster_cfg=cfg.cluster)
    if cluster.num_accelerators < width:
        raise ValueError(
            f"Retail TP={width} needs {width} visible GPUs, found {cluster.num_accelerators}"
        )
    placement = ModelParallelEvalComponentPlacement(cfg, cluster)

    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    rollout = SGLangWorker.create_group(cfg, placement, weight_reload=None).launch(
        cluster,
        name="RetailRollout",
        placement_strategy=placement.get_strategy("rollout"),
    )
    agent = tool = None
    try:
        rollout.init_worker().wait()
        cpu = NodePlacementStrategy([0])
        agent = RetailAgentLoopWorker.create_group(cfg, placement).launch(
            cluster, name="RetailAgent", placement_strategy=cpu
        )
        tool = RetailToolWorker.create_group(**worker_args).launch(
            cluster, name="RetailTool", placement_strategy=cpu
        )
        generate_in = Channel.create("RetailGenerateIn")
        generate_out = Channel.create("RetailGenerateOut")
        tool_in = Channel.create("RetailToolIn")
        tool_out = Channel.create("RetailToolOut")
        results = Channel.create("RetailResults")
        tool.init_worker(tool_in, tool_out).wait()
        agent.init_worker(
            generate_in,
            generate_out,
            {"RetailTool": ToolChannelInfo([RETAIL_TOOL], True, tool_in)},
            {RETAIL_TOOL: "RetailTool"},
            tool_out,
        ).wait()
        tool.start_server().wait()
        rollout.rollout_serverless(generate_in, generate_out)
        agent.run_agentloop_rollout_group([], json.dumps(task), 1, results).wait()
        return results.get()
    finally:
        try:
            if tool is not None:
                tool.stop_server().wait()
        finally:
            rollout.stop().wait()


@hydra.main(version_base="1.3", config_path="../configs", config_name="retail_rollout")
def main(cfg: DictConfig) -> None:
    """Run one scored episode and report the sample sizes."""
    result = run(cfg)
    print(
        json.dumps(
            {
                "tensor_parallel_size": cfg.rollout.tensor_parallel_size,
                "prompt_lengths": result.prompt_lengths,
                "response_lengths": result.response_lengths,
                "rewards": result.rewards,
                "is_end": result.is_end,
                "termination_reason": result.extra_fields_traj["termination_reason"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
