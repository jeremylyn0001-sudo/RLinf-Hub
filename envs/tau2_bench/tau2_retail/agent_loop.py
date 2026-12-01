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

"""Drive Retail through RLinf's stateful tools and token generation channels."""

import asyncio
import json
from typing import Literal
from uuid import uuid4

from rlinf.agents.tool_call.schema import ToolChannelRequest
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)

from .rollout import LlamaRetailChat
from .tool_worker import RETAIL_TOOL


class RetailAgentLoopWorker(MultiAgentLoopWorker):
    """Produce one RLinf training row per sampled assistant turn."""

    def __init__(self, cfg, placement) -> None:
        super().__init__(cfg, placement)
        self._chat = LlamaRetailChat(self.tokenizer)
        self.extra_keys_traj = ["termination_reason"]

    def gen_extra_fields(
        self, task_results: list[MultiAgentLoopOutput], answer: str
    ) -> tuple[dict | None, dict | None, dict | None, dict]:
        """Identify the one trainable assistant in each Retail trajectory."""
        turn, trajectory, group, train = super().gen_extra_fields(task_results, answer)
        if not self.is_eval:
            turn_count = sum(len(result.single_turn_outputs) for result in task_results)
            train["idx_to_sub_traj"] = [0] * turn_count
        return turn, trajectory, group, train

    async def _exchange(
        self,
        session_id: str,
        kind: Literal["session_start", "execute", "session_end"],
        args: dict | None = None,
    ) -> dict:
        info = self.tool_channel_info_map[self.tool_name_map[RETAIL_TOOL]]
        await info.input_channel.put(
            ToolChannelRequest(session_id, kind, RETAIL_TOOL, args), async_op=True
        ).async_wait()
        reply = await self.tool_worker_output_channel.get(
            session_id, async_op=True
        ).async_wait()
        if not reply.success:
            raise RuntimeError(f"Retail {kind} failed: {reply.result}")
        return reply.result

    async def _request(
        self,
        session_id: str,
        kind: Literal["session_start", "execute", "session_end"],
        args: dict | None = None,
    ) -> dict:
        # Drain the outstanding response before session_end uses the same key.
        exchange = asyncio.create_task(self._exchange(session_id, kind, args))
        try:
            return await asyncio.shield(exchange)
        except asyncio.CancelledError:
            await asyncio.gather(exchange, return_exceptions=True)
            raise

    async def run_one_query(
        self, prompt_ids: list[int], answer: str
    ) -> MultiAgentLoopOutput:
        """Read task metadata from answer; construct prompts from the live session."""
        task = json.loads(answer)
        session_id = uuid4().hex
        turns = []
        try:
            state = await self._request(session_id, "session_start", task)
            tools = state["tools"]
            messages = [{"role": "system", "content": state["system_prompt"]}]
            while not state["done"]:
                messages.extend(
                    self._chat.observation(msg) for msg in state["messages"]
                )
                prompt_ids = self._chat.encode(messages, tools)
                budget = min(
                    self.cfg.algorithm.sampling_params.max_new_tokens,
                    self.cfg.runner.seq_length - len(prompt_ids),
                )
                if budget < 1:
                    raise ValueError(
                        "Retail prompt leaves no room for generation in runner.seq_length"
                    )
                generated = await self.generate(
                    prompt_ids, sampling_params={"max_new_tokens": budget}
                )
                response_ids = generated["output_ids"]
                if not response_ids or len(response_ids) > budget:
                    raise ValueError(
                        "Retail backend returned an empty or over-budget completion"
                    )
                logprobs = generated.get("logprobs") if self.return_logprobs else None
                if self.return_logprobs and (
                    logprobs is None or len(logprobs) != len(response_ids)
                ):
                    raise ValueError(
                        "Retail requires one rollout logprob per generated token"
                    )
                assistant = self._chat.decode(response_ids, turn=len(turns))
                state = await self._request(
                    session_id, "execute", {"assistant": assistant}
                )
                messages.append(self._chat.assistant_context(assistant))
                turns.append(
                    AgentLoopOutput(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        response_logprobs=logprobs,
                        is_end=state["done"],
                        version_start=generated.get("version_start"),
                        version_end=generated.get("version_end"),
                    )
                )
            if not turns or state["reward"] is None:
                raise RuntimeError(
                    "Retail episode ended without sampled turns or a scored result"
                )
            for turn in turns:
                turn.reward_score = state["reward"]
            return MultiAgentLoopOutput(
                single_turn_outputs=turns,
                extra_fields={"termination_reason": state["termination_reason"]},
            )
        finally:
            await self._request(session_id, "session_end")
