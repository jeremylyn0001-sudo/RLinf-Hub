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

"""Drive the pinned upstream text orchestrator from externally generated turns."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import AssistantMessage, Message
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import TextRunConfig
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.multilingual.runtime import language_environment_kwargs, load_run_language
from tau2.orchestrator.orchestrator import Role
from tau2.runner.build import build_text_orchestrator
from tau2.utils.utils import get_now


class _ExternalAssistant(HalfDuplexAgent[None]):
    """Supply one externally generated message when the orchestrator asks for it."""

    pending: AssistantMessage | None = None

    def get_init_state(self, message_history: list[Message] | None = None) -> None:
        return None

    def set_seed(self, seed: int) -> None:
        # The rollout backend owns assistant sampling and its seed.
        pass

    def generate_next_message(
        self, message: Message, state: None
    ) -> tuple[AssistantMessage, None]:
        if self.pending is None:
            raise RuntimeError("Retail assistant turn was not provided")
        response, self.pending = self.pending, None
        return response, None


class RetailSession:
    """Keep an isolated upstream text episode, including its simulator and tools."""

    def __init__(
        self,
        *,
        language: str,
        task_id: str,
        seed: int,
        user_model: str,
        user_model_args: dict[str, Any] | None = None,
        max_steps: int = 100,
        communicate_scoring: CommunicateScoring | None = None,
    ) -> None:
        if language not in {"en", "zh"}:
            raise ValueError(f"Expected Retail language en or zh, got {language!r}")
        config = TextRunConfig(
            domain="retail",
            language=language,
            task_ids=[task_id],
            seed=seed,
            llm_user=user_model,
            llm_args_user=user_model_args or {},
            max_steps=max_steps,
            communicate_scoring=communicate_scoring or CommunicateScoring(),
        )
        loaded = load_run_language(config)
        task = loaded.task_index[task_id]
        self._env_kwargs = language_environment_kwargs(loaded)
        orch = build_text_orchestrator(config, task, seed=seed)
        self._orch = orch
        self.system_prompt = orch.agent.system_prompt
        self.tools = [tool.openai_schema for tool in orch.agent.tools]
        self._assistant = _ExternalAssistant(orch.agent.tools, orch.agent.domain_policy)
        orch.agent = self._assistant
        self._closed = False
        self._result: dict[str, Any] | None = None
        # The pinned orchestrator exposes step(), but run() owns these hooks.
        orch._run_start_time = get_now()
        orch._run_start_perf = perf_counter()
        try:
            orch.initialize()
            self._advance()
        except BaseException:
            self.close()
            raise

    def _advance(self) -> None:
        while not self._orch.done and self._orch.to_role != Role.AGENT:
            self._orch.step()
            self._orch._check_termination()

    def _reply(self, start: int) -> dict[str, Any]:
        if self._orch.done and self._result is None:
            simulation = self._orch._finalize()
            self._closed = True  # Upstream finalization already stopped participants.
            context = self._orch.call_context
            reward = evaluate_simulation(
                simulation=simulation,
                task=self._orch.task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=False,
                domain="retail",
                env_kwargs=self._env_kwargs,
                communicate_scoring=context.communicate_scoring,
                customer_language=context.language.provider_language,
            )
            self._result = {
                "reward": reward.reward,
                "reward_info": reward.model_dump(mode="json"),
                "termination_reason": simulation.termination_reason.value,
            }
        messages = self._orch.get_trajectory()[start:]
        return {
            "messages": [
                message.model_dump(mode="json", exclude_none=True)
                for message in messages
            ],
            "done": self._orch.done,
            "reward": None,
            **(self._result or {}),
        }

    def start(self) -> dict[str, Any]:
        """Return the policy, tool definitions, and initial observations."""
        return {
            "system_prompt": self.system_prompt,
            "tools": self.tools,
            **self._reply(0),
        }

    def step(self, assistant: dict[str, Any]) -> dict[str, Any]:
        """Apply a typed assistant turn and advance tools or user to the next turn."""
        if self._closed or self._orch.done:
            raise ValueError("Retail episode is no longer accepting assistant turns")
        message = AssistantMessage.model_validate(assistant)
        if (
            message.is_audio
            or message.has_audio_content()
            or any(call.requestor != "assistant" for call in message.tool_calls or [])
        ):
            raise ValueError(
                "Retail only accepts text assistant turns and assistant tool calls"
            )
        message.timestamp = get_now()
        start = len(self._orch.trajectory) + 1
        self._assistant.pending = message
        self._orch.step()
        self._orch._check_termination()
        self._advance()
        return self._reply(start)

    def close(self) -> None:
        """Release resources without awarding a reward for an abandoned episode."""
        if not self._closed:
            self._closed = True
            self._orch._cleanup()
