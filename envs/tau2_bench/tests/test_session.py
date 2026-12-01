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

"""Test real Retail database changes with offline model-provider fixtures."""

import ast
import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import AssistantMessage
from tau2.evaluator import evaluator_nl_assertions
from tau2.user import user_simulator
from tau2_retail.rollout import LlamaRetailChat, run_rollout
from tau2_retail.session import RetailSession


@pytest.fixture
def offline_providers(monkeypatch):
    def customer(*, messages, **kwargs):
        if any(message.content == "finished" for message in messages):
            return AssistantMessage.text(user_simulator.STOP)
        return AssistantMessage.text("Please help with my order.")

    def judge(*, messages, **kwargs):
        outcomes = ast.literal_eval(
            messages[-1].content.split("expectedOutcomes:", 1)[1].strip()
        )
        return AssistantMessage.text(
            json.dumps(
                {
                    "results": [
                        {
                            "expectedOutcome": outcome,
                            "reasoning": "Offline judge fixture",
                            "metExpectation": True,
                        }
                        for outcome in outcomes
                    ]
                }
            )
        )

    monkeypatch.setattr(user_simulator, "generate", customer)
    monkeypatch.setattr(evaluator_nl_assertions, "generate", judge)


@pytest.mark.parametrize(
    ("language", "task_id"), [("en", "34"), ("zh", "66_zh_identity")]
)
def test_stateful_retail_rewards(language, task_id, offline_providers):
    def open_session():
        return RetailSession(
            language=language, task_id=task_id, seed=42, user_model="openai/test"
        )

    success = open_session()
    failure = open_session()
    try:
        start = success.start()
        assert not start["done"] and start["reward"] is None
        assert start["system_prompt"] and start["tools"]
        assert start["messages"][-1]["role"] == "user"
        assert (
            success._orch.environment.tools.db is not failure._orch.environment.tools.db
        )
        changed = 0
        for action in success._orch.task.evaluation_criteria.actions:
            assert action.requestor == "assistant"
            response = success.step(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": action.action_id,
                            "name": action.name,
                            "arguments": action.arguments,
                        }
                    ],
                }
            )
            assert not response["done"] and response["reward"] is None
            assert len(response["messages"]) == 1
            tool = response["messages"][0]
            assert tool["role"] == "tool" and tool["id"] == action.action_id
            changed += not tool["error"] and action.name in {
                "cancel_pending_order",
                "modify_pending_order_address",
            }
        assert changed > 0
        wrong = failure.step(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "invalid-order",
                        "name": "get_order_details",
                        "arguments": {"order_id": "not-an-order"},
                    }
                ],
            }
        )
        assert wrong["messages"][0]["error"] and not wrong["done"]
        for session, expected in ((success, 1.0), (failure, 0.0)):
            final = session.step({"role": "assistant", "content": "finished"})
            assert final["done"] and final["termination_reason"] == "user_stop"
            assert final["messages"][-1]["role"] == "user"
            assert final["reward"] == expected
            with pytest.raises(ValueError, match="no longer"):
                session.step({"role": "assistant", "content": "again"})
    finally:
        success.close()
        failure.close()


@pytest.mark.parametrize(
    ("language", "task_id"), [("en", "34"), ("zh", "66_zh_identity")]
)
def test_policy_rollout_keeps_tool_results_in_prompt(
    language, task_id, offline_providers
):
    session = RetailSession(
        language=language, task_id=task_id, seed=42, user_model="openai/test"
    )
    actions = session._orch.task.evaluation_criteria.actions
    inputs = []
    completions = [
        json.dumps({"name": a.name, "parameters": a.arguments}) for a in actions
    ]
    completions.append("finished")

    def encode(messages, **kwargs):
        assert kwargs["tools"] and kwargs["add_generation_prompt"]
        inputs.append([dict(message) for message in messages])
        return {"input_ids": [101, len(inputs)]}

    def sample(prompt_ids, *, max_new_tokens):
        assert max_new_tokens == 256
        return [prompt_ids[1] - 1, 102]

    tokenizer = SimpleNamespace(
        apply_chat_template=encode,
        decode=lambda ids, **kwargs: completions[ids[0]],
    )
    rollout = run_rollout(
        session, LlamaRetailChat(tokenizer), SimpleNamespace(sample=sample)
    )
    assert rollout.final["done"] and rollout.final["reward"] == 1.0
    assert rollout.messages[-2]["content"] == "finished"
    assert rollout.messages[-1]["role"] == "user"
    assert inputs[0][-1]["role"] == "user"
    assert inputs[1][-1]["role"] == "tool" and inputs[1][-1]["content"]
    assert (
        inputs[1][-1]["tool_call_id"]
        == rollout.turns[0].assistant["tool_calls"][0]["id"]
    )
    for index, turn in enumerate(rollout.turns):
        assert turn.prompt_ids == [101, index + 1]
        assert turn.response_ids == [index, 102]
    assert session._closed
