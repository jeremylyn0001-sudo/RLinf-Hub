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

"""Drive a Retail episode with a local Llama 3.2 Instruct checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Protocol

from .inference import ModelConfig, TokenSampler, build_sampler

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class Episode(Protocol):
    def start(self) -> dict[str, Any]: ...
    def step(self, assistant: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


@dataclass
class RolloutTurn:
    """Keep each assistant completion separate from the context used to sample it."""

    prompt_ids: list[int]
    response_ids: list[int]
    assistant: dict[str, Any]


@dataclass
class RetailRollout:
    """Return the conversation alongside the exact sampled token sequences."""

    messages: list[dict[str, Any]]
    turns: list[RolloutTurn]
    final: dict[str, Any]


class LlamaRetailChat:
    """Translate between typed Retail messages and Llama 3.2's tool template."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer

    @staticmethod
    def observation(message: dict[str, Any]) -> dict[str, Any]:
        role = message["role"]
        if role == "user":
            return {"role": role, "content": message.get("content", "")}
        if role == "tool":
            return {
                "role": role,
                "content": message.get("content", ""),
                "tool_call_id": message["id"],
            }
        if role == "assistant":
            return LlamaRetailChat.assistant_context(message)
        raise ValueError(f"Unsupported Retail message role: {role!r}")

    @staticmethod
    def assistant_context(message: dict[str, Any]) -> dict[str, Any]:
        context = {"role": "assistant", "content": message.get("content", "")}
        if calls := message.get("tool_calls"):
            # The Llama template requires one function call per assistant turn.
            if len(calls) != 1:
                raise ValueError("Llama Retail chat supports one tool call per turn")
            call = calls[0]
            context["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
            ]
        return context

    def encode(self, messages: list[dict[str, Any]], tools: list[dict]) -> list[int]:
        """Render the checkpoint's native tool-use prompt."""
        return self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tools_in_user_message=False,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
        )["input_ids"]

    def decode(self, response_ids: list[int], *, turn: int) -> dict[str, Any]:
        """Decode plain text or a Llama JSON function call into a Retail turn."""
        text = self._tokenizer.decode(
            response_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        try:
            call = json.loads(text)
        except json.JSONDecodeError:
            call = None
        if (
            isinstance(call, dict)
            and isinstance(call.get("name"), str)
            and isinstance(call.get("parameters"), dict)
        ):
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"retail-call-{turn}",
                        "name": call["name"],
                        "arguments": call["parameters"],
                    }
                ],
            }
        return {"role": "assistant", "content": text}


def run_rollout(
    episode: Episode,
    chat: LlamaRetailChat,
    sampler: TokenSampler,
    *,
    max_turns: int = 32,
    max_new_tokens: int = 256,
) -> RetailRollout:
    """Collect assistant token spans and the simulator's terminal reward."""
    try:
        if max_turns < 1 or max_new_tokens < 1:
            raise ValueError("max_turns and max_new_tokens must be positive")
        state = episode.start()
        tools = state["tools"]
        messages = [{"role": "system", "content": state["system_prompt"]}]
        messages.extend(chat.observation(msg) for msg in state["messages"])
        turns = []
        for turn in range(max_turns):
            if state["done"]:
                break
            prompt_ids = chat.encode(messages, tools)
            response_ids = sampler.sample(prompt_ids, max_new_tokens=max_new_tokens)
            if not response_ids:
                raise RuntimeError("The policy returned no generated tokens")
            assistant = chat.decode(response_ids, turn=turn)
            turns.append(RolloutTurn(prompt_ids, response_ids, assistant))
            state = episode.step(assistant)
            messages.append(chat.assistant_context(assistant))
            messages.extend(chat.observation(msg) for msg in state["messages"])
        return RetailRollout(messages=messages, turns=turns, final=state)
    finally:
        episode.close()


def main() -> None:
    """Run one task with a local checkpoint and print the resulting trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--language", choices=["en", "zh"], required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    user_model = os.environ.get("TAU2_USER_MODEL")
    if not user_model:
        parser.error("Set TAU2_USER_MODEL to the LiteLLM customer model")

    from transformers import AutoTokenizer

    from .session import RetailSession

    sampler = build_sampler(ModelConfig(args.model_path, args.tensor_parallel_size))
    chat = LlamaRetailChat(
        AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    )
    rollout = run_rollout(
        RetailSession(
            language=args.language,
            task_id=args.task_id,
            seed=args.seed,
            user_model=user_model,
            user_model_args={"timeout": 60},
        ),
        chat,
        sampler,
        max_turns=args.max_turns,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(asdict(rollout), ensure_ascii=False))


if __name__ == "__main__":
    main()
