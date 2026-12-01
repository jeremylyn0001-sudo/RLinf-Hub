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

"""Load and sample a local Retail policy independently of the session."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ModelConfig:
    """Specify a checkpoint and its tensor-parallel width."""

    model_path: str
    tensor_parallel_size: int = 1


class TokenSampler(Protocol):
    def sample(self, prompt_ids: list[int], *, max_new_tokens: int) -> list[int]:
        """Return the newly generated token IDs for a prompt."""
        ...


class SingleGPUSampler:
    """Run greedy inference with all checkpoint weights on one visible GPU."""

    def __init__(self, model_path: str) -> None:
        from transformers import AutoModelForCausalLM

        self._model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, device_map={"": "cuda"}
        ).eval()

    def sample(self, prompt_ids: list[int], *, max_new_tokens: int) -> list[int]:
        import torch

        if not prompt_ids or max_new_tokens < 1:
            raise ValueError(
                "Sampling requires a nonempty prompt and a positive token budget"
            )
        context_limit = self._model.config.max_position_embeddings
        if len(prompt_ids) + max_new_tokens > context_limit:
            raise ValueError(
                f"Prompt and response budget exceed model context ({context_limit} tokens)"
            )
        with torch.inference_mode():
            inputs = torch.tensor([prompt_ids], device=self._model.device)
            output = self._model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        return output[0, len(prompt_ids) :].tolist()


def build_sampler(config: ModelConfig) -> TokenSampler:
    """Select a sampler using the model configuration before loading weights."""
    if config.tensor_parallel_size < 1:
        raise ValueError("tensor_parallel_size must be positive")
    if config.tensor_parallel_size > 1:
        raise NotImplementedError("Multi-GPU Retail sampling is not implemented")
    return SingleGPUSampler(config.model_path)
