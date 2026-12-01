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

"""Check Retail training inputs and the RLinf multi-turn loss-mask boundary."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from rlinf.data.datasets.reasoning import collate_fn
from rlinf.data.schema.reasoning_requests import build_rollout_requests_from_batch
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from tau2_retail.train import build_train_dataset, validate_recipe


@pytest.fixture
def cfg():
    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(configs)):
        return compose(config_name="retail_train")


def test_training_tasks_reach_the_rlinf_rollout_request(cfg):
    validate_recipe(cfg)
    dataset = build_train_dataset(cfg)
    (request,) = build_rollout_requests_from_batch(
        collate_fn(dataset), group_size=cfg.algorithm.group_size, split_size=1
    )
    assert request.n == 4
    assert request.input_ids == [[], []]
    assert [json.loads(answer) for answer in request.answers] == [
        {"language": "en", "task_id": "34", "seed": 42},
        {"language": "zh", "task_id": "66_zh_identity", "seed": 42},
    ]


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("group_size", 1, "group_size"),
        ("advantage_mode", "turn", "trajectory GRPO"),
        ("recompute_logprobs", False, "old policy logprobs"),
    ],
)
def test_invalid_training_options_fail_before_launch(cfg, key, value, error):
    cfg.algorithm[key] = value
    with pytest.raises(ValueError, match=error):
        validate_recipe(cfg)


def test_unknown_task_fails_before_launch(cfg):
    cfg.data.train_tasks.en = ["no-such-task"]
    with pytest.raises(ValueError, match="en/no-such-task"):
        build_train_dataset(cfg)


def test_actor_mask_excludes_tool_output_and_previous_turn():
    # The previous action (20), tool result (30), and customer message (31)
    # are all context in row two, even though token 20 was an action in row one.
    rollout = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        input_ids=[[10, 20], [10, 20, 30, 31, 21], [10, 22]],
        prompt_lengths=[1, 4, 1],
        response_lengths=[1, 1, 1],
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
    )
    batch = rollout.to_actor_batch()
    assert [row.tolist() for row in batch["response_mask"]] == [
        [False, True],
        [False, False, False, False, True],
        [False, True],
    ]
    assert batch["rewards"].tolist() == [1.0, 1.0, 0.0]
    assert rollout.group_metadata().rewards == [1.0, 0.0]
