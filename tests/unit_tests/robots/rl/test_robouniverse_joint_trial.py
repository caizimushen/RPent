# Copyright 2026 The RPent Authors.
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

"""Check the single-tick and bounded tracking protocols on a measured joint backend."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from tests.unit_tests.robots.rl.test_robouniverse_episode import (
    FakeRoboUniverse,
    _call,
    _host,
)


class DampedRobot(FakeRoboUniverse):
    def __init__(self, *, response=0.5, **kwargs):
        super().__init__(**kwargs)
        self.response = response

    def step_joints(self, target):
        return super().step_joints(self.q + self.response * (target - self.q))

    def get_obs(self):
        obs = super().get_obs()
        obs["rgb"]["external"].fill(self.observation_step)
        return obs


def _execute(host, *vectors):
    actions = [{"action": "set_joint_positions", "positions": v} for v in vectors]
    return _call(host, "execute_actions", actions=actions, observe="none")


@pytest.mark.parametrize(
    "ticks,expected_steps,status", [(1, 1, "applied"), (4, 3, "reached")]
)
def test_single_tick_and_tracking_use_measured_readback(ticks, expected_steps, status):
    env = DampedRobot()
    host, _ = _host(env, joint_target_ticks=ticks)
    try:
        target = [0.2] + [0.0] * 6 + [0.015, 0.0]
        result = json.loads(_execute(host, target)["text"])
        item = result["results"][0]
        assert item["status"] == status
        assert item["env_steps_consumed"] == env.observation_step == expected_steps
        assert env.grades == 0
        if ticks == 4:
            error = item["largest_residual"]
            assert (error["joint"], error["unit"]) == ("joint7", "m")
            assert error["tolerance"] == 0.002
            assert error["absolute_error"] == pytest.approx(0.001875)
            assert error["measured"] == pytest.approx(env.q[7])
            assert error["target"] == 0.015
    finally:
        host.close()


def test_joint_tracking_stops_batch_at_unmet_target_with_mixed_units():
    env = DampedRobot(response=0.0)
    host, _ = _host(env, joint_target_ticks=4)
    try:
        target = [0.31] + [0.0] * 6 + [0.02, 0.0]
        result = json.loads(_execute(host, target, [0.0] * 9)["text"])
        assert result["executed_count"] == 1
        assert result["stop_reason"] == "target_unreached"
        item = result["results"][0]
        assert item["status"] == "partial"
        assert item["env_steps_consumed"] == env.observation_step == 4
        assert item["largest_residual"] == {
            "joint": "joint7",
            "unit": "m",
            "absolute_error": 0.02,
            "measured": 0.0,
            "target": 0.02,
            "tolerance": 0.002,
        }
        assert env.grades == 0
    finally:
        host.close()


@pytest.mark.parametrize("route", ["physical_budget", "request_limit"])
def test_evaluator_and_physical_caps_bypass_finish_confirmation(route):
    env = DampedRobot(response=0.0)
    host, _ = _host(env, budget=2, joint_target_ticks=4, confirm_finish=True)
    try:
        if route == "physical_budget":
            result = _execute(host, [0.3] * 9, [0.4] * 9)
            item = json.loads(result["text"])["results"][0]
            assert item["env_steps_consumed"] == env.observation_step == 2
            assert result["truncated"]
        else:
            result = host.execute({"name": "finish", "arguments": {}, "finalize": True})
            assert env.observation_step == 0
        assert result["done"]
        assert env.grades == 1
        assert _call(host, "finish")["done"] and env.grades == 1
    finally:
        host.close()


def test_confirmation_presents_current_overview_once_and_allows_more_motion():
    env = DampedRobot(verdict="success")
    host, _ = _host(env, joint_target_ticks=4, confirm_finish=True)
    try:
        _execute(host, [0.0] * 9)
        result = _call(host, "finish")
        confirmation = json.loads(result["text"])
        assert not result["done"] and env.grades == 0
        assert confirmation["status"] == "confirmation_required"
        assert confirmation["native_step"] == env.observation_step == 1
        assert confirmation["camera"] == "external"
        assert len(result["images"]) == 1
        assert np.asarray(Image.open(io.BytesIO(result["images"][0])))[0, 0, 0] == 1
        _execute(host, [0.0] * 9)
        assert env.observation_step == 2
        assert _call(host, "finish")["success"]
        assert _call(host, "finish")["success"]
        assert env.grades == 1
    finally:
        host.close()
