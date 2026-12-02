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

"""Opt-in official native cases through RPent's RoboUniverse session host."""

import io
import json
import os
import time

import numpy as np
import pytest
from PIL import Image

from robots.rl.server import _WorkerSessionHost

pytestmark = pytest.mark.skipif(
    os.environ.get("RPENT_RUN_ROBOUNIVERSE_INTEGRATION") != "1",
    reason="requires the pinned RoboUniverse archives, upstream checkout and Isaac Sim 5.1",
)


@pytest.mark.timeout(420)
@pytest.mark.parametrize(
    "case,joint_count",
    [
        ("000247_rotate_twist", 9),
        ("000350_drawer_slide", 9),
        ("agx8000__ep_0141f9b64562e6cdbfae", 16),
    ],
)
def test_robouniverse_native_episode(case, joint_count, tmp_path):
    gpu = int(os.environ.get("ROBOUNIVERSE_E2E_GPU", "0"))
    host = _WorkerSessionHost(
        "robouniverse", None, 120.0, os.environ["ROBOUNIVERSE_DATA_ROOT"], None, gpu
    )

    def execute(name, **arguments):
        return host.execute({"name": name, "arguments": arguments})

    try:
        started = time.monotonic()
        request = {
            "task": {
                "case": case,
                "seed": 0,
                "control_space": "cartesian",
                "reuse_runtime": True,
            },
            "max_episode_steps": 64,
            "image_size": 640,
            "record_artifacts": False,
            "output_dir": str(tmp_path),
        }
        opened = host.open(request)
        process = host._env._process
        meta = host._env.get_env_meta()
        if case == "000350_drawer_slide":
            from robots.rl.robouniverse.kinematics import RoboUniverseKinematics

            live_only = {**meta, "archive_sha256": None}
            joints = host._env.get_obs()["joint_position"]
            assert RoboUniverseKinematics.from_default(live_only, joints) is not None
            print("Verified the Panda URDF against the live USD tip frame.")
        print(f"{case}: opened in {time.monotonic() - started:.1f} s", flush=True)
        initial = json.loads(opened["initial_observation"])
        state = initial["state"]
        initial_joints = host._env.get_obs()["joint_position"].copy()
        assert len(initial_joints) == joint_count
        for field in (
            "arms",
            "joint_position",
            "joint_names",
            "joint_units",
            "action_lower",
            "action_upper",
        ):
            assert field not in state
        assert state["env_steps"] == 0
        assert opened["init_state_id"] == 0
        assert opened["finalize_on_exit"] is True
        assert initial["position_unit"] == "cm"
        views = execute("view_env", camera="all")
        assert len(views["images"]) == 2
        for data in views["images"]:
            with Image.open(io.BytesIO(data)) as image:
                assert image.size == (640, 480)
                assert np.asarray(image.convert("RGB")).std() > 1

        if case == "000350_drawer_slide":
            # The drawer reference starts with the gripper closing around its handle.
            action = {"action": "set_gripper", "opening": 0.3}
        else:
            arm = "left" if "left" in state else None
            measured = (state[arm] if arm else state)["pose"]["xyz"]
            target = [measured[0], measured[1], measured[2] + 1.2]
            action = {"action": "move_to", "xyz": target}
            if arm:
                action["arm"] = arm
        step = execute("execute_actions", actions=[action])
        assert not step["done"] and step["infrastructure_error"] is None
        feedback = json.loads(step["text"])
        final = feedback["final_state"]
        assert final["env_steps"] >= 1
        assert feedback["results"][0]["status"] == "reached", feedback
        if action["action"] == "move_to":
            actual = (final[arm] if arm else final)["pose"]["xyz"]
            assert abs(actual[2] - target[2]) <= 0.5
        else:
            assert abs(final["opening"] - action["opening"]) <= 0.051
        print(
            f"{case}: {action['action']} advanced to step {final['env_steps']}",
            flush=True,
        )
        finish = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert finish["done"] and finish["infrastructure_error"] is None
        result = json.loads(finish["text"])
        assert result["verdict"] in {"success", "failure", "inconclusive"}
        assert finish["success"] == (result["verdict"] == "success")
        assert not finish["truncated"]
        print(f"{case}: RGB pair, {joint_count} targets, official {result['verdict']}")
        assert host.close()["retained_case"] == case
        restart = time.monotonic()
        warm = host.open(request)
        assert host._env._process is process
        warm_state = json.loads(warm["initial_observation"])["state"]
        assert not warm["done"] and warm_state["env_steps"] == 0
        np.testing.assert_allclose(
            host._env.get_obs()["joint_position"], initial_joints, atol=0.003
        )
        print(f"{case}: same-process reset in {time.monotonic() - restart:.2f} s")
        second = host.execute({"name": "finish", "arguments": {}, "finalize": True})
        assert second["done"] and json.loads(second["text"])["env_steps"] == 0
    finally:
        host.shutdown()
