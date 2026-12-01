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
    [("000247_rotate_twist", 9), ("agx8000__ep_0141f9b64562e6cdbfae", 16)],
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
        opened = host.open(
            {
                "task": {"case": case, "seed": 0},
                "max_episode_steps": 64,
                "image_size": 640,
                "record_artifacts": True,
                "output_dir": str(tmp_path),
            }
        )
        print(f"{case}: opened in {time.monotonic() - started:.1f} s", flush=True)
        initial = json.loads(opened["initial_observation"])
        state = initial["state"]
        assert len(state["joint_position"]) == joint_count
        assert state["env_steps"] == 0
        assert opened["init_state_id"] == 0
        assert opened["finalize_on_exit"] is True
        views = execute("view_env", camera="all")
        assert len(views["images"]) == 2
        for data in views["images"]:
            with Image.open(io.BytesIO(data)) as image:
                assert image.size == (640, 480)
                assert np.asarray(image.convert("RGB")).std() > 1

        if initial.get("position_unit") == "cm":
            arms = state.get("arms")
            arm = "left" if arms else None
            measured = (arms[arm] if arm else state)["pose"]["xyz"]
            target = [measured[0], measured[1], measured[2] + 1.2]
            action = {"action": "move_to", "xyz": target}
            if arm:
                action["arm"] = arm
        else:
            target = np.clip(
                state["joint_position"], state["action_lower"], state["action_upper"]
            ).tolist()
            action = {"action": "set_joint_positions", "positions": target}
        step = execute("execute_actions", actions=[action])
        assert not step["done"] and step["infrastructure_error"] is None
        feedback = json.loads(step["text"])
        final = feedback["final_state"]
        assert final["env_steps"] >= 1
        if action["action"] == "move_to":
            assert feedback["results"][0]["status"] == "reached"
            actual = (final["arms"][arm] if arm else final)["pose"]["xyz"]
            assert abs(actual[2] - target[2]) <= 0.5
        else:
            assert final["env_steps"] == 1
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
    finally:
        host.close()
