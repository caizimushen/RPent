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

"""Exercise the RPent episode/tool contract for RoboUniverse."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from robots.rl.envs.registry import get_env_spec
from robots.rl.server import _WorkerSessionHost


def test_robouniverse_enables_vram_admission():
    minimum, opening_estimate = get_env_spec("robouniverse").default_vram_policy_gb
    assert minimum >= opening_estimate > 0


class FakeRoboUniverse:
    def __init__(self, *, robot="franka", verdict="failure", fail_verifier=False):
        self.robot = robot
        self.joints = 9 if robot == "franka" else 16
        self.q = np.zeros(self.joints)
        self.observation_step = 0
        self.verdict = verdict
        self.fail_verifier = fail_verifier
        self.grades = 0
        self.closed = False

    def get_task_language(self):
        return "Move the object to the bin."

    def get_env_meta(self):
        return {
            "case": "fixture",
            "robot": self.robot,
            "seed": 0,
            "joint_names": [f"joint{i}" for i in range(self.joints)],
            "joint_units": ["rad"] * (self.joints - 2) + ["m", "m"],
            "action_lower": [-1.0] * self.joints,
            "action_upper": [1.0] * self.joints,
        }

    def get_obs(self):
        return {
            "rgb": {
                "external": np.zeros((24, 32, 3), dtype=np.uint8),
                "wrist": np.full((24, 32, 3), 127, dtype=np.uint8),
            },
            "joint_position": self.q.copy(),
            "step": self.observation_step,
        }

    def step_joints(self, target):
        self.q = np.asarray(target, dtype=np.float64)
        self.observation_step += 1
        return self.get_obs()

    def finish(self):
        self.grades += 1
        if self.fail_verifier:
            raise RuntimeError("missing verifier evidence")
        return {"verdict": self.verdict}

    def close(self):
        self.closed = True


def _host(env, *, budget=20, sam3=None, **task_options):
    host = _WorkerSessionHost("robouniverse", None, 120.0, None, None, None)
    host._build_env = lambda *args, **kwargs: env
    host._get_sam3 = lambda: sam3
    opened = host.open(
        {
            "task": {"case": "fixture", "seed": 0, **task_options},
            "max_episode_steps": budget,
            "image_size": 16,
        }
    )
    return host, opened


def _call(host, name, **arguments):
    return host.execute({"name": name, "arguments": arguments})


def _action(joints, value=0.0):
    return {"action": "set_joint_positions", "positions": [value] * joints}


def test_rgb_segmentation_returns_pixels_without_fabricating_depth():
    mask = np.zeros((24, 32), dtype=bool)
    mask[2:12, 4:20] = True
    segmentation = SimpleNamespace(found=True, mask=mask, box=None)
    host, opened = _host(
        FakeRoboUniverse(), sam3=SimpleNamespace(segment=lambda *a, **kw: segmentation)
    )
    try:
        names = {item["function"]["name"] for item in opened["tools"]}
        assert "segment" in names and "back_project" not in names
        reply = json.loads(
            _call(host, "segment", camera="external", prompt="cup")["text"]
        )
        assert reply["box"] == [1, 2, 6, 10]
        assert (
            reply["mask_id"] and reply["geometry_unavailable"] == "RGB-only observation"
        )
        assert "world_xyz" not in reply
    finally:
        host.shutdown()


@pytest.mark.parametrize("robot,joints", [("franka", 9), ("agilex", 16)])
def test_pool_offers_public_views_and_exact_joint_actions(robot, joints):
    env = FakeRoboUniverse(robot=robot)
    host, opened = _host(env)
    try:
        tools = {tool["function"]["name"]: tool["function"] for tool in opened["tools"]}
        assert opened["finalize_on_exit"] is True
        assert set(tools) == {"view_env", "execute_actions", "finish"}
        assert "set_joint_positions" in opened["system_prompt"]
        assert "back_project" not in opened["system_prompt"]
        assert not opened["done"]
        assert opened["init_state_id"] == 0
        initial = json.loads(opened["initial_observation"])
        assert initial["coordinates"] == {"control_space": "joint_position_target"}
        assert "position_unit" not in initial
        assert opened["image_cameras"] == ["external", "wrist"]
        assert len(opened["images"]) == 2
        assert host._toolkit._primitives.latest_snapshot.cameras["external"].shape == (
            24,
            32,
        )
        assert initial["images"][0]["size"] == [12, 16]
        assert all(image.startswith(b"\x89PNG") for image in opened["images"])
        schema = tools["execute_actions"]["parameters"]
        positions = schema["$defs"]["JointPositionsAction"]["properties"]["positions"]
        assert positions["minItems"] == positions["maxItems"] == joints
        assert schema["properties"]["observe"]["enum"] == [
            "none",
            "all",
            "external",
            "wrist",
        ]
        assert "finalize" not in tools["finish"]["parameters"]["properties"]

        images = _call(host, "view_env", camera="all")
        assert [entry["camera"] for entry in json.loads(images["text"])["images"]] == [
            "external",
            "wrist",
        ]
        assert len(images["images"]) == 2
        assert json.loads(images["text"])["images"][0]["size"] == [12, 16]
        assert len(_call(host, "view_env", camera="wrist")["images"]) == 1
        assert env.observation_step == 0

        invalid = _call(
            host, "execute_actions", actions=[_action(joints, 0.1), _action(joints - 1)]
        )
        assert not invalid["done"]
        assert env.observation_step == 0
        assert env.grades == 0

        applied = _call(
            host, "execute_actions", actions=[_action(joints, 0.1)], observe="all"
        )
        assert len(applied["images"]) == 2
        assert not applied["done"]
        feedback = json.loads(applied["text"])
        assert "coordinates" not in feedback and "position_unit" not in feedback
        assert feedback["observation"]["camera"] == "all"
        assert feedback["results"][0]["env_steps_consumed"] == 1
        state = feedback["final_state"]
        assert state["joint_position"] == [0.1] * joints
        assert state["joint_units"][-2:] == ["m", "m"]
        assert env.grades == 0
    finally:
        host.close()
    assert env.closed


@pytest.mark.parametrize("verdict", ["success", "failure", "inconclusive"])
def test_finish_grades_once_without_stepping_or_marking_a_timeout(verdict):
    env = FakeRoboUniverse(verdict=verdict)
    host, _ = _host(env)
    try:
        for _ in range(2):
            result = _call(host, "finish")
            assert result["done"]
            assert result["success"] is (verdict == "success")
            assert not result["truncated"]
            assert json.loads(result["text"])["verdict"] == verdict
        assert env.grades == 1
        assert env.observation_step == 0
        _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert env.observation_step == 0
    finally:
        host.close()


@pytest.mark.parametrize("verdict", ["success", "failure"])
def test_step_budget_grades_once_and_stops_batch(verdict):
    env = FakeRoboUniverse(verdict=verdict)
    host, _ = _host(env, budget=1)
    try:
        result = _call(
            host, "execute_actions", actions=[_action(9, 0.1), _action(9, 0.2)]
        )
        assert result["done"]
        assert result["success"] is (verdict == "success")
        assert result["truncated"] is (verdict != "success")
        assert json.loads(result["text"])["executed_count"] == 1
        assert env.observation_step == 1
        _call(host, "finish")
        assert env.grades == 1
    finally:
        host.close()


def test_verifier_failure_is_infrastructure_error():
    env = FakeRoboUniverse(fail_verifier=True)
    host, _ = _host(env)
    try:
        result = _call(host, "finish")
        assert result["done"]
        assert result["infrastructure_error"] is not None
        assert not result["success"]
        _call(host, "finish")
        assert env.grades == 1
    finally:
        host.close()


@pytest.mark.parametrize("blocked", [False, True])
def test_cartesian_move_reports_measured_error_and_consumed_steps(
    monkeypatch, tmp_path, blocked
):
    from robots.rl.geometry import Coordinates
    from robots.rl.robouniverse.kinematics import RoboUniverseKinematics

    class Calibration:
        arms = ("left", "right")
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.21 + q[0], 0.0, 0.05]), np.zeros(3)

        def opening(self, q, arm):
            return 1.0

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            assert arm == "right"
            np.testing.assert_allclose(xyz_m, [0.3, 0.0, 0.05])
            waypoints = []
            for offset in (0.03, 0.06, 0.09):
                target = q.copy()
                target[0] = offset
                waypoints.append(
                    (np.array([0.21 + offset, 0.0, 0.05]), rpy_rad, target)
                )
            return waypoints

    def make_calibration(path, meta):
        assert path.name == "fixture.json"
        assert meta["robot"] == "agilex"
        return Calibration()

    monkeypatch.setattr(
        RoboUniverseKinematics, "from_config", staticmethod(make_calibration)
    )
    monkeypatch.setenv("ROBOUNIVERSE_KINEMATICS_DIR", str(tmp_path))
    (tmp_path / "fixture.json").touch()

    class NativeAgileX(FakeRoboUniverse):
        def step_joints(self, target):
            return super().step_joints(self.q if blocked else target)

    env = NativeAgileX(robot="agilex")
    host, opened = _host(env, budget=40)
    try:
        assert "move_to" in opened["system_prompt"]
        initial = json.loads(opened["initial_observation"])
        assert initial["coordinates"]["units"]["position"] == "centimetres"
        assert initial["state"]["right"]["pose"]["xyz"] == [21.0, 0.0, 5.0]
        assert "left" in initial["state"] and "arms" not in initial["state"]
        for field in (
            "joint_position",
            "joint_names",
            "joint_units",
            "action_lower",
            "action_upper",
        ):
            assert field not in initial["state"]
        command = {"action": "move_to", "arm": "right", "xyz": [30.0, 0.0, 5.0]}
        move = _call(host, "execute_actions", actions=[command, command])
        result = json.loads(move["text"])
        first = result["results"][0]
        assert first["rotation_error_rad"] == 0.0
        if blocked:
            assert result["executed_count"] == 1
            assert first["status"] == "partial"
            assert first["position_error_cm"] == pytest.approx(9.0)
            assert first["env_steps_consumed"] == env.observation_step == 25
        else:
            assert result["executed_count"] == 2
            assert first["status"] == "reached"
            assert first["position_error_cm"] == 0.0
            assert first["env_steps_consumed"] == env.observation_step == 3
            assert result["results"][1]["env_steps_consumed"] == 0
    finally:
        host.close()


def test_invalid_native_observation_fences_off_later_actions_and_scoring():
    class BrokenView(FakeRoboUniverse):
        def step_joints(self, target):
            obs = super().step_joints(target)
            obs["rgb"]["wrist"] = np.empty((0, 32, 3), dtype=np.uint8)
            return obs

    env = BrokenView(verdict="success")
    host, _ = _host(env)
    try:
        failed = _call(host, "execute_actions", actions=[_action(9, 0.1)])
        assert failed["done"] and failed["infrastructure_error"] is not None
        _call(host, "execute_actions", actions=[_action(9, 0.2)])
        assert env.observation_step == 1
        finished = _call(host, "finish")
        assert finished["done"] and not finished["success"]
        assert env.grades == 0
    finally:
        host.close()


@pytest.mark.parametrize("same_case", [False, True])
def test_pool_reuses_or_evicts_retained_vram_at_admission(same_case):
    import asyncio

    from robots.rl.server import SimPoolManager, _WorkerHandle

    async def scenario():
        free = {1: 1024.0}
        pool = SimPoolManager(
            environment="robouniverse",
            gpus=[1],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            vram_provider=lambda: free.copy(),
            open_vram_wait_timeout_s=0.0,
        )
        worker = _WorkerHandle(0, 1, SimpleNamespace(poll=lambda: None), None, None)
        worker.retained_case = "cached"
        evictions = []

        async def request(payload):
            evictions.append(payload["op"])
            free[1] = 12288.0
            return {"evicted": True}

        worker.rpc = request
        pool._idle.put_nowait(worker)
        try:
            chosen, reservation = await pool._acquire_idle_worker(
                preferred_case="cached" if same_case else "new"
            )
            assert chosen is worker
            assert (reservation is None) == same_case
            assert evictions == ([] if same_case else ["evict_idle"])
        finally:
            await pool.shutdown()

    asyncio.run(scenario())


def test_healthy_robo_pool_worker_finalizes_before_recycling():
    import asyncio
    from types import SimpleNamespace

    from robots.rl.server import SimPoolManager, _WorkerHandle

    async def scenario():
        pool = SimPoolManager(
            environment="robouniverse",
            gpus=[],
            num_workers=1,
            sim_python="python",
            sam3_endpoint=None,
            max_episodes_per_worker=1,
        )
        worker = _WorkerHandle(0, None, SimpleNamespace(poll=lambda: None), None, None)
        events = []

        async def request(data):
            events.append(data["op"])
            return {"closed": True}

        async def replace(handle):
            assert handle is worker
            events.append("replace")

        worker.rpc = request
        pool._replace_worker = replace
        pool._sessions["case"] = worker
        try:
            assert (await pool.close_session("case"))["recycled"]
            await asyncio.sleep(0)
            assert events == ["close", "replace"]
        finally:
            await pool.shutdown()

    asyncio.run(scenario())


def test_hard_worker_cleanup_removes_only_owned_scratch(tmp_path):
    from types import SimpleNamespace

    from robots.rl.server import _WorkerHandle

    scratch = tmp_path / "worker-0"
    scratch.mkdir()
    (scratch / "evidence").write_text("private")
    keep = tmp_path / "worker-1"
    keep.mkdir()
    done = SimpleNamespace(poll=lambda: 1)
    worker = _WorkerHandle(0, None, done, None, None, scratch_dir=scratch)
    worker.kill()
    assert not scratch.exists()
    assert keep.is_dir()


def test_cartesian_gripper_holds_other_joints_at_the_native_limit(monkeypatch):
    from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
    from robots.rl.geometry import Coordinates

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.zeros(3), np.zeros(3)

        def opening(self, q, arm):
            return float(q[-2])

        def gripper(self, q, arm, opening):
            target = q.copy()
            target[-2] = opening
            return target

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )
    env = FakeRoboUniverse()
    env.q[-1] = 1.0000001
    host, _ = _host(env)
    try:
        gripped = _call(
            host, "execute_actions", actions=[{"action": "set_gripper", "opening": 0.5}]
        )
        assert gripped["infrastructure_error"] is None
        action = json.loads(gripped["text"])["results"][0]
        assert action["opening_error"] == 0.0
        assert action["env_steps_consumed"] == env.observation_step == 1
        assert env.q[-1] == 1.0
    finally:
        host.close()


def test_native_session_closes_even_if_artifact_finalization_fails():
    env = FakeRoboUniverse()
    host, _ = _host(env)

    def close_artifacts():
        raise OSError("artifact write failure")

    host._toolkit.close = close_artifacts
    with pytest.raises(OSError, match="artifact write failure"):
        host.close()
    assert env.closed


def test_evaluator_can_grade_once_independently_of_finish_confirmation():
    env = FakeRoboUniverse(verdict="success")
    host, _ = _host(env, confirm_finish=True)
    try:
        invalid = _call(host, "finish", finalize=True)
        assert not invalid["done"] and env.grades == 0
        first = _call(host, "finish")
        assert not first["done"] and len(first["images"]) == 1
        assert json.loads(first["text"])["status"] == "confirmation_required"
        for _ in range(2):
            forced = host.execute({"name": "finish", "arguments": {}, "finalize": True})
            assert forced["done"] and forced["success"] and not forced["truncated"]
            fields = json.loads(forced["text"])
            assert fields["verdict"] == "success" and fields["env_steps"] == 0
            assert env.grades == 1
    finally:
        host.close()


def test_grasp_settles_then_continues_to_the_next_batch_action(monkeypatch):
    from robots.rl.envs.robouniverse import RoboUniverseRLPrimitives
    from robots.rl.geometry import Coordinates

    class Calibration:
        arms = ("arm",)
        frame = Coordinates(np.zeros(3), np.eye(3))

        def pose(self, q, arm):
            return np.array([0.012349, -0.002344, 0.12 + q[0]]), np.array(
                [0.12349, 0, 0]
            )

        def opening(self, q, arm):
            return float(q[-2])

        def gripper(self, q, arm, opening):
            target = q.copy()
            target[-2] = opening
            return target

        def waypoints(self, q, arm, xyz_m, rpy_rad):
            target = q.copy()
            target[0] = xyz_m[2] - 0.12
            return [(xyz_m, rpy_rad, target)]

    monkeypatch.setattr(
        RoboUniverseRLPrimitives,
        "_load_calibration",
        staticmethod(lambda _meta, _joints: Calibration()),
    )

    class Contact(FakeRoboUniverse):
        def step_joints(self, target):
            target = np.asarray(target).copy()
            target[-2] = max(target[-2], 0.34)
            return super().step_joints(target)

    env = Contact()
    env.q[-2] = 0.81234
    host, opened = _host(env)
    try:
        state = json.loads(opened["initial_observation"])["state"]
        assert state["pose"]["xyz"] == [1.23, -0.23, 12.0]
        assert state["pose"]["orientation_rpy"] == [0.123, 0.0, 0.0]
        assert state["opening"] == 0.812
        assert "joint_position" not in state
        reply = _call(
            host,
            "execute_actions",
            actions=[
                {"action": "set_gripper", "opening": 0.0},
                {"action": "move_to", "xyz": [1.23, -0.23, 15.0]},
            ],
        )
        assert reply["infrastructure_error"] is None
        data = json.loads(reply["text"])
        assert data["stop_reason"] is None and data["executed_count"] == 2
        grasp, lift = data["results"]
        assert grasp["status"] == "partial" and grasp["reason"] == "opening_differs"
        assert grasp["env_steps_consumed"] == 5 and grasp["opening"] == 0.34
        assert (
            lift["status"] == "reached"
            and data["final_state"]["pose"]["xyz"][2] == 15.0
        )
    finally:
        host.shutdown()
