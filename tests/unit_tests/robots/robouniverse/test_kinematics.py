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

"""Contracts for the optional RoboUniverse Cartesian controller."""

import json

import numpy as np
import pytest

from robots.rl.robouniverse.kinematics import RoboUniverseKinematics


def _fixture(tmp_path, robot="agilex"):
    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0", "0 0 1")
    origins = ("0 0 .3", "0 0 0", ".26 0 0", ".22 0 0", ".08 0 0", ".08 0 0", ".04 0 0")
    count = 7 if robot == "franka" else 6
    links = "\n".join(f'<link name="link{i}"/>' for i in range(count + 1))
    chain = "\n".join(
        f'''<joint name="j{i}" type="revolute"><parent link="link{i}"/>
        <child link="link{i + 1}"/><origin xyz="{origins[i]}"/><axis xyz="{axis}"/>
        </joint>'''
        for i, axis in enumerate(axes[:count])
    )
    urdf = tmp_path / "model.urdf"
    urdf.write_text(f'<robot name="fixture">{links}{chain}</robot>')
    arms = {}
    names, units, lower, upper = [], [], [], []
    for i, arm in enumerate(("arm",) if robot == "franka" else ("left", "right")):
        joints = [f"{arm}_{j}" for j in range(count + 2)]
        closed = [0.0, 0.0]
        open_target = [0.04, 0.04] if robot == "franka" else [0.05, -0.05]
        arms[arm] = {
            "urdf": urdf.name,
            "base_link": "link0",
            "tip_link": f"link{count}",
            "mount_xyz_m": [0, 0, 0]
            if robot == "franka"
            else [-0.25 + 0.5 * i, 0, 0.3 + 0.2 * i],
            "mount_quat_wxyz": [1, 0, 0, 0]
            if robot == "franka"
            else [2**-0.5, 0, 0, -(2**-0.5)],
            "tcp_xyz_m": [0.05, 0, 0],
            "tcp_quat_wxyz": [1, 0, 0, 0],
            "joint_names": joints[:count],
            "gripper": {
                "joint_names": joints[count:],
                "closed": closed,
                "open": open_target,
            },
        }
        names.extend(joints)
        units.extend(["rad"] * count + ["m", "m"])
        lower.extend([-2.5] * count + [min(0.0, value) for value in open_target])
        upper.extend([2.5] * count + [max(0.0, value) for value in open_target])
    cfg = {"case": "caseA", "arms": arms}
    path = tmp_path / "caseA.json"
    path.write_text(json.dumps(cfg))
    meta = {
        "case": "caseA",
        "robot": robot,
        "joint_names": names,
        "joint_units": units,
        "action_lower": lower,
        "action_upper": upper,
    }
    return path, cfg, meta


def test_franka_solves_pose_and_preserves_measured_finger_positions(tmp_path):
    path, _, meta = _fixture(tmp_path, "franka")
    model = RoboUniverseKinematics.from_config(path, meta)
    assert model.arms == ("arm",)
    current = np.array([0.2, -0.5, 0.6, 0.2, 0.35, -0.2, 0.2, 0.011, 0.013])
    known = current + [0.08, 0.11, -0.05, 0.03, 0.1, -0.1, -0.09, 0, 0]
    xyz, rpy = model.pose(known)
    target = model.move(current, None, xyz, rpy)
    new_xyz, new_rpy = model.pose(target)
    np.testing.assert_allclose(new_xyz, xyz, atol=0.002)
    np.testing.assert_allclose(new_rpy, rpy, atol=0.02)
    np.testing.assert_array_equal(target[-2:], current[-2:])


def test_agilex_shares_mount_midpoint_and_preserves_other_arm(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    assert model.arms == ("left", "right")
    np.testing.assert_allclose(model.frame.origin, [0, 0, 0.4])
    current = np.zeros(16)
    np.testing.assert_allclose(model.pose(current, "left")[0], [0.69, -0.25, 0.2])
    np.testing.assert_allclose(model.pose(current, "right")[0], [0.69, 0.25, 0.4])
    current[:6] = [0.2, -0.5, 0.6, 0.2, 0.35, -0.2]
    known = current.copy()
    known[1:3] += [0.11, -0.05]
    xyz, rpy = model.pose(known, "left")
    target = model.move(current, "left", xyz, rpy)
    np.testing.assert_allclose(model.pose(target, "left")[0], xyz, atol=0.002)
    np.testing.assert_array_equal(target[6:], current[6:])
    opened = model.gripper(target, "right", 0.25)
    np.testing.assert_array_equal(opened[:14], target[:14])
    np.testing.assert_allclose(opened[14:], [0.0125, -0.0125])
    assert model.opening(opened, "right") == pytest.approx(0.25)


def test_calibration_cannot_apply_to_different_case(tmp_path):
    path, _, meta = _fixture(tmp_path)
    meta["case"] = "caseB"
    with pytest.raises(ValueError, match="case"):
        RoboUniverseKinematics.from_config(path, meta)


def test_native_joint_units_must_match_calibrated_joint_types(tmp_path):
    path, _, meta = _fixture(tmp_path, "franka")
    meta["joint_units"][2] = "m"
    with pytest.raises(ValueError, match="unit"):
        RoboUniverseKinematics.from_config(path, meta)


def test_unreachable_pose_raises_without_returning_partial_joint_target(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.zeros(16)
    with pytest.raises(ValueError, match="unreachable"):
        model.move(current, "right", [3.0, 1.0, 1.0])


def test_position_within_execution_tolerance_is_accepted_at_workspace_limit(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    goal_xyz = np.array([0.6935, 0.25, 0.4])
    target = model.move(np.zeros(16), "right", goal_xyz, [0.0, 0.0, 0.0])
    xyz, _ = model.pose(target, "right")
    assert np.linalg.norm(xyz - goal_xyz) <= 0.005


def test_reachable_pose_recovers_from_a_local_minimum(tmp_path):
    path, _, meta = _fixture(tmp_path)
    model = RoboUniverseKinematics.from_config(path, meta)
    current = np.r_[np.zeros(8), [-2.0, 1.0, -1.0, 1.0, -1.0, -2.0, 0.02, -0.02]]
    known = current.copy()
    known[8:14] = [0.2, -0.5, 0.6, 0.2, 0.35, -0.2]
    xyz, rpy = model.pose(known, "right")

    target = model.move(current, "right", xyz, rpy)
    actual_xyz, actual_rpy = model.pose(target, "right")
    assert np.linalg.norm(actual_xyz - xyz) <= 0.005
    assert np.linalg.norm(actual_rpy - rpy) <= 0.05
    np.testing.assert_array_equal(target[:8], current[:8])
    np.testing.assert_array_equal(target[-2:], current[-2:])
