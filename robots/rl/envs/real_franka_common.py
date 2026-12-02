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

"""Shared geometry, Robotiq 2F-85 kinematics, calibration, and safety helpers for real Franka."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robots.rl.geometry import Coordinates, grasp_axes, mounting_calibration
from rpent.utils.transforms import rotation_from_wxyz


@dataclass(frozen=True)
class RobotiqGeometryConfig:
    """Physical Robotiq 2F-85 mounting geometry expressed in the Franka flange frame.

    Native Franka ``panda_hand`` / standard Robotiq 2F-85 mounting closes along
    flange ``+Y`` while RPent's canonical tool frame closes along ``+X`` (90 deg Z
    rotation). ``grasp_axes(closing_axis_in_flange, approach_axis_in_flange)``
    constructs the exact flange-to-tool rotation automatically.

    Robotiq 2F-85 uses a four-bar linkage whose inner contact pads shift ~2 cm
    forward along ``+Z`` as the jaws close; ``pad_offset(opening)`` interpolates
    linearly between ``pad_offset_closed_m`` (opening=0) and
    ``pad_offset_open_m`` (opening=1).
    """

    closing_axis_in_flange: tuple[float, float, float] = (0.0, 1.0, 0.0)
    approach_axis_in_flange: tuple[float, float, float] = (0.0, 0.0, 1.0)
    pad_offset_open_m: tuple[float, float, float] = (0.0, 0.0, 0.145)
    pad_offset_closed_m: tuple[float, float, float] = (0.0, 0.0, 0.165)
    max_jaw_mm: float = 85.0
    gripper_mode: Literal["continuous", "binary"] = "continuous"

    def tool_rotation(self) -> np.ndarray:
        """Return ``R_flange_from_tool`` (3x3) aligning RPent tool +X/+Z to hardware."""
        return grasp_axes(self.closing_axis_in_flange, self.approach_axis_in_flange)

    def pad_offset_in_flange(self, opening: float) -> np.ndarray:
        """Return the inner contact-pad midpoint in the flange frame for ``opening`` in [0, 1]."""
        alpha = float(np.clip(opening, 0.0, 1.0))
        open_vec = np.asarray(self.pad_offset_open_m, dtype=np.float64)
        closed_vec = np.asarray(self.pad_offset_closed_m, dtype=np.float64)
        return closed_vec + alpha * (open_vec - closed_vec)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "RobotiqGeometryConfig":
        if not raw:
            return cls()
        mode = str(raw.get("gripper_mode", "continuous")).strip().lower()
        if mode not in {"continuous", "binary"}:
            raise ValueError(
                f"gripper_mode must be 'continuous' or 'binary', got {mode!r}"
            )
        return cls(
            closing_axis_in_flange=tuple(
                float(v) for v in raw.get("closing_axis_in_flange", (0.0, 1.0, 0.0))
            ),
            approach_axis_in_flange=tuple(
                float(v) for v in raw.get("approach_axis_in_flange", (0.0, 0.0, 1.0))
            ),
            pad_offset_open_m=tuple(
                float(v) for v in raw.get("pad_offset_open_m", (0.0, 0.0, 0.145))
            ),
            pad_offset_closed_m=tuple(
                float(v) for v in raw.get("pad_offset_closed_m", (0.0, 0.0, 0.165))
            ),
            max_jaw_mm=float(raw.get("max_jaw_mm", 85.0)),
            gripper_mode=mode,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SafetyConfig:
    """Real-hardware Cartesian workspace box, step caps, and wrench stall guards."""

    workspace_min_m: tuple[float, float, float] = (0.15, -0.55, 0.01)
    workspace_max_m: tuple[float, float, float] = (0.85, 0.55, 0.65)
    max_step_m: float = 0.03
    max_step_rad: float = 0.12
    position_tolerance_m: float = 0.005
    rotation_tolerance_rad: float = 0.03
    max_force_n: float = 25.0
    max_torque_nm: float = 5.0
    max_motion_steps: int = 80
    opening_tolerance: float = 0.08
    confirm_before_move: bool = False

    def clip_tcp_general(self, xyz_general: np.ndarray) -> tuple[np.ndarray, bool]:
        lo = np.asarray(self.workspace_min_m, dtype=np.float64)
        hi = np.asarray(self.workspace_max_m, dtype=np.float64)
        clipped = np.clip(xyz_general, lo, hi)
        return clipped, bool(np.any(clipped != xyz_general))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "SafetyConfig":
        if not raw:
            return cls()
        defaults = cls().__dict__.copy()
        for k, v in raw.items():
            if k in defaults:
                defaults[k] = (
                    tuple(float(x) for x in v) if k.startswith("workspace_") else v
                )
        return cls(**defaults)


def parse_relative_transform(spec: Any) -> np.ndarray:
    """Parse a 4x4 homogeneous transform from YAML.

    Accepted formats:
    - 4x4 nested list/array ``T_dst_from_src``;
    - 6-element sequence ``[x, y, z, roll, pitch, yaw]`` (metres, extrinsic XYZ rad);
    - mapping with ``translation`` (3) and ``quaternion_xyzw`` (4) or ``quaternion_wxyz`` (4) or ``rpy`` (3).
    """
    if isinstance(spec, Mapping):
        if "matrix" in spec:
            return parse_relative_transform(spec["matrix"])
        t_raw = spec.get("translation", spec.get("xyz"))
        if t_raw is None:
            raise KeyError("Transform mapping requires 'translation' or 'xyz'")
        t = np.asarray(t_raw, dtype=np.float64).reshape(3)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = t
        if "quaternion_xyzw" in spec or "quat_xyzw" in spec:
            q_raw = spec.get("quaternion_xyzw", spec.get("quat_xyzw"))
            mat[:3, :3] = Rotation.from_quat(
                np.asarray(q_raw, dtype=np.float64)
            ).as_matrix()
        elif "quaternion_wxyz" in spec or "quat_wxyz" in spec:
            q_raw = spec.get("quaternion_wxyz", spec.get("quat_wxyz"))
            mat[:3, :3] = rotation_from_wxyz(
                np.asarray(q_raw, dtype=np.float64)
            ).as_matrix()
        elif "rpy" in spec:
            mat[:3, :3] = Rotation.from_euler(
                "xyz", np.asarray(spec["rpy"], dtype=np.float64)
            ).as_matrix()
        else:
            raise ValueError(
                "Transform mapping requires quaternion_xyzw/quat_xyzw, quaternion_wxyz/quat_wxyz, or rpy"
            )
        return mat

    arr = np.asarray(spec, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (6,):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 3] = arr[:3]
        mat[:3, :3] = Rotation.from_euler("xyz", arr[3:]).as_matrix()
        return mat
    raise ValueError(
        f"Expected 4x4 matrix, 6-vector [x,y,z,r,p,y], or transform dict; got shape {arr.shape}"
    )


def load_easy_handeye_matrix(path: str | Path) -> np.ndarray:
    """Load an ``easy_handeye`` YAML calibration file as a 4x4 ``T_parent_from_cam`` matrix.

    Supports both ROS1 (``transformation: {x, y, z, qx, qy, qz, qw}``) and ROS2
    (``transform: {translation: ..., rotation: ...}``) schemas.
    """
    raw = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid easy_handeye YAML at {path}")
    tf = raw.get("transformation") or raw.get("transform") or raw
    if "translation" in tf and "rotation" in tf:
        tr, ro = tf["translation"], tf["rotation"]
        xyz = [float(tr["x"]), float(tr["y"]), float(tr["z"])]
        quat_xyzw = [float(ro["x"]), float(ro["y"]), float(ro["z"]), float(ro["w"])]
    elif all(k in tf for k in ("x", "y", "z", "qx", "qy", "qz", "qw")):
        xyz = [float(tf["x"]), float(tf["y"]), float(tf["z"])]
        quat_xyzw = [float(tf["qx"]), float(tf["qy"]), float(tf["qz"]), float(tf["qw"])]
    else:
        raise ValueError(
            f"Unrecognized easy_handeye transform keys in {path}: {list(tf)}"
        )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    mat[:3, 3] = xyz
    return mat


def compute_dual_franka_coordinates(
    t_right_from_left: np.ndarray,
    *,
    table_height_in_right_base_m: float = 0.0,
) -> Coordinates:
    """Build midpoint General Frame Coordinates expressed in the ``right_base`` world frame.

    Matches ``robotwin``, ``robodojo``, and dual-arm ``maniskill``:
    - Origin = midpoint of left & right ``panda_link0`` bases;
    - ``+Y`` = right_base -> left_base horizontal vector (robot left);
    - ``+Z`` = world up;
    - ``+X`` = ``+Y x +Z`` (robot forward across the table).
    """
    left_origin = np.asarray(t_right_from_left[:3, 3], dtype=np.float64)
    right_origin = np.zeros(3, dtype=np.float64)
    mid = 0.5 * (left_origin + right_origin)
    table_top = np.array(
        [mid[0], mid[1], float(table_height_in_right_base_m)], dtype=np.float64
    )
    cal = mounting_calibration(
        left_origin, right_origin, table_top, support_surface="table"
    )
    cal["tcp"] = "robotiq_inner_contact_pad_midpoint"
    return Coordinates.from_control({"coordinate_calibration": cal})


def pose_xyzw_to_matrix(pose_xyzw: Sequence[float]) -> np.ndarray:
    """Convert ``[x, y, z, qx, qy, qz, qw]`` (FrankaEnv / scipy order) to a 4x4 matrix."""
    arr = np.asarray(pose_xyzw, dtype=np.float64).reshape(7)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = arr[:3]
    mat[:3, :3] = Rotation.from_quat(arr[3:7]).as_matrix()
    return mat


def matrix_to_pose_xyzw(mat: np.ndarray) -> np.ndarray:
    """Convert a 4x4 homogeneous matrix to ``[x, y, z, qx, qy, qz, qw]``."""
    return np.concatenate([mat[:3, 3], Rotation.from_matrix(mat[:3, :3]).as_quat()])


def flange_to_tcp_pose(
    flange_mat: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame ``(tcp_xyz, tool_rotation_world)`` from flange pose + opening."""
    offset = robotiq.pad_offset_in_flange(opening)
    tcp_xyz = flange_mat[:3, 3] + flange_mat[:3, :3] @ offset
    tool_rot = flange_mat[:3, :3] @ robotiq.tool_rotation()
    return tcp_xyz, tool_rot


def tcp_to_flange_pose(
    tcp_world_xyz: np.ndarray,
    tool_world_rot: np.ndarray,
    opening: float,
    robotiq: RobotiqGeometryConfig,
) -> np.ndarray:
    """Invert ``flange_to_tcp_pose`` to compute commanded 4x4 flange pose in world frame."""
    flange_rot = tool_world_rot @ robotiq.tool_rotation().T
    offset = robotiq.pad_offset_in_flange(opening)
    flange_xyz = tcp_world_xyz - flange_rot @ offset
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = flange_rot
    mat[:3, 3] = flange_xyz
    return mat


def wrench_exceeds_limit(
    force: Sequence[float] | None,
    torque: Sequence[float] | None,
    safety: SafetyConfig,
) -> bool:
    if (
        force is not None
        and float(np.linalg.norm(np.asarray(force, dtype=float))) > safety.max_force_n
    ):
        return True
    if (
        torque is not None
        and float(np.linalg.norm(np.asarray(torque, dtype=float)))
        > safety.max_torque_nm
    ):
        return True
    return False


ConfirmMoveFn = Callable[[str, np.ndarray, list[float], float], bool]


def cli_confirm_move(
    arm: str, target_xyz_m: np.ndarray, target_rpy: list[float], disp_m: float
) -> bool:
    """Interactive terminal gate for ``--confirm-before-move`` safety trials."""
    cm = [round(float(v) * 100.0, 2) for v in target_xyz_m]
    rpy = [round(float(v), 3) for v in target_rpy]
    ans = (
        input(
            f"[CONFIRM MOVE] arm={arm} target_xyz_cm={cm} rpy_rad={rpy} "
            f"displacement={disp_m * 100.0:.2f}cm | Press [Enter] to execute, [n] to block: "
        )
        .strip()
        .lower()
    )
    return ans in {"", "y", "yes"}
