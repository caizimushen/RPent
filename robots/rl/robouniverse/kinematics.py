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

"""Case-calibrated Cartesian targets for RoboUniverse's native joint API."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from robots.rl.geometry import Coordinates, rpy_of
from rpent.utils.transforms import rotation_from_wxyz

_ARM_NAMES = {"franka": ("arm",), "agilex": ("left", "right")}
_JOINT_COUNTS = {"franka": 7, "agilex": 6}
_TRANSLATION_TOLERANCE_M = 0.005
_ROTATION_TOLERANCE_RAD = 0.05
_ROTATION_WEIGHT_M_PER_RAD = 0.15
_POSTURE_WEIGHT = 0.002
_WAYPOINT_TRANSLATION_M = 0.04
_WAYPOINT_ROTATION_RAD = 0.2
_WAYPOINT_JOINT_LIMIT = 0.65
_MAX_WAYPOINTS = 24
_MODELS = Path(__file__).with_name("models")
_FRANKA_TCP_QUAT = [2**-0.5, 0.0, 0.0, 2**-0.5]


@dataclass(frozen=True)
class PoseResidual:
    """Errors against an absolute TCP target in native distance and angle units."""

    position_error_m: float
    rotation_error_rad: float

    @property
    def normalized(self) -> float:
        """Return the larger error relative to its acceptance tolerance."""
        return max(
            self.position_error_m / _TRANSLATION_TOLERANCE_M,
            self.rotation_error_rad / _ROTATION_TOLERANCE_RAD,
        )

    @property
    def within_tolerance(self) -> bool:
        """Return whether both pose errors meet the execution tolerance."""
        return self.normalized <= 1.0


class NoIKSolution(ValueError):
    """No attempted seed yielded a target within the execution tolerance."""

    def __init__(self, residual: PoseResidual) -> None:
        self.residual = residual
        super().__init__(
            "TCP target is unreachable within tolerance from the attempted IK seeds "
            f"({residual.position_error_m:.4f} m, {residual.rotation_error_rad:.3f} rad)"
        )


def _vector(value: Any, count: int, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (count,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must have {count} finite values")
    return vector


def _rotation(value: Any, label: str) -> Rotation:
    quaternion = _vector(value, 4, label)
    if not np.isclose(np.linalg.norm(quaternion), 1.0, rtol=0, atol=1e-6):
        raise ValueError(f"{label} must be a unit quaternion in WXYZ order")
    return rotation_from_wxyz(quaternion)


@dataclass(frozen=True)
class _Joint:
    offset: np.ndarray
    rotation: Rotation
    axis: np.ndarray | None
    unit: str | None


def _parse_chain(urdf: Path, base: str, tip: str) -> list[_Joint]:
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base == tip or base not in links or tip not in links:
        raise ValueError("URDF base_link and tip_link must identify different links")
    by_child: dict[str, ET.Element] = {}
    for joint in robot.findall("joint"):
        child = joint.find("child")
        if child is None or child.attrib["link"] in by_child:
            raise ValueError("URDF requires a single joint parent per link")
        by_child[child.attrib["link"]] = joint

    chain = []
    visited = set()
    link = tip
    while link != base:
        joint = by_child.get(link)
        if joint is None or link in visited:
            raise ValueError("URDF tip_link must descend from base_link")
        visited.add(link)
        origin = joint.find("origin")
        attributes = {} if origin is None else origin.attrib
        xyz = _vector(attributes.get("xyz", "0 0 0").split(), 3, "joint origin xyz")
        rpy = _vector(attributes.get("rpy", "0 0 0").split(), 3, "joint origin rpy")
        kind = joint.attrib["type"]
        if kind == "fixed":
            unit, axis = None, None
        elif (
            kind in {"revolute", "continuous", "prismatic"}
            and joint.find("mimic") is None
        ):
            unit = "m" if kind == "prismatic" else "rad"
            axis_element = joint.find("axis")
            axis_value = "1 0 0" if axis_element is None else axis_element.attrib["xyz"]
            axis = _vector(axis_value.split(), 3, "URDF joint axis")
            norm = np.linalg.norm(axis)
            if norm < 1e-8:
                raise ValueError("URDF joint axis must be nonzero")
            axis /= norm
        else:
            raise ValueError(
                f"Unsupported URDF joint on the arm chain: {joint.attrib['name']}"
            )
        chain.append(_Joint(xyz, Rotation.from_euler("xyz", rpy), axis, unit))
        parent = joint.find("parent")
        if parent is None:
            raise ValueError("URDF joint has no parent link")
        link = parent.attrib["link"]

    return list(reversed(chain))


@dataclass(frozen=True)
class _Arm:
    chain: list[_Joint]
    indices: list[int]
    mount: np.ndarray
    mount_rotation: Rotation
    tcp_offset: np.ndarray
    tcp_rotation: Rotation
    fingers: list[int]
    closed: np.ndarray
    opened: np.ndarray

    def fk(self, joints: np.ndarray) -> tuple[np.ndarray, Rotation]:
        position, rotation = self.mount, self.mount_rotation
        values = iter(joints)
        for joint in self.chain:
            position = position + rotation.apply(joint.offset)
            rotation = rotation * joint.rotation
            if joint.unit is None:
                continue
            assert joint.axis is not None
            motion = joint.axis * next(values)
            if joint.unit == "rad":
                rotation = rotation * Rotation.from_rotvec(motion)
            else:
                position = position + rotation.apply(motion)
        return position + rotation.apply(self.tcp_offset), rotation * self.tcp_rotation


def _load_arm(
    definition: Mapping[str, Any],
    directory: Path,
    joint_index: Mapping[str, int],
    units: Sequence[str],
    lower: np.ndarray,
    upper: np.ndarray,
    joint_count: int,
) -> _Arm:
    urdf = directory / Path(definition["urdf"]).expanduser()
    chain = _parse_chain(urdf, definition["base_link"], definition["tip_link"])
    chain_units = [joint.unit for joint in chain if joint.unit is not None]
    indices = [joint_index[name] for name in definition["joint_names"]]
    gripper = definition["gripper"]
    fingers = [joint_index[name] for name in gripper["joint_names"]]
    if (
        len(indices) != joint_count
        or len(chain_units) != joint_count
        or len(fingers) != 2
    ):
        raise ValueError(
            "URDF and joint mappings must match the native arm and gripper"
        )
    if chain_units != [units[i] for i in indices] or any(
        units[i] != "m" for i in fingers
    ):
        raise ValueError("URDF joint and gripper units must match native joint units")
    closed = _vector(gripper["closed"], 2, "closed finger targets")
    opened = _vector(gripper["open"], 2, "open finger targets")
    for endpoint in (closed, opened):
        if np.any(endpoint < lower[fingers]) or np.any(endpoint > upper[fingers]):
            raise ValueError(
                "Gripper calibration targets must be inside native joint limits"
            )
    if np.any(np.abs(opened - closed) < 1e-8):
        raise ValueError("Both gripper joints need distinct open and closed targets")
    return _Arm(
        chain,
        indices,
        _vector(definition["mount_xyz_m"], 3, "mount xyz"),
        _rotation(definition["mount_quat_wxyz"], "mount orientation"),
        _vector(definition["tcp_xyz_m"], 3, "TCP xyz"),
        _rotation(definition["tcp_quat_wxyz"], "TCP orientation"),
        fingers,
        closed,
        opened,
    )


def _horizontal_forward(forward: np.ndarray) -> np.ndarray:
    projected = forward.copy()
    projected[2] = 0.0
    norm = np.linalg.norm(projected)
    if norm < 1e-8:
        raise ValueError(
            "Robot mounting frame must provide a horizontal forward direction"
        )
    return projected / norm


def _mounting_frame(arms: dict[str, _Arm], forward_in_world: Any) -> Coordinates:
    up = np.array([0.0, 0.0, 1.0])
    origin = np.mean([arm.mount for arm in arms.values()], axis=0)
    if forward_in_world is None:
        forwards = [
            _horizontal_forward(arm.mount_rotation.apply([1, 0, 0]))
            for arm in arms.values()
        ]
        forward = forwards[0]
        if len(forwards) == 2 and float(forward @ forwards[1]) < 1 - 1e-4:
            raise ValueError(
                "Nonparallel arm mounts require a calibrated forward_in_world"
            )
    else:
        forward = _horizontal_forward(
            _vector(forward_in_world, 3, "shared frame forward")
        )
    basis = np.column_stack((forward, np.cross(up, forward), up))
    return Coordinates(origin, basis, tcp="calibrated_grasp_tcp")


def _default_config(
    meta: Mapping[str, Any], mounts: Mapping[str, Any], forward_in_world: Any = None
) -> dict:
    robot = meta["robot"]
    definitions = {}
    native_indices = {name: index for index, name in enumerate(meta["joint_names"])}
    for arm in _ARM_NAMES[robot]:
        if robot == "franka":
            urdf = _MODELS / "panda_arm.urdf"
            base, tip = "panda_link0", "panda_hand"
            joints = [f"panda_joint{i}" for i in range(1, 8)]
            fingers = ["panda_finger_joint1", "panda_finger_joint2"]
            offset, rotation = [-2e-6, 0.0, 0.103136], _FRANKA_TCP_QUAT
        else:
            urdf = Path(meta["piper_urdf"])
            base, tip = "arm_base", "link6"
            joints = [f"{arm}_joint{i}" for i in range(1, 7)]
            fingers = [f"{arm}_joint7", f"{arm}_joint8"]
            # Both Piper finger slides are parallel to link6 X. The fingers' fixed origin is along link6 +Z.
            offset, rotation = [0.0, 0.0, 0.18], [1, 0, 0, 0]
        open_targets = []
        for finger in fingers:
            i = native_indices[finger]
            lower, upper = meta["action_lower"][i], meta["action_upper"][i]
            if (lower == 0.0) == (upper == 0.0):
                raise ValueError(
                    "Default gripper mapping requires zero to be one end of each finger range"
                )
            open_targets.append(upper if lower == 0.0 else lower)
        definitions[arm] = {
            "urdf": str(urdf),
            "base_link": base,
            "tip_link": tip,
            "joint_names": joints,
            "tcp_xyz_m": offset,
            "tcp_quat_wxyz": rotation,
            **mounts[arm],
            "gripper": {
                "joint_names": fingers,
                "closed": [0.0, 0.0],
                "open": open_targets,
            },
        }
    return {
        "case": meta["case"],
        "forward_in_world": forward_in_world,
        "arms": definitions,
    }


@dataclass(frozen=True)
class RoboUniverseKinematics:
    """Convert general-frame TCP targets to native joint position commands."""

    frame: Coordinates
    _models: dict[str, _Arm]
    _lower: np.ndarray
    _upper: np.ndarray

    @classmethod
    def from_config(
        cls, calibration: str | Path | Mapping[str, Any], meta: Mapping[str, Any]
    ) -> RoboUniverseKinematics:
        """Load a trusted per-case calibration and validate the native joint schema.

        The case calibrates each URDF base_link and tip_link, mount_xyz_m and
        mount_quat_wxyz in simulator world, and tcp_xyz_m and tcp_quat_wxyz in tip
        coordinates. The TCP uses +X along the jaw closing axis and +Z along the
        approach axis. List the corresponding native joint_names in URDF chain
        order, including only driven arm joints. The gripper mapping supplies
        two native joint_names and their closed and open endpoints in metres.
        The general frame uses the mounting center or dual-mount midpoint.
        Specify forward_in_world for nonparallel mounts. The horizontal
        projection of the shared +X mount axis provides the default forward.
        Relative URDF paths are resolved alongside the calibration JSON file.
        """
        try:
            directory = Path.cwd()
            if not isinstance(calibration, Mapping):
                path = Path(calibration).expanduser()
                calibration = json.loads(path.read_text(encoding="utf-8"))
                directory = path.parent
            if calibration["case"] != meta["case"]:
                raise ValueError(
                    "RoboUniverse calibration does not match the native case"
                )
            robot = meta["robot"]
            expected = _ARM_NAMES[robot]
            definitions = calibration["arms"]
            if set(definitions) != set(expected):
                raise ValueError(f"{robot} calibration requires arms {expected}")
            names = meta["joint_names"]
            units = meta["joint_units"]
            count = len(names)
            joint_index = {name: idx for idx, name in enumerate(names)}
            if len(joint_index) != count or len(units) != count:
                raise ValueError(
                    "Native joint names and units must have a unique matching order"
                )
            lower = _vector(meta["action_lower"], count, "native action lower limits")
            upper = _vector(meta["action_upper"], count, "native action upper limits")
            if np.any(lower >= upper):
                raise ValueError(
                    "Native action limits must have nonzero increasing ranges"
                )
            models = {
                arm: _load_arm(
                    definitions[arm],
                    directory,
                    joint_index,
                    units,
                    lower,
                    upper,
                    _JOINT_COUNTS[robot],
                )
                for arm in expected
            }
        except (OSError, ET.ParseError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid RoboUniverse Cartesian calibration: {exc}"
            ) from exc

        mapped = [
            idx for arm in models.values() for idx in (*arm.indices, *arm.fingers)
        ]
        if sorted(mapped) != list(range(count)):
            raise ValueError("Calibration must map every native joint exactly once")
        frame = _mounting_frame(models, calibration.get("forward_in_world"))
        return cls(frame, models, lower, upper)

    @classmethod
    def from_default(
        cls, meta: Mapping[str, Any], joint_position: Sequence[float]
    ) -> RoboUniverseKinematics | None:
        """Resolve the mounting-frame profile from measured or archive-pinned robot poses."""
        pinned = json.loads(
            (_MODELS / "default_mounts.json").read_text(encoding="utf-8")
        )
        case = pinned.get(meta["case"])
        candidates = [(meta.get("robot_mounts"), True)]
        forward = None
        if case and meta.get("archive_sha256") == case["archive_sha256"]:
            forward = case.get("forward_in_world")
            candidates.append((case["arms"], False))
        for mounts, measured in candidates:
            if not mounts:
                continue
            try:
                config = _default_config(meta, mounts, forward)
                model = cls.from_config(config, meta)
                if measured:
                    model._check_tip_frames(mounts, joint_position)
                return model
            except (KeyError, ValueError):
                continue
        return None

    def _check_tip_frames(
        self, mounts: Mapping[str, Any], joint_position: Sequence[float]
    ) -> None:
        q = _vector(joint_position, len(self._lower), "measured joint positions")
        for arm, model in self._models.items():
            tcp, grasp_rotation = model.fk(q[model.indices])
            tip_rotation = grasp_rotation * model.tcp_rotation.inv()
            tip = tcp - tip_rotation.apply(model.tcp_offset)
            measured = mounts[arm]
            error = PoseResidual(
                float(
                    np.linalg.norm(
                        tip - _vector(measured["tip_xyz_m"], 3, "native tip")
                    )
                ),
                float(
                    (
                        tip_rotation.inv()
                        * _rotation(measured["tip_quat_wxyz"], "native tip rotation")
                    ).magnitude()
                ),
            )
            if not error.within_tolerance:
                raise ValueError(
                    f"Native {arm} tool frame disagrees with the default URDF"
                )

    @property
    def arms(self) -> tuple[str, ...]:
        """Return supported arm names in native embodiment order."""
        return tuple(self._models)

    def _arm(self, arm: str | None) -> _Arm:
        if arm is None and len(self._models) == 1:
            arm = self.arms[0]
        if arm not in self._models:
            raise ValueError(f"Choose an arm from {self.arms}")
        return self._models[arm]

    def pose(
        self, q: Sequence[float], arm: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the selected TCP position in metres and fixed-axis RPY in radians."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        position, rotation = model.fk(native[model.indices])
        return self.frame.points(position), np.asarray(
            rpy_of(self.frame.orientation(rotation.as_matrix()))
        )

    def move(
        self,
        q: Sequence[float],
        arm: str | None,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Solve a bounded TCP target, leaving every other joint target unchanged."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        current = native[model.indices]
        desired_position = self.frame.world_position(_vector(xyz_m, 3, "TCP xyz"))
        if rpy_rad is None:
            _, desired_rotation = model.fk(current)
        else:
            rpy = _vector(rpy_rad, 3, "TCP RPY")
            matrix = Rotation.from_euler("xyz", rpy).as_matrix()
            desired_rotation = Rotation.from_matrix(
                self.frame.world_orientation(matrix)
            )
        inverse_rotation = desired_rotation.inv()

        def error(joints: np.ndarray) -> np.ndarray:
            position, rotation = model.fk(joints)
            return np.r_[
                position - desired_position,
                _ROTATION_WEIGHT_M_PER_RAD * (inverse_rotation * rotation).as_rotvec(),
            ]

        lower, upper = self._lower[model.indices], self._upper[model.indices]

        def objective(joints: np.ndarray) -> np.ndarray:
            return np.r_[error(joints), _POSTURE_WEIGHT * (joints - current)]

        def solve(seed: np.ndarray) -> tuple[np.ndarray, PoseResidual]:
            result = least_squares(objective, seed, bounds=(lower, upper), max_nfev=100)
            pose_error = result.fun[:6]
            return result.x, PoseResidual(
                float(np.linalg.norm(pose_error[:3])),
                float(np.linalg.norm(pose_error[3:]) / _ROTATION_WEIGHT_M_PER_RAD),
            )

        joints, residual = solve(np.clip(current, lower, upper))
        if not residual.within_tolerance:
            # A bounded retry from the limit midpoint can escape a local minimum.
            joints, fallback = solve((lower + upper) / 2)
            if not fallback.within_tolerance:
                raise NoIKSolution(
                    min(residual, fallback, key=lambda item: item.normalized)
                )
        target = native.copy()
        target[model.indices] = joints
        return target

    def waypoints(
        self,
        q: Sequence[float],
        arm: str | None,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Plan bounded linear TCP waypoints and continuous native joint targets."""
        model = self._arm(arm)
        start, start_rpy = self.pose(q, arm)
        offset = _vector(xyz_m, 3, "TCP xyz") - start
        rotation = Rotation.from_euler("xyz", start_rpy)
        desired = Rotation.from_euler("xyz", _vector(rpy_rad, 3, "TCP RPY"))
        twist = (rotation.inv() * desired).as_rotvec()
        count = max(
            1,
            int(np.ceil(np.linalg.norm(offset) / _WAYPOINT_TRANSLATION_M)),
            int(np.ceil(np.linalg.norm(twist) / _WAYPOINT_ROTATION_RAD)),
        )
        if count > _MAX_WAYPOINTS:
            raise ValueError(
                "TCP move exceeds the waypoint budget. Split it into smaller requests."
            )
        current = np.asarray(q, dtype=np.float64)
        path = []
        for index in range(1, count + 1):
            fraction = index / count
            position = start + fraction * offset
            rotation_i = rotation * Rotation.from_rotvec(fraction * twist)
            rpy_i = np.asarray(rpy_of(rotation_i.as_matrix()))
            target = self.move(current, arm, position, rpy_i)
            if (
                np.max(np.abs(target[model.indices] - current[model.indices]))
                > _WAYPOINT_JOINT_LIMIT
            ):
                raise ValueError(
                    "IK needs a discontinuous joint change. Split the move or choose a different pose."
                )
            path.append((position, rpy_i, target))
            current = target
        return path

    def gripper(
        self, q: Sequence[float], arm: str | None, opening: float
    ) -> np.ndarray:
        """Interpolate the calibrated finger targets while preserving the other joints."""
        if not 0 <= opening <= 1:
            raise ValueError("Gripper opening must lie between 0 and 1")
        model = self._arm(arm)
        target = _vector(q, len(self._lower), "measured joint position").copy()
        target[model.fingers] = model.closed + opening * (model.opened - model.closed)
        return target

    def opening(self, q: Sequence[float], arm: str | None = None) -> float:
        """Measure normalised opening from the two calibrated finger positions."""
        model = self._arm(arm)
        native = _vector(q, len(self._lower), "measured joint position")
        fractions = (native[model.fingers] - model.closed) / (
            model.opened - model.closed
        )
        return float(np.clip(np.mean(fractions), 0.0, 1.0))
