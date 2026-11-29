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

"""RoboUniverse's RGB observations, joint actuation, and terminal verifier."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.rl.envs import CAMERAS
from robots.rl.perception import RecordedPerception
from robots.rl.toolkit import ActionBatch, DualArmBatch, JointActionBatch
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from robots.rl.toolkit import RLToolkit
    from rpent.tools import Tool

logger = get_logger(__name__)

_JOINT_COUNTS = {"franka": 9, "agilex": 16}
_VERDICTS = {"success", "failure", "inconclusive"}
_EMPTY_WORLD = np.empty((0, 0, 3), dtype=np.float32)


class RoboUniverseRLPrimitives(RecordedPerception):
    """Bridge one official RoboUniverse episode to RPent tools."""

    cameras = CAMERAS["robouniverse"]

    @classmethod
    def tool_profile(
        cls, toolkit: RLToolkit | None, perception: RoboUniverseRLPrimitives | None
    ) -> tuple[Tool, tuple[tuple[str, ...], ...]]:
        """Select the batch and RGB cameras exposed by this case."""
        calibration = None if perception is None else perception.kinematics
        if calibration is None:
            batch = JointActionBatch(toolkit).execute_actions
            if perception is not None:
                schema = batch.input_schema
                positions = schema["$defs"]["JointPositionsAction"]["properties"][
                    "positions"
                ]
                positions.update(
                    minItems=perception.joint_count, maxItems=perception.joint_count
                )
                batch = replace(batch, _input_schema=schema)
        elif len(calibration.arms) == 2:
            batch = DualArmBatch(toolkit).execute_actions
            batch = replace(
                batch,
                description=batch.description.replace(
                    "The other arm holds its last target.",
                    "The other arm holds its measured joints at the start of the action.",
                ),
            )
        else:
            batch = ActionBatch(toolkit).execute_actions
        return batch, (cls.cameras, (), ())

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any,
        check_cancelled: Callable[[], None],
        state: EnvState | None = None,
        record_artifacts: bool = False,
        max_episode_steps: int = 10000,
        image_size: int = 1024,
        joint_target_ticks: int = 1,
        confirm_finish: bool = False,
    ) -> None:
        meta = env.get_env_meta()
        limit = min(
            max_episode_steps, int(meta.get("max_episode_steps", max_episode_steps))
        )
        if limit < 1 or image_size < 1:
            raise ValueError("RoboUniverse needs positive image and step limits")
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            check_cancelled=check_cancelled,
            state=state,
            record_artifacts=record_artifacts,
            max_episode_steps=limit,
        )
        if type(joint_target_ticks) is not int or joint_target_ticks not in (1, 4):
            raise ValueError("joint_target_ticks must be 1 or 4")
        if not isinstance(confirm_finish, bool):
            raise ValueError("confirm_finish must be a boolean")
        self.joint_target_ticks = joint_target_ticks
        self.confirm_finish = confirm_finish
        self._confirmation_sent = False
        self.display_size = image_size
        self._joint_count = _JOINT_COUNTS[meta["robot"]]
        self._joint_names = list(meta["joint_names"])
        self._joint_units = list(meta["joint_units"])
        self._lower = np.asarray(meta["action_lower"], dtype=np.float64)
        self._upper = np.asarray(meta["action_upper"], dtype=np.float64)
        if (
            len(self._joint_names) != self._joint_count
            or len(self._joint_units) != self._joint_count
            or self._lower.shape != (self._joint_count,)
            or self._upper.shape != self._lower.shape
            or not np.isfinite(self._lower).all()
            or not np.isfinite(self._upper).all()
            or np.any(self._lower > self._upper)
        ):
            raise ValueError("RoboUniverse manifest has inconsistent joint limits")
        if joint_target_ticks == 4:
            tolerances = {"rad": 0.05, "m": 0.002}
            if any(unit not in tolerances for unit in self._joint_units):
                raise ValueError("Joint tracking requires declared units of rad or m")
            self._joint_tolerances = np.asarray(
                [tolerances[unit] for unit in self._joint_units]
            )
        self.kinematics = self._load_calibration(meta)
        if self.kinematics is not None:
            self.coordinates = self.kinematics.frame
        self._obs = env.get_obs()
        self._accept_observation(self._obs, expected_step=0)
        self._verdict: str | None = None
        self._truncated = False
        self._save_artifact(
            "robouniverse_task.json",
            {
                key: meta[key]
                for key in ("case", "robot", "seed", "control_dt_s")
                if key in meta
            },
            None,
        )

    @staticmethod
    def _load_calibration(meta: dict[str, Any]):
        directory = os.environ.get("ROBOUNIVERSE_KINEMATICS_DIR")
        if not directory:
            return None
        case = meta["case"]
        if not case or Path(case).name != case or case in {".", ".."}:
            raise ValueError("Invalid RoboUniverse case ID for calibration")
        path = Path(directory) / f"{case}.json"
        if not path.is_file():
            return None
        from robots.rl.robouniverse.kinematics import RoboUniverseKinematics

        return RoboUniverseKinematics.from_config(path, meta)

    @property
    def joint_count(self) -> int:
        """Return the native target vector length of the loaded case."""
        return self._joint_count

    @property
    def ended(self) -> bool:
        return self._verdict is not None or self.infrastructure_error is not None

    def native_success(self) -> bool:
        return self.infrastructure_error is None and self._verdict == "success"

    def _coordinates_metadata(self) -> dict[str, Any]:
        if self.kinematics is not None:
            return self.coordinates.metadata()
        return {"control_space": "joint_position_target"}

    def coordinate_description(self) -> dict[str, Any]:
        """Return the declared measured frame or joint-only control space."""
        if self.kinematics is not None:
            return self.coordinates.description()
        return self._coordinates_metadata()

    def _accept_observation(self, obs: dict[str, Any], *, expected_step: int) -> None:
        q = np.asarray(obs["joint_position"], dtype=np.float64)
        if (
            obs["step"] != expected_step
            or q.shape != (self._joint_count,)
            or not np.isfinite(q).all()
            or not all(camera in obs["rgb"] for camera in self.cameras)
        ):
            raise RuntimeError("RoboUniverse returned inconsistent observation data")
        for camera in self.cameras:
            rgb = np.asarray(obs["rgb"][camera])
            if (
                rgb.ndim != 3
                or rgb.shape[2] != 3
                or rgb.dtype != np.uint8
                or not rgb.size
            ):
                raise RuntimeError(f"Invalid RoboUniverse RGB for {camera}")
        self._q = q.copy()
        self._obs = obs
        self.env_steps = expected_step

    def robot_state(self) -> dict[str, Any]:
        result = {
            "joint_position": self._q.tolist(),
            "joint_names": self._joint_names,
            "joint_units": self._joint_units,
            "env_steps": self.env_steps,
            "max_episode_steps": self._max_episode_steps,
            "terminated": self.native_success(),
            "truncated": self._truncated,
        }
        if self.env_steps == 0:
            result.update(
                action_lower=self._lower.tolist(), action_upper=self._upper.tolist()
            )
        if self.kinematics is not None:

            def arm_state(arm: str) -> dict[str, Any]:
                xyz, rpy = self.kinematics.pose(self._q, arm)
                return {
                    "pose": {"xyz": xyz.tolist(), "orientation_rpy": rpy.tolist()},
                    "opening": float(self.kinematics.opening(self._q, arm)),
                }

            if len(self.kinematics.arms) == 1:
                result.update(arm_state(self.kinematics.arms[0]))
            else:
                result["arms"] = {arm: arm_state(arm) for arm in self.kinematics.arms}
        return result

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        return self._aspect_display_shape(native_shape)

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        rgb = np.asarray(self._obs["rgb"][camera])
        return rgb, _EMPTY_WORLD, {"camera": camera, "native_step": self.env_steps}

    def _frame_metadata(self, step: int, camera: str) -> dict[str, Any]:
        return {"camera": camera, "step": step, "observation_step": step}

    def record_observation(
        self,
        *,
        command: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
        elapsed_s: float | None = None,
    ) -> StepRecord | None:
        """Record the state and retain the latest view during unrecorded rollouts."""
        rec = super().record_observation(
            command=command, result=result, elapsed_s=elapsed_s
        )
        if not self.record_artifacts and len(self._steps) > 1:
            self._steps[-2].cameras.clear()
        return rec

    def validate_joint_positions(
        self, positions: list[float] | np.ndarray
    ) -> np.ndarray:
        """Validate an action target in the manifest's joint order and units."""
        target = np.asarray(positions, dtype=np.float64)
        if target.shape != self._lower.shape or not np.isfinite(target).all():
            raise ValueError(f"Expected {self._joint_count} finite joint targets")
        if np.any(target < self._lower) or np.any(target > self._upper):
            raise ValueError("Joint target outside the current case's action limits")
        return target

    def _grade(self, *, capped: bool) -> None:
        if self.ended:
            return
        self._check_cancelled()
        try:
            verdict = self.env.finish()["verdict"]
            if verdict not in _VERDICTS:
                raise RuntimeError("Invalid verdict from the official verifier")
        except Exception as exc:
            logger.exception("RoboUniverse verifier failed")
            self.infrastructure_error = {
                "stage": "verify",
                "error_type": type(exc).__name__,
                "message": "RoboUniverse verification failed",
            }
            self._save_artifact(
                "infrastructure_error.json", self.infrastructure_error, None
            )
            return
        self._verdict = verdict
        self._truncated = capped and not self.native_success()
        self._save_artifact("robouniverse_verdict.json", self._terminal_data(), None)

    def _terminal_data(self) -> dict[str, Any]:
        return {
            "status": "completed",
            "verdict": self._verdict,
            "success": self.native_success(),
            "truncated": self._truncated,
            "env_steps": self.env_steps,
        }

    @tool
    def finish(self) -> ToolResult:
        """End this attempt and run its official final-state verifier once."""
        if self.confirm_finish and not self._confirmation_sent and not self.ended:
            overview = self.view_env(camera="external")
            if overview.is_error:
                return overview
            self._confirmation_sent = True
            overview.data.update(
                status="confirmation_required",
                native_step=self.env_steps,
                instruction=(
                    "Check this overview against the requested final conditions. "
                    "Continue acting if a condition is unmet, or call finish again "
                    "to run the official verifier."
                ),
            )
            return overview
        return self.finish_now()

    def finish_now(self) -> ToolResult:
        """Grade the current state once, including at the evaluator's request limit."""
        was_active = not self.ended
        self._grade(capped=False)
        if self.infrastructure_error is not None:
            return ToolResult(
                data={"status": "error", "reason": "infrastructure_error"}
            )
        data = self._terminal_data()
        if was_active:
            self.record_observation(command={"action": "finish"}, result=data)
        return ToolResult(data=data)

    def _step_target(self, target: np.ndarray) -> None:
        self._check_cancelled()
        self._accept_observation(
            self.env.step_joints(target), expected_step=self.env_steps + 1
        )
        if self.env_steps >= self._max_episode_steps:
            self._grade(capped=True)

    def set_joint_positions(self, positions: list[float]) -> ToolResult:
        """Apply a native target, bounded by this episode's control policy."""
        target = self.validate_joint_positions(positions)
        if self.joint_target_ticks == 1:
            self._step_target(target)
            return ToolResult(data={"status": "applied", "env_steps_consumed": 1})

        # Even a hold consumes one tick so settling and gripper contact remain observable.
        start_step = self.env_steps
        for _ in range(self.joint_target_ticks):
            self._step_target(target)
            error = np.abs(target - self._q)
            joint = int(np.argmax(error / self._joint_tolerances))
            reached = bool(error[joint] <= self._joint_tolerances[joint])
            if reached or self.ended:
                break
        data = {
            "status": "reached" if reached else "partial",
            "env_steps_consumed": self.env_steps - start_step,
            "largest_residual": {
                "joint": self._joint_names[joint],
                "unit": self._joint_units[joint],
                "absolute_error": float(error[joint]),
                "target": float(target[joint]),
                "measured": float(self._q[joint]),
                "tolerance": float(self._joint_tolerances[joint]),
            },
        }
        if not reached:
            data["reason"] = "episode_ended" if self.ended else "target_unreached"
        return ToolResult(data=data)

    def _drive(self, target: np.ndarray, reached: Callable[[], bool]) -> dict[str, Any]:
        self.validate_joint_positions(target)
        start_step = self.env_steps
        for _ in range(25):
            if self.ended or reached():
                break
            self._step_target(target)
        result: dict[str, Any] = {"env_steps_consumed": self.env_steps - start_step}
        if reached():
            result["status"] = "reached"
        else:
            result.update(
                status="partial",
                reason="episode_ended" if self.ended else "target_unreached",
            )
        return result

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
        arm: str | None = None,
    ) -> ToolResult:
        """Resolve a calibrated grasp TCP target to one arm's joint targets."""
        if self.kinematics is None:
            return ToolResult(
                data={"status": "error", "error": "Cartesian calibration unavailable"}
            )
        from robots.rl.robouniverse.kinematics import NoIKSolution, PoseResidual

        initial_xyz, initial_rpy = self.kinematics.pose(self._q, arm)
        goal_xyz = initial_xyz if xyz is None else np.asarray(xyz)
        goal_rpy = (
            initial_rpy if orientation_rpy is None else np.asarray(orientation_rpy)
        )
        inverse_goal_rotation = Rotation.from_euler("xyz", goal_rpy).inv()

        def residual(
            measured_xyz: np.ndarray, measured_rpy: np.ndarray
        ) -> PoseResidual:
            return PoseResidual(
                float(np.linalg.norm(measured_xyz - goal_xyz)),
                float(
                    (
                        inverse_goal_rotation * Rotation.from_euler("xyz", measured_rpy)
                    ).magnitude()
                ),
            )

        measured = residual(initial_xyz, initial_rpy)
        result: dict[str, Any] = {"status": "reached", "env_steps_consumed": 0}
        if not measured.within_tolerance:
            try:
                hold = np.clip(self._q, self._lower, self._upper)
                target = self.kinematics.move(hold, arm, goal_xyz, goal_rpy)
            except NoIKSolution as exc:
                result.update(
                    status="partial",
                    reason="ik_not_solved",
                    ik_position_error_m=round(exc.residual.position_error_m, 5),
                    ik_rotation_error_rad=round(exc.residual.rotation_error_rad, 4),
                )
            except ValueError as exc:
                result.update(status="partial", reason=str(exc))
            else:
                result = self._drive(
                    target,
                    lambda: (
                        residual(*self.kinematics.pose(self._q, arm)).within_tolerance
                    ),
                )
                measured = residual(*self.kinematics.pose(self._q, arm))
        result.update(
            position_error_m=round(measured.position_error_m, 5),
            rotation_error_rad=round(measured.rotation_error_rad, 4),
        )
        return ToolResult(data=result)

    def set_gripper(self, opening: float, arm: str | None = None) -> ToolResult:
        """Drive the calibrated gripper without changing the other joints."""
        if self.kinematics is None:
            return ToolResult(
                data={"status": "error", "error": "Gripper calibration unavailable"}
            )
        hold = np.clip(self._q, self._lower, self._upper)
        target = self.kinematics.gripper(hold, arm, opening)
        result = self._drive(
            target,
            lambda: abs(self.kinematics.opening(self._q, arm) - opening) <= 0.05,
        )
        result["opening_error"] = round(
            abs(self.kinematics.opening(self._q, arm) - opening), 3
        )
        return ToolResult(data=result)
