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
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from robots.rl.envs import CAMERAS
from robots.rl.perception import RecordedPerception
from robots.rl.toolkit import ActionBatch, DualArmBatch
from robots.rl.units import CENTIMETERS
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


class JointPositionsAction(BaseModel):
    """A single command in a RoboUniverse case's native joint order and units."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["set_joint_positions"]
    positions: Annotated[list[float], Field(min_length=9, max_length=16)]


class JointActionBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[JointPositionsAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Apply 1..K joint targets in order. Supply every joint in the initial state's order, units and bounds. Read the measured final_state. A partial, error or terminal result stops the batch. Use observe for post-batch external, wrist or all views."""
        assert self.toolkit is not None
        primitives = self.toolkit._primitives
        try:
            for action in actions:
                primitives.validate_joint_positions(action.positions)
        except ValueError as exc:
            return ToolResult(
                data={"status": "error", "error": str(exc), "executed_count": 0}
            )
        return self._execute_actions(actions, observe=observe)


class RoboUniverseRLPrimitives(RecordedPerception):
    """Bridge one official RoboUniverse episode to RPent tools."""

    cameras = CAMERAS["robouniverse"]
    native_joint_actions = True
    rgb_only_segmentation = True

    @staticmethod
    def render_system_prompt(variables: Mapping[str, object]) -> str:
        """Describe the active control space and the episode verifier."""
        contract = (
            Path(__file__).parent.parent / "prompts" / "robouniverse_general.md"
        ).read_text()
        native_joints = variables.get("native_joint_actions", True)
        if native_joints:
            ticks = variables.get("joint_target_ticks", 1)
            timing = (
                "Each item advances one native control tick."
                if ticks == 1
                else f"Each item holds its target for up to {ticks} native ticks. "
                "If tracking stops short, inspect the reported joint residual before moving again."
            )
            controls = (
                "Use set_joint_positions with every joint in the listed order. "
                "Follow joint_units (rad or m) and the action limits in the initial state. "
                f"{timing}"
            )
        else:
            controls = (
                "Use move_to with absolute TCP xyz in the general frame and absolute "
                "fixed-axis XYZ orientation_rpy in radians. Positions use metres. "
                "Z is up. Use set_gripper with opening 0 closed to 1 open. "
                "On a two-arm task name left or right to select the arm."
            )
        if variables.get("confirm_finish"):
            controls += (
                " Your first finish returns a fresh overview. Inspect it and either "
                "continue moving or call finish again to submit the observed state."
            )
        prompt = contract.replace("{motion_contract}", controls).strip()
        if not variables.get("reasoning", True):
            prompt = prompt.replace(
                "Reason briefly about the next decision using observations, not hypothetical completed actions.",
                "Call the next tool directly without reasoning or explanatory text.",
            )
        limit = variables.get("max_actions_per_call", 3)
        prompt += (
            f"\n\nBatch limit: execute_actions accepts 1 to {limit} ordered physical items per call. "
            "The coordinates block is provided at episode start and whenever frame_version changes. "
            "Set observe to none (the default), all, or a listed camera. "
            "Read each measured outcome and final_state. A partial result, error, "
            "or terminal verdict stops the remaining items. "
            "If older images are removed from the conversation, request a fresh view."
        )
        return (
            prompt
            if native_joints
            else CENTIMETERS.description(prompt, strip_examples=False)
        )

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
        segmentation_cameras = (
            cls.cameras
            if perception is not None and perception._sam3 is not None
            else ()
        )
        return batch, (cls.cameras, segmentation_cameras, ())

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
        self._obs = env.get_obs()
        self._accept_observation(self._obs, expected_step=0)
        self.kinematics = self._load_calibration(meta, self._q)
        self.native_joint_actions = self.kinematics is None
        if self.kinematics is not None:
            self.coordinates = self.kinematics.frame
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
    def _load_calibration(meta: dict[str, Any], joints: np.ndarray):
        control_space = meta.get("control_space", "auto")
        if control_space == "joints":
            return None
        from robots.rl.robouniverse.kinematics import RoboUniverseKinematics

        directory = os.environ.get("ROBOUNIVERSE_KINEMATICS_DIR")
        case = meta["case"]
        if directory:
            if not case or Path(case).name != case or case in {".", ".."}:
                raise ValueError("Invalid RoboUniverse case ID for calibration")
            path = Path(directory) / f"{case}.json"
            if path.is_file():
                return RoboUniverseKinematics.from_config(path, meta)
        calibration = RoboUniverseKinematics.from_default(meta, joints)
        if calibration is None and control_space == "cartesian":
            raise ValueError(
                f"Case {case!r} needs verified Cartesian calibration. "
                "Provide an override in ROBOUNIVERSE_KINEMATICS_DIR."
            )
        return calibration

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

    def episode_options(self) -> dict[str, Any]:
        return {
            "joint_target_ticks": self.joint_target_ticks,
            "confirm_finish": self.confirm_finish,
        }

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
            "env_steps": self.env_steps,
            "max_episode_steps": self._max_episode_steps,
            "terminated": self.native_success(),
            "truncated": self._truncated,
        }
        if self.kinematics is None:
            result.update(
                joint_position=self._q.tolist(),
                joint_names=self._joint_names,
                joint_units=self._joint_units,
            )
            if self.env_steps == 0:
                result.update(
                    action_lower=self._lower.tolist(), action_upper=self._upper.tolist()
                )
            return result

        arms = {}
        for arm in self.kinematics.arms:
            xyz, rpy = self.kinematics.pose(self._q, arm)
            arms[arm] = {
                "pose": {
                    "xyz": [round(float(value), 4) for value in xyz],
                    "orientation_rpy": [round(float(value), 3) for value in rpy],
                },
                "opening": round(float(self.kinematics.opening(self._q, arm)), 3),
            }
        if len(arms) == 1:
            result.update(next(iter(arms.values())))
        else:
            result.update(arms)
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

    def _drive(
        self,
        target: np.ndarray,
        reached: Callable[[], bool],
        *,
        opening_settled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        self.validate_joint_positions(target)
        start_step = self.env_steps
        settled = False
        for _ in range(25):
            if self.ended or reached():
                break
            self._step_target(target)
            if opening_settled is not None and opening_settled():
                settled = True
                break
        result: dict[str, Any] = {"env_steps_consumed": self.env_steps - start_step}
        if reached():
            result["status"] = "reached"
        else:
            if self.ended:
                reason = "episode_ended"
            else:
                reason = "opening_differs" if settled else "target_unreached"
            result.update(status="partial", reason=reason)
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

        def residual(position: np.ndarray, orientation: np.ndarray) -> PoseResidual:
            measured_xyz, measured_rpy = self.kinematics.pose(self._q, arm)
            error_rotation = Rotation.from_euler(
                "xyz", orientation
            ).inv() * Rotation.from_euler("xyz", measured_rpy)
            return PoseResidual(
                float(np.linalg.norm(measured_xyz - position)),
                float(error_rotation.magnitude()),
            )

        measured = residual(goal_xyz, goal_rpy)
        result: dict[str, Any] = {"status": "reached", "env_steps_consumed": 0}
        if not measured.within_tolerance:
            try:
                hold = np.clip(self._q, self._lower, self._upper)
                targets = self.kinematics.waypoints(hold, arm, goal_xyz, goal_rpy)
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
                start_step = self.env_steps
                for index, (xyz_i, rpy_i, target) in enumerate(targets, start=1):
                    result = self._drive(
                        target, lambda: residual(xyz_i, rpy_i).within_tolerance
                    )
                    if result["status"] != "reached":
                        break
                    if self.ended and index < len(targets):
                        result.update(status="partial", reason="episode_ended")
                        break
                measured = residual(goal_xyz, goal_rpy)
                result["env_steps_consumed"] = self.env_steps - start_step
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
        initial = self.kinematics.opening(self._q, arm)
        samples = deque([initial], maxlen=5)

        def opening_settled() -> bool:
            samples.append(self.kinematics.opening(self._q, arm))
            return (
                len(samples) == samples.maxlen and max(samples) - min(samples) <= 0.002
            )

        result = self._drive(
            target,
            lambda: abs(self.kinematics.opening(self._q, arm) - opening) <= 0.05,
            opening_settled=opening_settled if opening < initial else None,
        )
        measured = self.kinematics.opening(self._q, arm)
        result.update(
            opening=round(measured, 3), opening_error=round(abs(measured - opening), 3)
        )
        return ToolResult(data=result)
