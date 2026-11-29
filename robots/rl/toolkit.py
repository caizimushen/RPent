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

"""Unified RL toolkit, ordered action batches, and SFT prompt rendering."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from robots.rl.envs import get_env_spec, primitive_owner
from robots.rl.geometry import NATIVE_SIZE
from robots.rl.perception import RecordedPerception
from robots.rl.units import (
    CENTIMETERS,
    EPISODE_CONTRACT_VERSION,
    argument_hint,
    default_image_size,
    publish_tool_schema,
    strict_tool,
    validate_relations,
)
from rpent.dashboard.events import DashboardEventSink, NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import Tool, ToolResult, tool
from rpent.tools.toolkit import ToolCancelled, Toolkit
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

Vector3 = Annotated[list[float], Field(min_length=3, max_length=3)]


class MoveAction(BaseModel):
    """One absolute grasp TCP target; omitted parts keep measured values."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "anyOf": [
                {"required": ["xyz"], "properties": {"xyz": {"type": "array"}}},
                {
                    "required": ["orientation_rpy"],
                    "properties": {"orientation_rpy": {"type": "array"}},
                },
            ]
        },
    )
    action: Literal["move_to"]
    xyz: Vector3 | None = Field(
        default=None,
        description="Absolute grasp TCP xyz in the selected world frame, metres.",
    )
    orientation_rpy: Vector3 | None = Field(
        default=None,
        description="Absolute grasp TCP fixed-axis XYZ roll,pitch,yaw, radians; Rz@Ry@Rx.",
    )

    @model_validator(mode="after")
    def require_target(self):
        if self.xyz is None and self.orientation_rpy is None:
            raise ValueError("move_to needs xyz, orientation_rpy, or both")
        return self


class GripperAction(BaseModel):
    """One normalized gripper target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["set_gripper"]
    opening: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="0 closed, 1 fully open; contact is not proof of grasp.",
        ),
    ]


class ArmMove(MoveAction):
    arm: Literal["left", "right"]


class ArmGripper(GripperAction):
    arm: Literal["left", "right"]


class BaseMove(BaseModel):
    """Drive the chassis at a bounded local velocity, then stop."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_base"]
    vx: Annotated[float, Field(ge=-0.35, le=0.35, description="Forward speed in m/s.")]
    vy: Annotated[float, Field(ge=-0.35, le=0.35, description="Leftward speed in m/s.")]
    yaw_rate: Annotated[
        float, Field(ge=-0.5, le=0.5, description="Counterclockwise speed in rad/s.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=2)]


class LiftMove(BaseModel):
    """Move only the arm mounting lift."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_lift"]
    delta_m: Annotated[
        float, Field(ge=-0.25, le=0.25, description="Relative lift height in metres.")
    ]
    duration_s: Annotated[float, Field(ge=0.1, le=5)] = 3


Action = Annotated[MoveAction | GripperAction, Field(discriminator="action")]
ArmAction = Annotated[ArmMove | ArmGripper, Field(discriminator="action")]
MobileAction = Annotated[
    MoveAction | GripperAction | BaseMove | LiftMove, Field(discriminator="action")
]


def _compact_action_result(
    index: int, action: str, full: Mapping[str, Any]
) -> dict[str, Any]:
    """Keep only per-action incremental outcomes and errors; omit full robot state."""
    item: dict[str, Any] = {
        "index": index,
        "action": action,
        "status": full.get("status", "error"),
    }
    for key in (
        "arm",
        "reason",
        "error",
        "state_stale",
        "env_steps",
        "env_steps_consumed",
        "largest_residual",
        "ik_position_error_m",
        "ik_rotation_error_rad",
        "position_error_m",
        "rotation_error_rad",
        "opening_error",
        "displacement_initial_base_m",
        "yaw_change_rad",
        "mount_height_change_m",
        "translation_error_m",
        "height_error_m",
        "step",
    ):
        val = full.get(key)
        if val is not None:
            item[key] = val
    if "grasp_status" in full:
        item["grasp_status"] = full["grasp_status"]
        item["opening"] = full["opening"]
    return item


_GRIPPER_NON_BLOCKING_PARTIAL_REASONS = frozenset(
    {"blocked", "opening_differs", "binary_gripper"}
)


class ActionBatch:
    """Execute 1..K physical actions strictly in order."""

    def __init__(self, toolkit: RLToolkit | None):
        self.toolkit = toolkit

    @tool
    def execute_actions(
        self,
        actions: Annotated[list[Action], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch without an extra view_env turn. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"wrist"}.

        Args:
            actions: Ordered list, at most the configured K; each item is move_to with xyz/orientation_rpy or set_gripper with opening. Omitted move targets keep the state measured at that item's start. The list contains only physical actions.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)

    def _execute_actions(
        self, actions: Sequence[BaseModel], *, observe: str = "none"
    ) -> ToolResult:
        tk = self.toolkit
        assert tk is not None
        results, reason, stopped_at = [], None, None
        tk.workflow_stats["batch_calls"] = tk.workflow_stats.get("batch_calls", 0) + 1
        for index, item in enumerate(actions):
            tk.raise_if_cancelled()
            if tk._primitives.ended:
                if tk.environment == "robouniverse":
                    reason = (
                        "infrastructure_error"
                        if tk.infrastructure_error is not None
                        else ("truncated" if tk.truncated else "terminated")
                    )
                else:
                    reason = "terminated" if tk.solved() else "truncated"
                break
            command = item.model_dump(exclude_none=True)
            name = command.pop("action")
            begin = time.perf_counter()
            start_version = tk.frame_version()
            try:
                start_version = tk.frame_version(refresh=True)
                native = getattr(tk._primitives, name)(**command)
                result = tk.get_env_state(
                    command={"action": name, **command},
                    result=native.to_dict(),
                    elapsed_s=time.perf_counter() - begin,
                    start_frame_version=start_version,
                )
            except ToolCancelled:
                raise
            except Exception as exc:
                logger.exception("Native action %s failed", name)
                tk.action_error = {"action": name, "message": str(exc)}
                if tk.environment == "robouniverse":
                    tk._primitives.infrastructure_error = tk.action_error
                tk._primitives._save_artifact(
                    "infrastructure_error.json", tk.action_error, None
                )
                result = ToolResult(
                    data={
                        "status": "error",
                        "error": "native action outcome is uncertain",
                        "step": tk._primitives.latest_step,
                        "state_stale": True,
                        "start_frame_version": start_version,
                    }
                )
            tk.workflow_stats["atomic_actions"] = (
                tk.workflow_stats.get("atomic_actions", 0) + 1
            )
            results.append(_compact_action_result(index, name, result.data))
            stopped_at = index
            if result.data.get("terminated") or result.data.get("truncated"):
                reason = "terminated" if result.data.get("terminated") else "truncated"
            elif result.data.get("status") == "error":
                reason = (
                    result.data.get("error") or result.data.get("reason") or "error"
                )
            elif result.data.get("status") == "partial":
                partial_reason = result.data.get("reason")
                if not (
                    name == "set_gripper"
                    and partial_reason in _GRIPPER_NON_BLOCKING_PARTIAL_REASONS
                ):
                    reason = partial_reason or result.data.get("error") or "partial"
            if reason is not None:
                break
        if reason is not None:
            tk.workflow_stats["batch_pauses"] = (
                tk.workflow_stats.get("batch_pauses", 0) + 1
            )
        final_step = tk._primitives.latest_step
        final_state = (
            {"step": final_step, **tk._primitives.latest_snapshot.state}
            if tk.infrastructure_error is not None
            else {"step": final_step, **tk._robot_state()}
        )
        data: dict[str, Any] = {
            "status": "completed" if reason is None else "stopped",
            "results": results,
            "executed_count": len(results),
            "stopped_at": stopped_at,
            "stop_reason": reason,
            "final_state": final_state,
        }
        obs_images: list[bytes] = []
        if (
            observe != "none"
            and tk.infrastructure_error is None
            and not tk._primitives.ended
            and not final_state.get("terminated")
            and not final_state.get("truncated")
        ):
            obs_step = tk._primitives.latest_step
            obs_images, summaries = tk._collect_views(observe, obs_step)
            data["observation"] = {
                "step": obs_step,
                "camera": observe,
                "images": summaries,
            }
        return ToolResult(data=data, images=obs_images)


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


class PositionMoveAction(BaseModel):
    """Translate the TCP with a fixed wrist orientation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    action: Literal["move_to"]
    xyz: Vector3 = Field(
        description="Absolute grasp TCP xyz in the selected world frame, metres."
    )


PositionAction = Annotated[
    PositionMoveAction | GripperAction, Field(discriminator="action")
]


class PositionActionBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[PositionAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to/set_gripper actions strictly in list order. The entire list is validated before any movement. Each item finishes and is measured before the next begins. Stop immediately on native success, truncation, error, motion partial or gripper timeout; set_gripper contact partial (blocked/opening_differs/binary_gripper) is recorded and continues to the next item (e.g. lifting). Returns compact per-item outcomes, executed_count, zero-based stopped_at, stop_reason and final_state. Set observe to a camera name or "all" to capture RGB immediately after the batch, or use view_env without moving. Example: {"actions":[{"action":"move_to","xyz":[0.1,0,0.3]},{"action":"set_gripper","opening":0}],"observe":"gripperPOV"}.

        Args:
            actions: Ordered list, at most the configured K; each item is move_to with xyz only (fixed wrist orientation) or set_gripper with opening from 0 to 1. The list contains only physical actions.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


class DualArmBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[ArmAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K actions strictly in order. Each move_to or set_gripper names one left or right arm. The other arm holds its last target. Read the compact per-item results and final_state; motion partial, gripper timeout, error, native success or truncation stops the remaining list, while set_gripper contact partial (blocked/opening_differs/binary_gripper) continues to the next item. Set observe to a camera name or "all" to capture RGB after the batch (default "none").

        Args:
            actions: Ordered list, at most the configured K; each item specifies arm ("left" or "right").
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


class MobileBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MobileAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K ordered move_base, move_lift, move_to or set_gripper items. Each item controls one component. An arm target uses the selected coordinate convention at the start of its item. In general coordinates the mount follows the base and lift; supply the target for the frame after each preceding item. Motion partial, gripper timeout, error, success or truncation stops the remaining list, while set_gripper contact partial (blocked/opening_differs/binary_gripper) continues to the next item. Set observe to a camera name or "all" to capture RGB after the batch (default "none").

        Args:
            actions: Ordered list, at most the configured K.
            observe: Optional post-batch camera capture ("none", "all", or one declared camera name). Defaults to "none".
        """
        return self._execute_actions(actions, observe=observe)


def system_prompt(variables: Mapping[str, object] | None = None) -> str:
    """Render the SFT robot system prompt in its published action units."""
    variables = variables or {}
    environment = str(variables.get("environment", "libero"))
    prompts = Path(__file__).parent / "prompts"
    reasoning_guidance = "Reason briefly about the next decision using observations, not hypothetical completed actions."
    cartesian = bool(variables.get("robouniverse_cartesian"))
    if environment == "robouniverse":
        contract = (prompts / "robouniverse_general.md").read_text()
        if cartesian:
            controls = (
                "Use move_to with absolute TCP xyz in the general frame and absolute "
                "fixed-axis XYZ orientation_rpy in radians. Positions use metres. "
                "Z is up. Use set_gripper with opening 0 closed to 1 open. "
                "On a two-arm task name left or right to select the arm."
            )
        else:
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
        if variables.get("confirm_finish"):
            controls += (
                " Your first finish returns a fresh overview. Inspect it and either "
                "continue moving or call finish again to submit the observed state."
            )
        sections = [contract.replace("{motion_contract}", controls).strip()]
    else:
        names = ("general.md", f"{environment}_general.md", "episode.md")
        sections = [(prompts / name).read_text().strip() for name in names]
        reasoning_guidance += (
            " Do not write out lengthy manual rotation-matrix derivations or repeated geometric algebra in a single turn; "
            "instead issue a safe, small corrective action and refine from the measured observation."
        )
    if not variables.get("reasoning", True):
        sections[-1] = sections[-1].replace(
            reasoning_guidance,
            "Call the next tool directly without reasoning or explanatory text.",
        )
    limit = variables.get("max_actions_per_call", 3)
    action_lines = [
        f"Batch limit: execute_actions accepts 1 to {limit} ordered physical items per call. "
        "The coordinates block is provided at episode start and whenever frame_version changes.",
    ]
    if environment == "robouniverse":
        action_lines.extend(
            (
                "Set observe to none (the default), all, or a listed camera.",
                "Read each measured outcome and final_state. A partial result, error, "
                "or terminal verdict stops the remaining items.",
                "If older images are removed from the conversation, request a fresh view.",
            )
        )
    elif variables.get("include_jaw_mm", False):
        action_lines.append(
            "jaw_mm reports the measured physical inner clearance between the two gripper pads in millimetres; "
            "compare it with object size_xyz_cm to help judge whether an object is held."
        )
    sections.append(" ".join(action_lines))
    prompt = "\n\n".join(sections)
    if environment == "robouniverse" and not cartesian:
        return prompt
    return CENTIMETERS.description(prompt, strip_examples=False)


def user_prompt(variables: Mapping[str, object] | None = None) -> str:
    """Introduce the task and initial measured state."""
    return "The task and the measured initial state follow."


def render_prompts(
    environment: str,
    *,
    reasoning: bool = True,
    max_actions_per_call: int = 3,
    include_jaw_mm: bool = False,
    robouniverse_cartesian: bool = False,
    joint_target_ticks: int = 1,
    confirm_finish: bool = False,
) -> tuple[str, str]:
    """Return ``(system_prompt, user_message)`` for an RL episode."""
    variables = {
        "environment": environment,
        "reasoning": reasoning,
        "max_actions_per_call": max_actions_per_call,
        "include_jaw_mm": include_jaw_mm,
        "robouniverse_cartesian": robouniverse_cartesian,
        "joint_target_ticks": joint_target_ticks,
        "confirm_finish": confirm_finish,
    }
    return system_prompt(variables), user_prompt(variables)


_ACTION_BATCH_BY_KIND: dict[str, type[ActionBatch]] = {
    "single_arm": ActionBatch,
    "position_only": PositionActionBatch,
    "dual_arm": DualArmBatch,
    "mobile": MobileBatch,
    "dynamic": ActionBatch,
}


def episode_tools(
    toolkit: RLToolkit | None,
    environment: str,
    max_actions: int = 3,
    perception: RecordedPerception | None = None,
) -> list[Tool]:
    """Build the model-facing tool declarations for ``environment``."""
    spec = get_env_spec(environment)
    owner = RecordedPerception if perception is None else perception
    primitives_cls = primitive_owner(environment)
    profile = getattr(primitives_cls, "tool_profile", None)
    if profile is not None:
        batch, camera_groups = profile(toolkit, perception)
    else:
        batch_type = _ACTION_BATCH_BY_KIND[spec.action_kind]
        batch = batch_type(toolkit).execute_actions
        camera_groups = (spec.cameras,) * 3
    schema = batch.input_schema
    schema["properties"]["actions"]["maxItems"] = max_actions
    batch = replace(
        batch,
        _input_schema=schema,
        description=batch.description.replace("1..K", f"1..{max_actions}"),
    )
    perception_tools = zip(
        (owner.view_env, owner.segment, owner.back_project), camera_groups, strict=True
    )
    declarations = [(decl, cameras) for decl, cameras in perception_tools if cameras]
    publisher = publish_tool_schema
    if environment == "robouniverse":
        robouniverse_owner = primitives_cls if perception is None else perception
        declarations.append((robouniverse_owner.finish, ()))
        if getattr(perception, "kinematics", None) is None:
            publisher = strict_tool
    return [
        publisher(decl, cameras=cameras)
        for decl, cameras in (*declarations, (batch, camera_groups[0]))
    ]


def openai_tool_schemas(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Serialize tool declarations to OpenAI function-calling schema dicts."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


class RLToolkit(Toolkit):
    """Unified toolkit over the supported simulators (fast in-memory or disk-audited)."""

    planner_builtin_tools = False
    api_environment_context = False

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        environment: str = "libero",
        output_dir: Path | str | None = None,
        record_artifacts: bool = False,
        dashboard_events: DashboardEventSink | None = None,
        memory: MemoryManager | None = None,
        image_size: int | None = None,
        max_actions_per_call: int = 3,
        reasoning: bool = True,
        include_jaw_mm: bool = False,
    ) -> None:
        self.environment = environment
        self._env_spec = get_env_spec(environment)
        self.reasoning = reasoning
        self.max_actions_per_call = max_actions_per_call
        resolved_image_size = (
            default_image_size(environment) if image_size is None else int(image_size)
        )
        self.image_size = resolved_image_size
        self.include_jaw_mm = bool(include_jaw_mm)
        self._last_sent_frame_version: int | None = None
        self.record_artifacts = record_artifacts and output_dir is not None
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.workflow_stats: dict[str, Any] = {"perception_seconds": 0.0}
        self._started = time.perf_counter()
        self._native_success_seconds: float | None = None
        state = EnvState(self.output_dir) if self.record_artifacts else None
        super().__init__(
            dashboard_events=dashboard_events or NullDashboardEventSink(),
            state=state,
            memory=memory,
        )
        self._images_sent = 0
        self._images_lock = threading.Lock()
        self.action_error: dict[str, Any] | None = None
        if environment == "robouniverse":
            runtime_kwargs = {**runtime_kwargs, "image_size": resolved_image_size}
        self._primitives: RecordedPerception = primitive_owner(environment)(
            state=state,
            check_cancelled=self.raise_if_cancelled,
            record_artifacts=self.record_artifacts,
            **runtime_kwargs,
        )
        if resolved_image_size is not None and (
            self._env_spec.resize_policy == "always"
            or (
                self._env_spec.resize_policy == "non_native"
                and resolved_image_size != NATIVE_SIZE
            )
        ):
            self._primitives.display_size = resolved_image_size
        self._task = self._primitives.env.get_task_language()
        record = self._primitives.record_observation()
        if record is not None:
            self._publish_step(record)
        self._recorded_env_steps = 0
        self.add_tools(
            episode_tools(
                self,
                environment,
                max_actions_per_call,
                perception=self._primitives,
            )
        )

    def _register_common_tools(self) -> None:
        """Register no filesystem tools; rollouts use only robot tools."""

    def frame_version(self, *, refresh: bool = False) -> int:
        if refresh and self._env_spec.refresh_coords_before_action:
            refresh_fn = getattr(self._primitives, "refresh_coordinates", None)
            if callable(refresh_fn):
                refresh_fn()
            elif hasattr(self._primitives, "_refresh_coordinates"):
                self._primitives._refresh_coordinates()  # type: ignore[attr-defined]
        return getattr(getattr(self._primitives, "coordinates", None), "version", 0)

    @property
    def robouniverse_cartesian(self) -> bool:
        """Return whether this RoboUniverse case has an operator calibration."""
        return (
            self.environment == "robouniverse"
            and self._primitives.kinematics is not None
        )

    def _model_feedback(self, result: ToolResult) -> ToolResult:
        native_joints = (
            self.environment == "robouniverse" and not self.robouniverse_cartesian
        )
        if not native_joints:
            result.data = CENTIMETERS.payload(result.data)
            result.data.pop("position_unit", None)
        current_version = self.frame_version()
        if self._last_sent_frame_version != current_version:
            if native_joints:
                result.data["coordinates"] = self._primitives.coordinate_description()
            else:
                result.data["coordinates"] = CENTIMETERS.payload(
                    self._primitives.coordinates.description()
                )
                result.data["position_unit"] = "cm"
            self._last_sent_frame_version = current_version
        return result

    def _robot_state(self) -> dict[str, Any]:
        raw_state = self._primitives.model_robot_state()
        state = {**raw_state, **self._primitives.terminal_flags(raw_state)}
        if self.include_jaw_mm:
            jaw_fn = getattr(self._primitives, "jaw_mm", None)
            if callable(jaw_fn):
                jaw = jaw_fn()
                if isinstance(jaw, Mapping):
                    for arm, value in jaw.items():
                        if isinstance(state.get(arm), Mapping):
                            state[arm] = {
                                **state[arm],
                                "jaw_mm": round(float(value), 1),
                            }
                elif jaw is not None:
                    state["jaw_mm"] = round(float(jaw), 1)
                    state.pop("finger_gap_m", None)
        else:
            state.pop("jaw_mm", None)
            for arm in ("left", "right"):
                if isinstance(state.get(arm), Mapping) and "jaw_mm" in state[arm]:
                    arm_state = dict(state[arm])
                    arm_state.pop("jaw_mm", None)
                    state[arm] = arm_state
        return state

    def _collect_views(
        self, camera: str, step: int
    ) -> tuple[list[bytes], list[dict[str, Any]]]:
        names = self._primitives.cameras if camera == "all" else (camera,)
        images: list[bytes] = []
        summaries: list[dict[str, Any]] = []
        for name in names:
            _, _, cap, _, displayed, metadata = self._primitives._query_view(name, step)
            images.append(cap.annotated_png(displayed))
            summaries.append({"camera": name, "size": metadata["size"]})
        return images, summaries

    def initial_observation(self) -> ToolResult:
        """Return the task, measured initial state, and step=0 camera views."""
        self._started = time.perf_counter()
        step = self._primitives.latest_step
        images, summaries = self._collect_views("all", step)
        obs = ToolResult(
            data={
                "task": self._task,
                "state": {"step": step, **self._robot_state()},
                "images": summaries,
            },
            images=images,
        )
        obs = self._model_feedback(obs)
        self._count_images(obs)
        return obs

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        started = time.perf_counter()
        declaration = self._tools.get(name)
        if declaration is None:
            return super().execute_tool(name, input_dict)
        try:
            parameters = declaration.validate_arguments(input_dict)
            arguments = {
                field: getattr(parameters, field)
                for field in type(parameters).model_fields
            }
            if name == "execute_actions":
                observe = arguments.get("observe", "none")
                allowed = ("none", "all", *self._primitives.cameras)
                if not isinstance(observe, str) or observe not in allowed:
                    raise ValueError(f"observe must be one of {list(allowed)}")
            validate_relations(name, arguments)
        except (ValueError, TypeError) as exc:
            return ToolResult(
                data={"error": str(exc)},
                model_text=(
                    f"Invalid {name} arguments: {exc}. "
                    f"{argument_hint(name, self.environment)} "
                    "No tool executed; correct the arguments and try again."
                ),
            )
        result = self._execute_validated(declaration, input_dict, arguments)
        if self.solved() and self._native_success_seconds is None:
            self._native_success_seconds = time.perf_counter() - self._started
        elapsed = time.perf_counter() - started
        timings = self.workflow_stats.setdefault("tool_seconds_by_name", {})
        timings[name] = timings.get(name, 0.0) + elapsed
        if name in {"segment", "back_project"}:
            self.workflow_stats["perception_seconds"] += elapsed
        result = self._model_feedback(result)
        self._count_images(result)
        return result

    def _count_images(self, result: ToolResult) -> None:
        with self._images_lock:
            self._images_sent += len(result.images)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
        start_frame_version: int | None = None,
    ) -> ToolResult:
        if command["action"] == "execute_actions":
            return ToolResult(data=result)
        if self.infrastructure_error is not None:
            return ToolResult(
                data={
                    **result,
                    "status": "error",
                    "error": "native action outcome is uncertain",
                    "state_stale": True,
                    "start_frame_version": start_frame_version,
                    "step": self._primitives.latest_step,
                }
            )
        advanced = self._primitives.env_steps > self._recorded_env_steps
        step = (
            self._primitives.latest_step + 1
            if advanced
            else self._primitives.latest_step
        )
        if "error" in result:
            data: dict[str, Any] = {"status": "error", "error": result["error"]}
        else:
            data = {"status": result["status"]}
            if "reason" in result:
                data["reason"] = result["reason"]
        if self._env_spec.merge_action_result_fields:
            data.update(result)
        for key in (
            "position_error_m",
            "rotation_error_rad",
            "opening_error",
            "env_steps",
        ):
            if key in result:
                data[key] = result[key]
        data["step"] = step
        if advanced or data["status"] != "error":
            data.update(self._robot_state())
        data["start_frame_version"] = start_frame_version
        data["frame_version"] = self.frame_version()
        if advanced:
            capture_started = time.perf_counter()
            record = self._primitives.record_observation(
                command=command, result=data, elapsed_s=elapsed_s
            )
            if record is not None:
                self._publish_step(record)
            self.workflow_stats["observation_capture_seconds"] = (
                self.workflow_stats.get("observation_capture_seconds", 0.0)
                + time.perf_counter()
                - capture_started
            )
            self._recorded_env_steps = self._primitives.env_steps
        return ToolResult(data=data)

    def finalize_robouniverse(self) -> ToolResult:
        """Grade the current native state when the evaluator ends a RoboUniverse episode."""
        return self._primitives.finish_now()

    def solved(self) -> bool:
        return self._primitives.native_success()

    @property
    def truncated(self) -> bool:
        return bool(self._primitives.latest_snapshot.truncated)

    @property
    def infrastructure_error(self) -> dict[str, Any] | None:
        return self._primitives.infrastructure_error or self.action_error

    @property
    def sam3_service_errors(self) -> list[dict[str, Any]]:
        return self._primitives.sam3_service_errors

    def completion_result(self) -> dict[str, Any] | None:
        if self.infrastructure_error is not None:
            return {"status": "error", "reason": "infrastructure_error"}
        if self._primitives.ended:
            return {
                "status": "completed",
                "success": self.solved(),
                "truncated": self.truncated,
            }
        return None

    def close(self) -> None:
        super().close()
        if self.record_artifacts and self._state is not None:
            if self._primitives.frames:
                self._state.save(
                    "episode.mp4", self._primitives.frames, step=None, fps=20
                )
            contract: dict[str, Any] = {
                "position_unit": "cm",
                "coordinate_contract": "episode_coordinates_v2",
            }
            if self.environment == "robouniverse":
                if not self.robouniverse_cartesian:
                    contract = {"coordinate_contract": "joint_position_target"}
                contract.update(
                    joint_target_ticks=self._primitives.joint_target_ticks,
                    confirm_finish=self._primitives.confirm_finish,
                )
            self._state.save(
                "rollout.json",
                {
                    **contract,
                    "episode_contract_version": EPISODE_CONTRACT_VERSION,
                    "reasoning": self.reasoning,
                    "image_size": self.image_size,
                    "max_actions_per_call": self.max_actions_per_call,
                    "native_success_seconds": self._native_success_seconds,
                    **self.workflow_stats,
                    "images_sent": self._images_sent,
                    "env_steps": self._primitives.env_steps,
                    "observations": self._primitives.latest_step + 1,
                },
                step=None,
            )
