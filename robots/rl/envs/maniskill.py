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

"""Native ManiSkill manipulation episodes for the shared simulator pool."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from robots.rl.envs.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from robots.rl.geometry import (
    Coordinates,
    grasp_axes,
    mounting_calibration,
    world_from_depth,
)
from robots.rl.perception import RecordedPerception
from robots.rl.toolkit import ActionBatch, DualArmBatch, MoveAction
from robots.rl.units import CAMERAS
from rpent.tools import ToolResult, tool

# Planner instructions for the scored ManiSkill tasks.
TASK_DESCRIPTIONS = {
    "DrawSVG-v1": "Trace the given SVG outline on the canvas with a red line.",
    "DrawTriangle-v1": "Trace the triangular outline on the canvas with a red line.",
    "FMBAssembly1Easy-v1": "Fit the green bridge piece onto the red assembly board.",
    "LiftPegUpright-v1": "Stand the peg upright on the table.",
    "PegInsertionSide-v1": "Insert the orange end of the peg into the hole in the box.",
    "PickCube-v1": "Pick up the red cube and hold it at the target position.",
    "PickCubeSO100-v1": "Pick up the red cube and hold it at the target position.",
    "PickCubeWidowXAI-v1": "Pick up the red cube and hold it at the target position.",
    "PickSingleYCB-v1": "Pick up the object and hold it at the target position.",
    "PlaceSphere-v1": "Leave the sphere resting in the center of the shallow bin.",
    "PlugCharger-v1": "Plug the charger into the socket.",
    "PokeCube-v1": "Use the peg to push the red cube into the target region.",
    "PullCube-v1": "Pull the cube into the target region.",
    "PullCubeTool-v1": "Use the L-shaped tool to pull the distant cube within reach.",
    "PushCube-v1": "Push the cube across the table into the target region.",
    "PushT-v1": "Push the T-shaped block until it overlaps the matching target.",
    "RollBall-v1": "Roll the ball into the target region at the far end of the table.",
    "SO100GraspCube-v1": "Hold the cube off the table with the arm in its rest pose.",
    "StackCube-v1": "Stack the red cube on the green cube and leave it balanced there.",
    "StackPyramid-v1": "Build a pyramid with the red and green cubes side by side and the blue cube on top.",
    "TwoRobotPickCube-v1": "Use the two arms to bring the red cube to the target position.",
    "TwoRobotStackCube-v1": "Stack the blue cube on the green cube in the target region and release both cubes.",
}


class ToolTipBatch(ActionBatch):
    @tool
    def execute_actions(
        self,
        actions: Annotated[list[MoveAction], Field(min_length=1)],
        observe: str = "none",
    ) -> ToolResult:
        """Execute 1..K move_to commands for the fixed tool tip in order.

        Args:
            actions: Ordered target poses. Omitted components keep their measured values.
            observe: Request none, all, or a declared camera after the batch.
        """
        return self._execute_actions(actions, observe=observe)


def _unbatch(value):
    from mani_skill.utils import common

    return common.unbatch(common.to_numpy(value))


class LocalManiSkillEnv:
    """Own a single seeded native RGB-D episode."""

    def __init__(
        self,
        task_name: str,
        seed: int,
        max_episode_steps: int = 10000,
        render_device: int | None = None,
    ):
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401 - register native tasks
        from mani_skill.utils.registration import REGISTERED_ENVS

        self.env_id = "PickCube-v1" if task_name == "pick_cube" else task_name
        if self.env_id not in TASK_DESCRIPTIONS:
            raise ValueError(f"Unsupported ManiSkill task: {self.env_id}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        self.max_episode_steps = int(max_episode_steps)
        modes = REGISTERED_ENVS[self.env_id].cls.SUPPORTED_OBS_MODES
        obs_mode = (
            "rgbd" if "any_textures" in modes or "rgbd" in modes else "rgb+segmentation"
        )
        self.scene = gym.make(
            self.env_id,
            obs_mode=obs_mode,
            sim_backend="physx_cpu",
            render_backend="gpu" if render_device is None else f"cuda:{render_device}",
            max_episode_steps=self.max_episode_steps,
        )
        try:
            native = self.scene.unwrapped
            configs = {}
            for name, camera in native._sensor_configs.items():
                scale = 1024 / max(camera.width, camera.height)
                configs[name] = {
                    "width": round(camera.width * scale),
                    "height": round(camera.height * scale),
                }
                if camera.intrinsic is not None:
                    configs[name]["intrinsic"] = (
                        np.diag([scale, scale, 1]) @ camera.intrinsic
                    )
            native._custom_sensor_configs = configs
            obs, self.info = self.scene.reset(seed=seed, options={"reconfigure": True})
            self.obs = _unbatch(obs)
            self.last_info = {"init_state_id": seed}
            self.task_language = TASK_DESCRIPTIONS[self.env_id]
        except BaseException:
            self.scene.close()
            raise

    def get_task_language(self) -> str:
        return self.task_language

    def close(self) -> None:
        self.scene.close()


def transform(pose):
    """ManiSkill CPU poses have a leading environment dimension."""
    return np.asarray(pose.to_transformation_matrix(), dtype=float).reshape(4, 4)


def _index(link):
    return int(np.asarray(link.index).item())


def _so100_pad_edge(mesh, tip_in_jaw):
    """Slice the fingertip's inner contact face in the SO100 hinge plane."""
    from trimesh.intersections import mesh_plane
    from trimesh.proximity import closest_point_naive

    # Both URDF tip markers sit just inside their distal pad faces.
    _, _, (face,) = closest_point_naive(mesh, tip_in_jaw[None])
    pad = next(facet for facet in mesh.facets if face in facet)
    hinge_axis = [0, 0, 1]  # SO100's gripper joint in each jaw's local frame
    edge = mesh_plane(mesh, hinge_axis, tip_in_jaw, local_faces=pad).reshape(-1, 3)
    along = edge @ np.cross(mesh.face_normals[face], hinge_axis)
    return edge[[along.argmin(), along.argmax()]]


def _normalize_target(controller, target):
    space = controller._original_single_action_space
    return 2 * (target - space.low) / (space.high - space.low) - 1


class UnsupportedRobotPolicy(ValueError):
    """The registered robot lacks a public RPent action for this embodiment."""


class ManiSkillArm(CartesianServoMixin):
    def __init__(self, episode, agent):
        self.episode = episode
        self.agent = agent
        self._config = episode._config
        self.robot = agent.robot
        arm_names = getattr(agent, "arm_joint_names", ())
        if not arm_names:
            raise UnsupportedRobotPolicy(
                f"{episode.env_id}: {agent.uid} has no mapped arm for move_to"
            )
        gripper_names = getattr(agent, "gripper_joint_names", ())
        self.has_gripper = bool(gripper_names)
        if not self.has_gripper and agent.uid != "panda_stick":
            raise UnsupportedRobotPolicy(
                f"{episode.env_id}: {agent.uid} needs a gripper for set_gripper"
            )
        modes = agent.supported_control_modes
        mode = next(
            (m for m in ("pd_ee_pose", "pd_joint_pos") if m in modes),
            agent.control_mode,
        )
        agent.set_control_mode(mode)
        agent.controller.reset()
        ctrl = agent.controller
        self.parts = getattr(ctrl, "controllers", {"arm": ctrl})
        self.arm = self.parts["arm"]
        self.slices = {
            key: slice(*indices)
            for key, indices in getattr(
                ctrl, "action_mapping", {"arm": (0, agent.single_action_space.shape[0])}
            ).items()
        }
        self.joints = {j.name: j for j in self.robot.active_joints}
        self.arm_names = [n for n in arm_names if n not in gripper_names]
        self.mount = self.robot.root
        self.ee = getattr(self.arm, "ee_link", None)
        self.arm_slots = self.slices["arm"]
        self.arm_indices = None
        if self.ee is None:
            self.ee = getattr(agent, "tcp", None) or agent.finger1_link
            self.arm_indices = np.asarray(self.arm.active_joint_indices)
            space = self.arm.single_action_space
            self.arm_bounds = (space.low, space.high)
        if self.has_gripper or self.arm_indices is not None:
            self.pin = self.robot.create_pinocchio_model()
        self.arm_mask = np.array(
            [j.name in self.arm_names for j in self.robot.active_joints]
        )
        self.gripper = self.parts.get("gripper")
        if self.has_gripper:
            self._calibrate_gripper(gripper_names)
        else:
            self.tool_rotation = np.eye(3)
        self.opening_target = self._opening()
        self.last = self._hold_command()

    def _calibrate_gripper(self, names):
        """Compare fingertip separation at both physical limits using native FK."""
        gripper = self.gripper
        fingers = [
            getattr(self.agent, f"finger{i}_tip", None)
            or getattr(self.agent, f"finger{i}_link")
            for i in (1, 2)
        ]
        self.fingertips = fingers
        drive = names[0]
        if gripper is not None:
            controlled = np.asarray(
                getattr(gripper, "control_joint_indices", [0])
            ).reshape(-1)
            if len(controlled) != 1 or gripper.single_action_space.shape != (1,):
                raise UnsupportedRobotPolicy(
                    f"{self.agent.uid} needs independent finger actions"
                )
            drive = gripper.joints[int(controlled[0])].name
        self.finger_index = int(np.asarray(self.joints[drive].active_index).item())
        ends = np.asarray(self.robot.get_qlimits())[0, self.finger_index]
        if gripper is not None:
            space = getattr(
                gripper, "_original_single_action_space", gripper.single_action_space
            )
            ends = np.clip(ends, space.low, space.high)
        qpos = np.asarray(self.robot.get_qpos())[0].copy()
        gaps, axes = [], []
        for target in ends:
            qpos[self.finger_index] = target
            for name, relation in (
                getattr(getattr(gripper, "config", None), "mimic", {}) or {}
            ).items():
                idx = int(np.asarray(self.joints[name].active_index).item())
                qpos[idx] = target * relation.get("multiplier", 1) + relation.get(
                    "offset", 0
                )
            self.pin.compute_forward_kinematics(qpos)
            first, second = (self.pin.get_link_pose(_index(link)).p for link in fingers)
            tcp = self.pin.get_link_pose(_index(self.ee)).to_transformation_matrix()
            wrist = self.pin.get_link_pose(
                _index(self.joints[self.arm_names[-1]].child_link)
            ).p
            jaw = first - second
            gaps.append(np.linalg.norm(jaw))
            approach = (first + second) / 2 - wrist
            axes.append((tcp[:3, :3].T @ jaw, tcp[:3, :3].T @ approach))
        if ends[0] >= ends[1] or abs(gaps[1] - gaps[0]) < 1e-5:
            raise UnsupportedRobotPolicy(
                f"{self.agent.uid}: cannot calibrate parallel jaw travel"
            )
        opened = int(np.argmax(gaps))
        self.closed_position, self.open_position = ends[1 - opened], ends[opened]
        jaw, approach = axes[opened]
        jaw = jaw / np.linalg.norm(jaw)
        approach = approach - jaw * (jaw @ approach)
        self.tool_rotation = grasp_axes(jaw, approach)

    def jaw_mm(self):
        """Measure inner clearance between the opposing fingertip collision pads."""
        from mani_skill.utils.geometry.trimesh_utils import get_component_mesh

        if not hasattr(self, "_pad_meshes"):
            pad_meshes = []
            for tip in self.fingertips:
                link = tip
                mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                while mesh is None:
                    link = getattr(link.joint, "parent_link", None)
                    if link is None:
                        raise UnsupportedRobotPolicy(
                            f"{self.agent.uid}: no collision mesh for fingertip {tip.name}"
                        )
                    mesh = get_component_mesh(link._objs[0], to_world_frame=False)
                vertices = mesh.vertices
                if self.agent.uid == "so100":
                    marker = transform(link.pose.inv() * tip.pose)[:3, 3]
                    vertices = _so100_pad_edge(mesh, marker)
                pad_meshes.append((link, vertices))
            self._pad_meshes = pad_meshes
        points = []
        for link, vertices in self._pad_meshes:
            pose = transform(link.pose)
            points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
        if self.agent.uid == "so100":
            from scipy.optimize import lsq_linear

            # The pads rotate about a common hinge. Their physical gap is the
            # shortest distance between the two finite edges in its mid-plane.
            (a, b), (c, d) = points
            fit = lsq_linear(
                np.column_stack((b - a, c - d)), c - a, bounds=(0, 1), method="bvls"
            )
            return round(float(np.linalg.norm(fit.fun)) * 1000, 1)
        axis = self._tcp()[:3, :3] @ self.tool_rotation[:, 0]
        first, second = (v @ axis for v in points)
        gap = max(first.min() - second.max(), second.min() - first.max(), 0.0)
        return round(float(gap) * 1000, 1)

    def _opening(self):
        if not self.has_gripper:
            return None
        q = np.asarray(self.robot.get_qpos())[0, self.finger_index]
        travel = self.open_position - self.closed_position
        return float(np.clip((q - self.closed_position) / travel, 0, 1))

    def _tcp(self):
        pose = getattr(self.agent, "tcp_pose", None)
        return transform(self.ee.pose if pose is None else pose)

    def _measure_native(self):
        tcp = self._tcp()
        return Measurement(tcp[:3, 3], tcp[:3, :3], self._opening())

    @property
    def coordinates(self):
        return self.episode.coordinates

    @property
    def ended(self):
        return self.episode.ended

    def _ended_reason(self):
        return "terminated" if self.episode.terminated else "truncated"

    def _hold_command(self):
        command = np.zeros(self.agent.single_action_space.shape, dtype=np.float32)
        for name, component in self.parts.items():
            if (
                name not in {"arm", "gripper", "base"}
                and not component.config.use_delta
            ):
                command[self.slices[name]] = np.asarray(component.qpos)[0]
        if self.arm_indices is not None:
            command[self.arm_slots] = np.asarray(self.arm.qpos)[0]
        else:
            command[self.arm_slots] = self._cartesian_input(transform(self.ee.pose))
        self._command_gripper(command, self.opening_target)
        return command

    def _cartesian_input(self, world):
        ctrl = self.arm
        relative = np.linalg.solve(transform(ctrl.root_link.pose), world)
        if ctrl.config.use_delta:
            reference = transform(
                ctrl._target_pose if ctrl.config.use_target else ctrl.ee_pose_at_base
            )
            relative[:3, 3] -= reference[:3, 3]
            relative[:3, :3] = relative[:3, :3] @ reference[:3, :3].T
        if (
            ctrl.config.frame != "root_translation:root_aligned_body_rotation"
            or ctrl.config.normalize_action
        ):
            raise UnsupportedRobotPolicy(
                f"Unsupported native Cartesian convention for {self.agent.uid}"
            )
        return np.r_[
            relative[:3, 3], Rotation.from_matrix(relative[:3, :3]).as_euler("XYZ")
        ]

    def _bounded_pose_step(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ):
        """World-frame translation and rotation increments, plus unclipped errors."""
        position = xyz - current.xyz
        angle = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        return (
            _clip_norm(position, self._config.position_step_m),
            _clip_norm(angle, self._config.rotation_step_rad),
            float(np.linalg.norm(position)),
            float(np.linalg.norm(angle)),
        )

    def _pose_action(self, current, xyz, rotation):
        position, rotation_step, distance, angle = self._bounded_pose_step(
            current, xyz, rotation
        )
        target = np.eye(4)
        target[:3, 3] = current.xyz + position
        target[:3, :3] = (
            Rotation.from_rotvec(rotation_step).as_matrix() @ current.rotation
        )
        # SO100's grasp centre follows the moving jaw. Re-measure the link offset each step.
        link_target = target @ np.linalg.solve(self._tcp(), transform(self.ee.pose))
        command = self.last.copy()
        if self.arm_indices is None:
            command[self.arm_slots] = self._cartesian_input(link_target)
        else:
            command[self.arm_slots] = self._joint_target(link_target)
        self._command_gripper(command, self.opening_target)
        return command, distance, angle

    def _joint_target(self, link_target):
        import sapien

        goal = np.linalg.solve(transform(self.robot.root.pose), link_target)
        solution, _, _ = self.pin.compute_inverse_kinematics(
            _index(self.ee),
            sapien.Pose(goal),
            initial_qpos=np.asarray(self.robot.get_qpos())[0],
            active_qmask=self.arm_mask,
            max_iterations=100,
        )
        return np.clip(solution[self.arm_indices], *self.arm_bounds)

    def _command_gripper(self, action, opening):
        if opening is None:
            return
        self.opening_target = opening
        q = self.closed_position + opening * (self.open_position - self.closed_position)
        if self.gripper is None:
            # SO100 uses one combined joint-position controller.
            action[self.finger_index] = q
        else:
            ctrl = self.gripper
            if ctrl.config.normalize_action:
                q = _normalize_target(ctrl, q)
            action[self.slices["gripper"]] = q

    def _step(self, action):
        self.last = action
        self.episode.step_controllers()

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the native TCP, keeping omitted components at their measured values."""
        return self._run_move_to(xyz=xyz, orientation_rpy=orientation_rpy)

    def set_gripper(self, opening: float) -> ToolResult:
        """Change the jaw opening while holding the measured TCP pose."""
        if not self.has_gripper:
            raise UnsupportedRobotPolicy(f"{self.agent.uid} has no gripper")

        def _apply(
            action: np.ndarray, target_opening: float, _error: float, _within: bool
        ) -> None:
            self._command_gripper(action, target_opening)

        return self._run_set_gripper(opening, apply_gripper=_apply)


class ManiSkillRLPrimitives(RecordedPerception):
    """Drive the native arm through its pose controller."""

    defer_unrecorded_capture = True

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        return self._aspect_display_shape(native_shape)

    @staticmethod
    def tool_profile(toolkit, perception):
        """Select the shared action batch and cameras supported by this robot."""
        if perception is None:
            cameras = CAMERAS["maniskill"]
            return ActionBatch(toolkit).execute_actions, (cameras,) * 3
        capabilities = perception.tool_capabilities
        batch_type = DualArmBatch if capabilities["dual_arm"] else ActionBatch
        if not capabilities["gripper"]:
            batch_type = ToolTipBatch
        batch = batch_type(toolkit).execute_actions
        rgb = capabilities["rgb_cameras"]
        return batch, (
            rgb,
            rgb if capabilities["segment"] else (),
            capabilities["depth_cameras"],
        )

    def __init__(self, *, env: LocalManiSkillEnv, max_episode_steps: int, **kwargs):
        self._init_perception(
            env=env,
            max_episode_steps=env.max_episode_steps,
            **kwargs,
        )
        self._config = ControlConfig(position_step_m=0.07)
        self.env_id = env.env_id
        self._obs, self._info = env.obs, env.info
        sensors = self._obs.get("sensor_data", {})
        params = self._obs.get("sensor_param", {})
        self.cameras = tuple(name for name, data in sensors.items() if "rgb" in data)
        self.depth_cameras = tuple(
            name
            for name in self.cameras
            if {"intrinsic_cv", "extrinsic_cv"} <= params.get(name, {}).keys()
        )
        self.terminated = self.truncated = False
        native = self.env.scene.unwrapped
        group = getattr(native.agent, "agents_dict", None)
        self.agent_keys = None
        if group is not None:
            agents = {
                side: getattr(native, f"{side}_agent", None)
                for side in ("left", "right")
            }
            if len(group) != 2 or any(agent is None for agent in agents.values()):
                raise UnsupportedRobotPolicy(
                    f"{self.env_id} needs a physical arm mapping"
                )
            self.arms = {
                side: ManiSkillArm(self, agent) for side, agent in agents.items()
            }
            self.agent_keys = {
                side: next(key for key, member in group.items() if member is agent)
                for side, agent in agents.items()
            }
        else:
            self.arms = {"arm": ManiSkillArm(self, native.agent)}
        self.dual_arm = len(self.arms) == 2
        self.tool_capabilities = {
            "rgb_cameras": list(self.cameras),
            "depth_cameras": list(self.depth_cameras),
            "segment": bool(self.cameras) and self._sam3 is not None,
            "dual_arm": self.dual_arm,
            "gripper": all(arm.has_gripper for arm in self.arms.values()),
        }
        table = getattr(getattr(native, "table_scene", None), "table", None)
        mesh = table.get_first_collision_mesh() if table is not None else None
        self.surface_kind = "table" if mesh is not None else "floor"
        if mesh is None:
            ground = getattr(native, "ground", None)
            if ground is None:
                ground = native.scene.actors.get("ground")
            if ground is None:
                raise ValueError(f"Missing support surface in {self.env_id}")
            # SAPIEN represents infinite floors with a plane collision.
            body = ground._objs[0].find_component_by_type(
                __import__("sapien").physx.PhysxRigidStaticComponent
            )
            plane = next(
                shape
                for shape in body.collision_shapes
                if type(shape).__name__ == "PhysxCollisionShapePlane"
            )
            self.surface = (ground._objs[0].pose * plane.local_pose).p
        else:
            self.surface = mesh.bounds[1]
        self._refresh_coordinates()
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)

    @property
    def ended(self) -> bool:
        return self.terminated or self.truncated

    def native_success(self) -> bool:
        success = self._info.get("success")
        if success is None:
            raise ValueError(f"{self.env_id} did not report its native success flag")
        return bool(success)

    def jaw_mm(self):
        if not self.tool_capabilities["gripper"]:
            return None
        widths = {side: arm.jaw_mm() for side, arm in self.arms.items()}
        return widths if self.dual_arm else widths["arm"]

    def robot_state(self) -> dict:
        states = {name: arm.measure().state() for name, arm in self.arms.items()}
        state = states if self.dual_arm else states["arm"]
        state["env_steps"] = self.env_steps
        native = self.env.scene.unwrapped
        if "extra" not in self._obs:
            # Read in visual observation mode, after the unrecorded control step.
            self._obs["extra"] = _unbatch(native._get_obs_extra(self._info))
        goal = self._obs["extra"].get("goal_pos")
        if goal is None:
            site = getattr(native, "goal_site", None)
            if site is not None and site in getattr(native, "_hidden_objects", ()):
                goal = _unbatch(site.pose.p)
        if goal is not None:
            state["goal"] = {
                "xyz": self.coordinates.points(np.asarray(goal)).round(4).tolist()
            }
        return state

    def _refresh_coordinates(self):
        if self.dual_arm:
            calibration = mounting_calibration(
                transform(self.arms["left"].mount.pose)[:3, 3],
                transform(self.arms["right"].mount.pose)[:3, 3],
                self.surface,
                support_surface=self.surface_kind,
            )
        else:
            mount = transform(self.arms["arm"].mount.pose)
            calibration = {
                "base_xyz": mount[:3, 3],
                "base_rotation": mount[:3, :3],
                f"{self.surface_kind}_top_xyz": self.surface,
            }
        calibration["tcp"] = (
            "native_grasp_tcp"
            if self.tool_capabilities["gripper"]
            else "native_tool_tip"
        )
        coords = Coordinates.from_control({"coordinate_calibration": calibration})
        self.coordinates = (
            coords.after(self.coordinates) if hasattr(self, "coordinates") else coords
        )

    def move_to(self, *, arm="arm", **target):
        return self.arms[arm].move_to(**target)

    def set_gripper(self, *, opening, arm="arm"):
        return self.arms[arm].set_gripper(opening=opening)

    def step_controllers(self, *, check_cancelled=True) -> None:
        if check_cancelled:
            self._check_cancelled()
        if self.ended:
            raise RuntimeError("ManiSkill episode has ended")
        # Explicit batch dimensions remain valid after an official control-mode switch.
        if self.agent_keys is not None:
            action = {
                self.agent_keys[k]: arm.last[None, :] for k, arm in self.arms.items()
            }
        else:
            action = next(iter(self.arms.values())).last[None, :]
        native = self.env.scene.unwrapped
        # ManiSkill drawing tasks (DrawSVG-v1 / DrawTriangle-v1) pre-allocate fixed
        # `dots` / `dots_dist` ink buffers and raise IndexError if `draw_step`
        # exceeds them under an extended max_episode_steps budget.
        draw_step = getattr(native, "draw_step", None)
        if draw_step is not None:
            dots = getattr(native, "dots", None)
            cap = len(dots) if dots is not None else None
            dots_dist = getattr(native, "dots_dist", None)
            if dots_dist is not None and getattr(dots_dist, "ndim", 0) >= 2:
                dist_cap = int(dots_dist.shape[1])
                cap = min(cap, dist_cap) if cap is not None else dist_cap
            if cap is not None and int(draw_step) >= cap:
                self.truncated = not self.terminated
                return
        mode = native.obs_mode
        try:
            if not self.record_artifacts:
                native._obs_mode = "state_dict"
            obs, _, terminated, truncated, self._info = self.env.scene.step(action)
        finally:
            native._obs_mode = mode
        self.terminated, self.truncated = (
            bool(terminated),
            bool(truncated) and not bool(terminated),
        )
        self._obs = _unbatch(obs) if self.record_artifacts else {}
        self.env_steps += 1

        if self.record_artifacts and self.cameras:
            self.frames.append(self._obs["sensor_data"][self.cameras[0]]["rgb"].copy())
        self._refresh_coordinates()

    def record_observation(self, **kwargs):
        # The control loop already captured the last native frame for this observation.
        has_native_frame = bool(self.frames)
        record = super().record_observation(**kwargs)
        if self.record_artifacts and has_native_frame:
            self.frames.pop()
        return record

    def terminal_flags(self, state: dict) -> dict[str, bool]:
        return {"terminated": self.terminated, "truncated": self.truncated}

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict]:
        if "sensor_data" not in self._obs:
            scene = self.env.scene
            self._obs = _unbatch(scene.unwrapped.get_obs())
        data = self._obs["sensor_data"][camera]
        rgb = data["rgb"]
        params = self._obs["sensor_param"][camera]
        extrinsic = np.asarray(params["extrinsic_cv"], dtype=float)
        if extrinsic.shape == (3, 4):
            extrinsic = np.vstack((extrinsic, [0, 0, 0, 1]))
        elif extrinsic.shape != (4, 4):
            raise ValueError("camera extrinsic must be a 3x4 or 4x4 transform")
        calibration = {
            "intrinsic_K": np.asarray(params["intrinsic_cv"]).tolist(),
            "extrinsic_cam2world": np.linalg.inv(extrinsic).tolist(),
        }
        # ManiSkill reports axial depth in millimetres, zero marks missing pixels.
        depth = data.get("depth")
        if depth is None:
            # Some native observation modes omit the calibrated sensor's depth channel.
            sensor = self.env.scene.unwrapped._sensors[camera]
            depth = _unbatch(
                sensor.get_obs(rgb=False, position=False, segmentation=False)["depth"]
            )
        depth = np.asarray(depth, dtype=np.float32) / 1000
        if depth.ndim == 3:
            depth = depth.squeeze(axis=-1)
        depth[depth <= 0] = np.nan
        points = world_from_depth(depth, calibration).astype(np.float32)
        return rgb, points, calibration
