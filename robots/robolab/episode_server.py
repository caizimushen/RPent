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

"""Headless native RoboLab DROID runtime (single-slot and Cohort multi-slot)."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from robots.robolab.access import CAMERAS, require_isaac_eula  # noqa: E402
from robots.robolab.geometry import inner_pad_center, root_control_action  # noqa: E402
from rpent.utils.logging import get_logger  # noqa: E402
from rpent.utils.rpc import RpcFacade  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402
from rpent.utils.transforms import compose_transforms, rotation_from_wxyz  # noqa: E402

logger = get_logger(__name__)

_JAWS = ("left_inner_finger", "right_inner_finger")
_GRIPPER_PATH = "Gripper/Robotiq_2F_85"
_PAD_MESH = "Defeatured_2F_85_PAD_OPEN_fingertipsstep"

# Balanced RTX preset: preserves denoiser/AA while cutting VRAM overhead.
_FAST_KIT_FLAGS = (
    "--/rtx/ambientOcclusion/enabled=false",
    "--/rtx/reflections/enabled=false",
    "--/rtx-transient/resourcemanager/memoryBudget=0.04",
    "--/rtx/hydra/materialSyncLoads=true",
)
_COMMON_KIT_FLAGS = (
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/app/livestream/enabled=false",
    "--/physics/numThreads=2",
    "--/persistent/physics/numThreads=2",
)
# Multiple render passes after suppressed stepping flush DLAA/TAA temporal history
# cleanly on moving wrist cameras and eliminate first-frame speckle noise.
_RENDER_FLUSH_FRAMES = 3
_MIN_COHORT_ENV_SPACING = 15.0


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast"
    ).strip().lower()
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid RoboLab render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _numpy(value) -> np.ndarray:
    """Read IsaacLab's tensor data under either native buffer backend."""
    import torch
    import warp

    if not isinstance(value, torch.Tensor):
        value = warp.to_torch(value)
    return value.detach().cpu().numpy()


@lru_cache(maxsize=16)
def _pad_offsets(usd_path: str) -> np.ndarray:
    """Read each opposed contact-pad centre in its own rigid jaw frame (cached per USD)."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    gripper = stage.GetDefaultPrim().GetPath().AppendPath(_GRIPPER_PATH)
    cache = UsdGeom.XformCache()
    flange = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(gripper.AppendChild("base_link"))
    )
    world_to_flange = flange.GetInverse()
    jaw_frames = [
        cache.GetLocalToWorldTransform(stage.GetPrimAtPath(gripper.AppendChild(name)))
        for name in _JAWS
    ]
    offsets = []
    for index, name in enumerate(_JAWS):
        pad = gripper.AppendPath(f"{name}/{_PAD_MESH}_01/{_PAD_MESH}")
        mesh_prim = stage.GetPrimAtPath(pad)
        mesh = UsdGeom.Mesh(mesh_prim)
        mesh_to_flange = cache.GetLocalToWorldTransform(mesh_prim) * world_to_flange
        points = np.asarray(
            [tuple(mesh_to_flange.Transform(p)) for p in mesh.GetPointsAttr().Get()]
        )
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        polygons = np.split(
            indices, np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1]
        )
        other_pad = gripper.AppendPath(f"{_JAWS[1 - index]}/{_PAD_MESH}_01/{_PAD_MESH}")
        other_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(other_pad))
        other_to_flange = (
            cache.GetLocalToWorldTransform(other_mesh.GetPrim()) * world_to_flange
        )
        other_center = np.mean(
            [
                tuple(other_to_flange.Transform(p))
                for p in other_mesh.GetPointsAttr().Get()
            ],
            axis=0,
        )
        centre = inner_pad_center(points, polygons, other_center)
        flange_to_jaw = (jaw_frames[index] * world_to_flange).GetInverse()
        offsets.append(tuple(flange_to_jaw.Transform(Gf.Vec3d(*centre))))
    arr = np.asarray(offsets, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def _prim(env, asset, slot_id: int = 0):
    from isaacsim.core.utils.stage import get_current_stage

    env_path = env.scene.env_prim_paths[slot_id]
    path = asset.prim_path.replace("/World/envs/env_.*", env_path).replace(
        "{ENV_REGEX_NS}", env_path
    )
    prim = get_current_stage().GetPrimAtPath(path)
    if not prim.IsValid():
        raise ValueError(f"No active RoboLab geometry at {path}")
    return prim


def _table_top(env, slot_id: int = 0) -> np.ndarray:
    """Measure the task table's rendered top plane in the active USD scene."""
    from pxr import Usd, UsdGeom

    asset = getattr(env.cfg.scene, "table", None) or env.cfg.scene.table_fixture
    table = _prim(env, asset, slot_id=slot_id)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    extent = bounds.ComputeWorldBound(table).ComputeAlignedRange()
    if extent.IsEmpty():
        raise ValueError(f"RoboLab table has no measurable geometry: {table.GetPath()}")
    top = np.asarray(extent.GetMidpoint())
    top[2] = extent.GetMax()[2]
    return top


def _slice_scene_state(state: dict[str, Any], env_ids: Any) -> dict[str, Any]:
    """Recursively index ``InteractiveScene.get_state()`` tensors along dim 0."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            out[key] = _slice_scene_state(value, env_ids)
        elif hasattr(value, "clone"):
            out[key] = value[env_ids].clone()
        else:
            out[key] = value
    return out


@contextmanager
def _suppress_sim_render(env: Any, *, enabled: bool):
    """Skip per-substep RTX rendering during physics steps; flushed once on get_obs()."""
    if not enabled:
        yield
        return
    sim = getattr(env, "sim", None)
    if sim is None or not hasattr(sim, "render"):
        yield
        return
    orig_render = sim.render
    sim.render = lambda *args, **kwargs: None
    try:
        yield
    finally:
        sim.render = orig_render


def _destroy_scene_cameras(env: Any) -> None:
    """Explicitly release Replicator RenderProducts and annotators before env.close()."""
    scene = getattr(env, "scene", None)
    sensors = getattr(scene, "sensors", None)
    if not isinstance(sensors, dict):
        return
    for sensor in sensors.values():
        annotators = getattr(sensor, "_annotators", None)
        rp_path = getattr(sensor, "_render_product_path", None)
        rp_paths = getattr(sensor, "_render_product_paths", None)
        if isinstance(annotators, dict):
            for ann in list(annotators.values()):
                try:
                    if rp_paths:
                        ann.detach(list(rp_paths))
                    elif rp_path:
                        ann.detach([rp_path])
                except Exception:
                    pass
        rp = getattr(sensor, "_render_product", None)
        if rp is not None and hasattr(rp, "destroy"):
            try:
                rp.destroy()
            except Exception:
                pass


def episode_status(step: int, step_limit: int, verdict: bool | None) -> dict[str, Any]:
    """Combine the official frozen-environment result with the RPent step cap."""
    return {
        "step": step,
        "success": verdict is True,
        "terminated": verdict is True,
        "truncated": verdict is False or (verdict is None and step >= step_limit),
    }


class RoboLabEpisodeEnvFacade(MainThreadServeMixin, RpcFacade):
    """Expose only measurements and one acknowledged absolute-IK action for one slot."""

    def __init__(
        self,
        env,
        instruction: str,
        meta: dict[str, Any],
        cameras: tuple[str, ...] = CAMERAS,
        *,
        slot_id: int = 0,
        runtime: RoboLabEpisodeRuntime | None = None,
        effective_slots: int = 1,
    ) -> None:
        from pxr import UsdGeom

        super().__init__()
        self.env = env
        self.slot_id = int(slot_id)
        self.effective_slots = int(effective_slots)
        self._runtime = runtime
        self.cameras = tuple(cameras)
        self.meta = {
            **meta,
            "cameras": list(self.cameras),
            "camera_dimensions": {
                name: {
                    "height": int(env.scene[name].data.output["rgb"].shape[1]),
                    "width": int(env.scene[name].data.output["rgb"].shape[2]),
                }
                for name in self.cameras
            },
        }
        self.instruction = instruction
        self.step_count = 0
        self.robot = env.scene["robot"]
        self._body_indices = {
            name: self.robot.body_names.index(name)
            for name in ("panda_link0", "base_link", *_JAWS)
        }
        self._finger_index = self.robot.joint_names.index("finger_joint")
        self._pad_offsets = _pad_offsets(self.robot.cfg.spawn.usd_path)
        self._calibration = self._measure_calibration()
        wrist = _prim(env, env.cfg.scene.wrist_cam, slot_id=self.slot_id)
        if wrist.GetParent().GetName() != "base_link":
            raise ValueError("RoboLab wrist_cam must be attached to the DROID flange")
        # USD matrices use row vectors. Read the fixed camera transform once.
        self._wrist_in_flange = np.asarray(
            UsdGeom.Xformable(wrist).GetLocalTransformation()
        ).T
        self._rpc.update(
            {
                "env.get_env_meta": self.get_env_meta,
                "env.get_task_language": self.get_task_language,
                "env.get_status": self.get_status,
                "env.get_motion_state": self.get_motion_state,
                "env.get_obs": self.get_obs,
                "env.coordinate_calibration": self.coordinate_calibration,
                "env.step": self.step_to,
            }
        )
        self._readonly_methods.update(self._rpc.keys() - {"env.step"})

    def get_env_meta(self) -> dict[str, Any]:
        """Return the fixed task, seed, camera sizes, and step limits."""
        return dict(self.meta)

    def get_task_language(self) -> str:
        """Return the native task instruction."""
        return self.instruction

    def coordinate_calibration(self) -> dict[str, Any]:
        """Return the measured mounting frame and grasp-axis calibration."""
        return self._calibration

    def _root_pose(self) -> tuple[np.ndarray, np.ndarray]:
        data = self.robot.data
        idx = self.slot_id
        return (
            _numpy(data.root_pos_w[idx]),
            rotation_from_wxyz(_numpy(data.root_quat_w[idx])).as_matrix(),
        )

    def _measure_calibration(self) -> dict[str, Any]:
        index = self._body_indices["panda_link0"]
        data = self.robot.data
        idx = self.slot_id
        motion = self.get_motion_state()
        flange = rotation_from_wxyz(motion["flange_quaternion_wxyz"]).as_matrix()
        pads = motion["pad_centres_world_m"]
        root_xyz, root_rotation = self._root_pose()
        return {
            "coordinate_calibration": {
                "base_xyz": _numpy(data.body_pos_w[idx, index]).tolist(),
                "base_rotation": rotation_from_wxyz(_numpy(data.body_quat_w[idx, index]))
                .as_matrix()
                .tolist(),
                "table_top_xyz": _table_top(self.env, slot_id=idx).tolist(),
                "tcp": "robotiq_inner_contact_pad_midpoint",
            },
            "left_to_right_in_flange": (flange.T @ (pads[0] - pads[1])).tolist(),
            "flange_to_tcp_in_flange": (
                flange.T @ (motion["tcp_world_xyz"] - motion["flange_world_xyz"])
            ).tolist(),
            "pad_offsets_in_jaw_m": self._pad_offsets.tolist(),
            "control_root_world_xyz": root_xyz.tolist(),
            "control_root_world_rotation": root_rotation.tolist(),
        }

    def get_status(self) -> dict[str, Any]:
        verdict = self.env.get_env_results()[self.slot_id]["success"]
        return episode_status(self.step_count, self.meta["max_episode_steps"], verdict)

    def get_motion_state(self) -> dict[str, Any]:
        data = self.robot.data
        idx = self.slot_id
        indices = [self._body_indices[name] for name in ("base_link", *_JAWS)]
        xyz = _numpy(data.body_pos_w[idx, indices])
        quat = _numpy(data.body_quat_w[idx, indices])
        pads = xyz[1:] + rotation_from_wxyz(quat[1:]).apply(self._pad_offsets)
        native_close = float(_numpy(data.joint_pos[idx, self._finger_index])) / (
            np.pi / 4
        )
        return {
            "flange_world_xyz": xyz[0],
            "flange_quaternion_wxyz": quat[0],
            "tcp_world_xyz": pads.mean(axis=0),
            "pad_centres_world_m": pads,
            "opening": float(np.clip(1 - native_close, 0, 1)),
            "status": self.get_status(),
        }

    def get_obs(self) -> dict[str, Any]:
        if self._runtime is not None:
            self._runtime.flush_render_if_dirty()
        idx = self.slot_id
        frames = {}
        for name in self.cameras:
            data = self.env.scene[name].data
            camera_to_world = np.eye(4)
            if name == "wrist_cam":
                # IsaacLab 2.2 reads camera poses from USD, which retains the
                # authored arm pose with Fabric enabled. RTX renders the live arm.
                index = self._body_indices["base_link"]
                robot = self.robot.data
                camera_to_world[:3, :3] = rotation_from_wxyz(
                    _numpy(robot.body_quat_w[idx, index])
                ).as_matrix()
                camera_to_world[:3, 3] = _numpy(robot.body_pos_w[idx, index])
                camera_to_world = compose_transforms(
                    camera_to_world, self._wrist_in_flange
                )
            else:
                camera_to_world[:3, :3] = rotation_from_wxyz(
                    _numpy(data.quat_w_opengl[idx])
                ).as_matrix()
                camera_to_world[:3, 3] = _numpy(data.pos_w[idx])
            frames[name] = {
                "color": _numpy(data.output["rgb"][idx, ..., :3]),
                "distance_to_image_plane": _numpy(
                    data.output["distance_to_image_plane"][idx, ..., 0]
                ),
                "intrinsic_matrix": _numpy(data.intrinsic_matrices[idx]),
                "camera_to_world": camera_to_world,
            }
        return {"vision": frames, "status": self.get_status()}

    def step_to(self, xyz, quaternion_wxyz, opening, expected_step) -> dict[str, Any]:
        """Validate a world setpoint, advance this slot once, and return measured state."""
        import torch

        if expected_step != self.step_count:
            raise ValueError(
                f"RoboLab step mismatch: expected {expected_step}, "
                f"server is at {self.step_count}"
            )
        status = self.get_status()
        if status["terminated"] or status["truncated"]:
            raise ValueError("RoboLab episode has ended")
        xyz, quat = (
            np.asarray(xyz, dtype=float),
            np.asarray(quaternion_wxyz, dtype=float),
        )
        if (
            xyz.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(xyz).all()
            or not np.isfinite(quat).all()
            or not np.isclose(np.linalg.norm(quat), 1, atol=1e-4)
            or not 0 <= opening <= 1
        ):
            raise ValueError(
                "RoboLab expects finite xyz, unit WXYZ, and opening in [0, 1]"
            )
        action = root_control_action(
            xyz,
            rotation_from_wxyz(quat).as_matrix(),
            opening,
            *self._root_pose(),
        )
        if self._runtime is not None:
            self._runtime.step_slot(self.slot_id, action)
        else:
            self.env.step(
                torch.as_tensor(
                    action[None, :], dtype=torch.float32, device=self.env.device
                )
            )
        self.step_count += 1
        return self.get_motion_state()


def _install_contact_object_guard() -> None:
    """Filter phantom ``contact_object_list`` names absent from the USD scene."""
    from robolab.core.environments import config as robolab_cfg_mod
    from robolab.core.sensors import contact_sensor_utils

    orig = contact_sensor_utils.create_contact_sensors
    if getattr(orig, "_rpent_sanitized", False):
        return

    def _safe_create_contact_sensors(env_cfg):
        objs = getattr(env_cfg, "contact_object_list", None)
        scene = getattr(env_cfg, "scene", None)
        if objs and scene is not None:
            missing = [name for name in objs if not hasattr(scene, name)]
            if missing:
                logger.warning(
                    "RoboLab task %s declares missing scene contact objects %s; skipping them",
                    getattr(env_cfg, "_task_name", type(env_cfg).__name__),
                    missing,
                )
                env_cfg.contact_object_list = [
                    name for name in objs if hasattr(scene, name)
                ]
        return orig(env_cfg)

    _safe_create_contact_sensors._rpent_sanitized = True  # type: ignore[attr-defined]
    contact_sensor_utils.create_contact_sensors = _safe_create_contact_sensors
    robolab_cfg_mod.create_contact_sensors = _safe_create_contact_sensors


def _ensure_tiled_camera_cfg(camera_cfg: Any) -> Any:
    """Promote plain ``CameraCfg`` to ``TiledCameraCfg`` for multi-env Cohort packing."""
    if type(camera_cfg).__name__ == "TiledCameraCfg":
        return camera_cfg
    try:
        from isaaclab.sensors import TiledCameraCfg

        kwargs = {
            "prim_path": camera_cfg.prim_path,
            "height": camera_cfg.height,
            "width": camera_cfg.width,
            "data_types": list(camera_cfg.data_types),
            "spawn": camera_cfg.spawn,
            "offset": camera_cfg.offset,
            "update_period": getattr(camera_cfg, "update_period", 0.0),
        }
        return TiledCameraCfg(**kwargs)
    except Exception:
        return camera_cfg


class RoboLabEpisodeRuntime:
    """Own one Isaac application with warm reuse, deferred rendering, and Cohort multi-slot."""

    def __init__(
        self,
        *,
        cuda_device: int | None,
        scratch_dir: Path | None = None,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
    ) -> None:
        require_isaac_eula()
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self._render_quality = _resolve_render_quality(render_quality)
        self._slots_per_worker = max(1, int(slots_per_worker))
        self._default_render_size = (
            (640, 360) if self._render_quality == "fast" else (768, 432)
        )

        kit_parts = list(_COMMON_KIT_FLAGS)
        if self._render_quality == "fast":
            kit_parts.extend(_FAST_KIT_FLAGS)
        if cuda_device is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
            kit_parts.append(f"--/renderer/activeGpu={cuda_device}")
        extra_kit_args = os.environ.get("RPENT_ISAAC_KIT_ARGS", "").strip()
        if extra_kit_args:
            kit_parts.append(extra_kit_args)
        kit_args = " ".join(kit_parts)

        import cv2  # noqa: F401  # Load OpenCV before Kit, as RoboLab does.
        from isaaclab.app import AppLauncher

        self.device = cuda_device
        self._scratch_dir = scratch_dir
        if scratch_dir is not None:
            scratch_dir.mkdir(exist_ok=True)
        self._app = AppLauncher(
            headless=True,
            enable_cameras=True,
            device="cuda:0",
            renderer="realtime",
            kit_args=kit_args,
        ).app
        self._scene: Any = None
        self._scene_key: tuple[Any, ...] | None = None
        self._scene_num_envs: int = 0
        self._active_cameras: tuple[str, ...] = CAMERAS
        self._instruction: str = ""
        self._defer_render: bool = True
        self._render_dirty: bool = True
        self._scratch: TemporaryDirectory[str] | None = None
        self._scene_failed = False
        # Cohort slot bookkeeping
        self._session_to_slot: dict[str, int] = {}
        self._slot_to_session: dict[int, str] = {}
        self._slot_stepped: set[int] = set()
        self._slot_last_action: dict[int, np.ndarray] = {}
        self._cached_init_seed: int | None = None
        self._cached_init_rel_state: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Deferred rendering & per-slot PhysX isolation helpers
    # ------------------------------------------------------------------

    def flush_render_if_dirty(self) -> None:
        """Execute RTX render passes + camera readback when scene state changed."""
        if not self._render_dirty or self._scene is None:
            return
        env = self._scene
        for _ in range(_RENDER_FLUSH_FRAMES):
            env.sim.render()
        for name in self._active_cameras:
            sensor = env.scene[name]
            update_fn = getattr(sensor, "update", None)
            if callable(update_fn):
                update_fn(0.0, force_recompute=True)
        self._render_dirty = False

    def _snapshot_eval_state(self, env: Any, env_ids: list[int]) -> dict[str, Any]:
        frozen = getattr(env, "_frozen_envs", None)
        pre_frozen = getattr(env, "_pre_step_frozen", None)
        results = getattr(env, "_env_results", {})
        term_step = getattr(env, "_env_term_step", {})
        return {
            "frozen": {eid: bool(frozen[eid]) for eid in env_ids}
            if frozen is not None
            else {},
            "pre_frozen": {eid: bool(pre_frozen[eid]) for eid in env_ids}
            if pre_frozen is not None
            else {},
            "results": {eid: results[eid] for eid in env_ids if eid in results},
            "term_step": {eid: term_step[eid] for eid in env_ids if eid in term_step},
        }

    def _restore_eval_state(
        self, env: Any, env_ids: list[int], snap: dict[str, Any]
    ) -> None:
        frozen = getattr(env, "_frozen_envs", None)
        pre_frozen = getattr(env, "_pre_step_frozen", None)
        results = getattr(env, "_env_results", None)
        term_step = getattr(env, "_env_term_step", None)
        for eid in env_ids:
            if frozen is not None and eid in snap["frozen"]:
                frozen[eid] = snap["frozen"][eid]
            if pre_frozen is not None and eid in snap["pre_frozen"]:
                pre_frozen[eid] = snap["pre_frozen"][eid]
            if isinstance(results, dict):
                if eid in snap["results"]:
                    results[eid] = snap["results"][eid]
                else:
                    results.pop(eid, None)
            if isinstance(term_step, dict):
                if eid in snap["term_step"]:
                    term_step[eid] = snap["term_step"][eid]
                else:
                    term_step.pop(eid, None)

    def _clear_slot_eval_state(self, env: Any, slot_id: int) -> None:
        frozen = getattr(env, "_frozen_envs", None)
        pre_frozen = getattr(env, "_pre_step_frozen", None)
        if frozen is not None:
            frozen[slot_id] = False
        if pre_frozen is not None:
            pre_frozen[slot_id] = False
        results = getattr(env, "_env_results", None)
        if isinstance(results, dict):
            results.pop(slot_id, None)
        term_step = getattr(env, "_env_term_step", None)
        if isinstance(term_step, dict):
            term_step.pop(slot_id, None)

    def _default_hold_action(self, env: Any, slot_id: int) -> np.ndarray:
        """Compute a zero-motion hold action for an idle Cohort slot."""
        cached = self._slot_last_action.get(slot_id)
        if cached is not None:
            return cached
        robot = env.scene["robot"]
        base_idx = robot.body_names.index("base_link")
        finger_idx = robot.joint_names.index("finger_joint")
        flange_xyz = _numpy(robot.data.body_pos_w[slot_id, base_idx])
        flange_quat = _numpy(robot.data.body_quat_w[slot_id, base_idx])
        root_xyz = _numpy(robot.data.root_pos_w[slot_id])
        root_rot = rotation_from_wxyz(_numpy(robot.data.root_quat_w[slot_id])).as_matrix()
        native_close = float(_numpy(robot.data.joint_pos[slot_id, finger_idx])) / (
            np.pi / 4
        )
        opening = float(np.clip(1.0 - native_close, 0.0, 1.0))
        return root_control_action(
            flange_xyz,
            rotation_from_wxyz(flange_quat).as_matrix(),
            opening,
            root_xyz,
            root_rot,
        )

    def step_slot(self, slot_id: int, action: np.ndarray) -> None:
        """Step ``slot_id`` by 1 action while mathematically freezing all idle slots."""
        import torch

        env = self._scene
        if env is None:
            raise RuntimeError("RoboLab scene is not initialized")
        num_envs = self._scene_num_envs
        self._slot_last_action[slot_id] = np.asarray(action, dtype=np.float64).copy()
        self._slot_stepped.add(slot_id)

        if num_envs <= 1:
            tensor = torch.as_tensor(
                action[None, :], dtype=torch.float32, device=env.device
            )
            with _suppress_sim_render(env, enabled=self._defer_render):
                env.step(tensor)
            self._render_dirty = True
            return

        idle_ids = [i for i in range(num_envs) if i != slot_id]
        idle_tensor = torch.tensor(idle_ids, dtype=torch.long, device=env.device)

        # Snapshot all idle slots' exact PhysX state + episode length + eval verdicts.
        saved_scene = _slice_scene_state(
            env.scene.get_state(is_relative=False), idle_tensor
        )
        ep_len = getattr(env, "episode_length_buf", None)
        saved_ep_len = ep_len[idle_tensor].clone() if ep_len is not None else None
        saved_eval = self._snapshot_eval_state(env, idle_ids)

        batched = np.stack(
            [
                action if i == slot_id else self._default_hold_action(env, i)
                for i in range(num_envs)
            ],
            axis=0,
        )
        action_tensor = torch.as_tensor(batched, dtype=torch.float32, device=env.device)
        with _suppress_sim_render(env, enabled=self._defer_render):
            env.step(action_tensor)

        # Restore idle slots to exact pre-step state (0.00 mm / 0-step drift).
        env.scene.reset_to(saved_scene, env_ids=idle_tensor, is_relative=False)
        env.scene.write_data_to_sim()
        if ep_len is not None and saved_ep_len is not None:
            ep_len[idle_tensor] = saved_ep_len
        self._restore_eval_state(env, idle_ids, saved_eval)
        self._render_dirty = True

    def _reset_single_slot(self, slot_id: int, seed: int) -> None:
        """Reset only ``slot_id`` without disturbing any other active Cohort slots."""
        import torch

        env = self._scene
        other_active = [
            s for s in self._slot_to_session if s != slot_id
        ]
        # Fast path 1: no other slots active -> full clean reset_eval_state() + reset(seed).
        if not other_active:
            with _suppress_sim_render(env, enabled=self._defer_render):
                env.reset_eval_state()
                env.reset(seed=seed)
            self._slot_stepped.clear()
            self._slot_last_action.clear()
            self._cached_init_seed = int(seed)
            slot0 = torch.tensor([0], dtype=torch.long, device=env.device)
            self._cached_init_rel_state = _slice_scene_state(
                env.scene.get_state(is_relative=True), slot0
            )
            self._render_dirty = True
            return

        # Fast path 2: same seed as the cohort's reset AND this slot has never been stepped.
        if (
            self._cached_init_seed == int(seed)
            and slot_id not in self._slot_stepped
        ):
            self._clear_slot_eval_state(env, slot_id)
            ep_len = getattr(env, "episode_length_buf", None)
            if ep_len is not None:
                ep_len[slot_id] = 0
            self._slot_last_action.pop(slot_id, None)
            return

        # Fast path 3: same seed as the cohort's reset, slot was previously stepped ->
        # restore from cached slot-0 relative initial state (touches ONLY slot_id).
        slot_tensor = torch.tensor([slot_id], dtype=torch.long, device=env.device)
        if (
            self._cached_init_seed == int(seed)
            and self._cached_init_rel_state is not None
        ):
            env.scene.reset_to(
                self._cached_init_rel_state, env_ids=slot_tensor, is_relative=True
            )
            env.scene.write_data_to_sim()
            self._clear_slot_eval_state(env, slot_id)
            ep_len = getattr(env, "episode_length_buf", None)
            if ep_len is not None:
                ep_len[slot_id] = 0
            self._slot_stepped.discard(slot_id)
            self._slot_last_action.pop(slot_id, None)
            self._render_dirty = True
            return

        # General path: different seed while other slots are active -> snapshot other
        # slots, reset only slot_id via IsaacLab _reset_idx, and restore other slots.
        other_tensor = torch.tensor(other_active, dtype=torch.long, device=env.device)
        saved_other = _slice_scene_state(
            env.scene.get_state(is_relative=False), other_tensor
        )
        ep_len = getattr(env, "episode_length_buf", None)
        saved_ep_len = ep_len[other_tensor].clone() if ep_len is not None else None
        saved_eval = self._snapshot_eval_state(env, other_active)
        try:
            with _suppress_sim_render(env, enabled=self._defer_render):
                if callable(getattr(env, "seed", None)):
                    env.seed(int(seed))
                env._reset_idx(slot_tensor)
        finally:
            env.scene.reset_to(saved_other, env_ids=other_tensor, is_relative=False)
            env.scene.write_data_to_sim()
            if ep_len is not None and saved_ep_len is not None:
                ep_len[other_tensor] = saved_ep_len
            self._restore_eval_state(env, other_active, saved_eval)
        self._clear_slot_eval_state(env, slot_id)
        if ep_len is not None:
            ep_len[slot_id] = 0
        self._slot_stepped.discard(slot_id)
        self._slot_last_action.pop(slot_id, None)
        self._render_dirty = True

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def open_episode(
        self,
        *,
        task: str,
        seed: int,
        max_episode_steps: int,
        save_dir: Path | None,
        render_width: int | None = None,
        render_height: int | None = None,
        shoulder_camera: str | None = None,
        randomize_shoulder_camera: bool = False,
        session_id: str | None = None,
    ) -> RoboLabEpisodeEnvFacade:
        """Open (or warm-reuse / Cohort-allocate) a seeded RoboLab episode."""
        if max_episode_steps <= 0:
            raise ValueError("max episode steps must be positive")
        if self._scene_failed:
            raise RuntimeError(
                "RoboLab scene initialization failed; restart the worker"
            )

        import copy
        import hashlib
        import torch

        from robolab.constants import set_output_dir
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.core.task.instruction import instruction_text
        from robolab.registrations.droid.auto_env_registrations_abs_ik import (
            auto_register_droid_abs_ik_envs,
        )

        # Resolve active shoulder camera (default left; optional 50/50 left/right
        # randomization in Stage 3 with zero extra camera VRAM).
        env_rand = (
            os.environ.get("RPENT_ROBOLAB_RANDOMIZE_SHOULDER", "").strip().lower()
        )
        use_rand = bool(randomize_shoulder_camera) or env_rand in {"1", "true", "yes"}
        if shoulder_camera in {
            "over_shoulder_left_camera",
            "over_shoulder_right_camera",
        }:
            active_shoulder = shoulder_camera
        elif shoulder_camera == "random" or use_rand:
            digest = hashlib.sha256(f"{task}:{seed}".encode()).digest()
            active_shoulder = (
                "over_shoulder_right_camera"
                if (digest[0] & 1)
                else "over_shoulder_left_camera"
            )
        else:
            active_shoulder = "over_shoulder_left_camera"
        active_cameras = (active_shoulder, "wrist_cam")

        width = int(render_width or self._default_render_size[0])
        height = int(render_height or self._default_render_size[1])
        native_recording = save_dir is not None
        num_envs = (
            self._slots_per_worker
            if (session_id is not None and not native_recording)
            else 1
        )
        scene_key = (
            task,
            active_shoulder,
            width,
            height,
            num_envs,
            native_recording,
        )

        # Warm reuse / Cohort slot allocation when scene matches!
        if self._scene is not None and self._scene_key == scene_key:
            sid = session_id or "__default__"
            if sid in self._session_to_slot:
                self.close_slot(sid)
            free_slots = [
                i for i in range(self._scene_num_envs) if i not in self._slot_to_session
            ]
            if not free_slots:
                raise RuntimeError(
                    f"RoboLab Cohort worker full ({self._scene_num_envs} active slots)"
                )
            slot_id = free_slots[0]
            self._reset_single_slot(slot_id, int(seed))
            self._session_to_slot[sid] = slot_id
            self._slot_to_session[slot_id] = sid
            return RoboLabEpisodeEnvFacade(
                self._scene,
                self._instruction,
                {
                    "task": task,
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                    "native_max_episode_steps": int(self._scene.max_episode_length),
                    "device_id": self.device,
                    "num_envs": self._scene_num_envs,
                    "slot_id": slot_id,
                },
                cameras=self._active_cameras,
                slot_id=slot_id,
                runtime=self,
                effective_slots=self._scene_num_envs,
            )

        if self._slot_to_session:
            raise RuntimeError(
                f"Cannot switch RoboLab scene to {task!r} while "
                f"{len(self._slot_to_session)} Cohort slots remain open"
            )
        self._release_scene()

        try:
            if save_dir is None:
                self._scratch = TemporaryDirectory(
                    prefix="episode-", dir=self._scratch_dir
                )
                save_dir = Path(self._scratch.name)
            save_dir.mkdir(parents=True, exist_ok=True)
            set_output_dir(str(save_dir))
            _install_contact_object_guard()
            auto_register_droid_abs_ik_envs(task=task)
            cfg = parse_env_cfg(
                task,
                device="cuda:0",
                seed=int(seed),
                num_envs=num_envs,
                use_fabric=True,
            )
            if num_envs > 1 and hasattr(cfg.scene, "env_spacing"):
                cfg.scene.env_spacing = max(
                    float(getattr(cfg.scene, "env_spacing", 4.0) or 4.0),
                    _MIN_COHORT_ENV_SPACING,
                )
            step_dt = float(getattr(cfg.sim, "dt", 0.0)) * int(
                getattr(cfg.decimation, "value", getattr(cfg, "decimation", 0))
            )
            if step_dt > 0:
                cfg.episode_length_s = max(
                    float(cfg.episode_length_s),
                    float(max_episode_steps) * step_dt,
                )
            if not native_recording:
                cfg.recorders = None
                if hasattr(cfg, "observations") and hasattr(
                    cfg.observations, "image_obs"
                ):
                    cfg.observations.image_obs = None
                if hasattr(cfg.scene, "lazy_sensor_update"):
                    cfg.scene.lazy_sensor_update = True
            # Disable unused 3rd viewport camera to reclaim an entire RTX RenderProduct.
            if hasattr(cfg.scene, "egocentric_mirrored_camera"):
                cfg.scene.egocentric_mirrored_camera = None
            if hasattr(cfg, "observations") and hasattr(
                cfg.observations, "viewport_cam"
            ):
                cfg.observations.viewport_cam = None

            if active_shoulder == "over_shoulder_right_camera":
                from robolab.variations.camera import OverShoulderRightCameraCfg

                cfg.scene.over_shoulder_right_camera = copy.deepcopy(
                    OverShoulderRightCameraCfg().over_shoulder_right_camera
                )
                if hasattr(cfg.scene, "over_shoulder_left_camera"):
                    cfg.scene.over_shoulder_left_camera = None
                image_obs = getattr(
                    getattr(cfg, "observations", None), "image_obs", None
                )
                if image_obs is not None:
                    for attr_name in list(vars(image_obs)):
                        term = getattr(image_obs, attr_name, None)
                        params = getattr(term, "params", None)
                        if isinstance(params, dict):
                            sc = params.get("sensor_cfg")
                            if (
                                getattr(sc, "name", None)
                                == "over_shoulder_left_camera"
                            ):
                                sc.name = "over_shoulder_right_camera"

            for name in active_cameras:
                camera = getattr(cfg.scene, name)
                camera.width = width
                camera.height = height
                camera.data_types = list(
                    dict.fromkeys((*camera.data_types, "distance_to_image_plane"))
                )
                if num_envs > 1:
                    setattr(cfg.scene, name, _ensure_tiled_camera_cfg(camera))

            env, cfg = create_env(cfg, policy="rpent", renderer="realtime")
            self._scene = env
            self._scene_key = scene_key
            self._scene_num_envs = int(num_envs)
            self._active_cameras = active_cameras
            self._instruction = instruction_text(cfg.instruction)
            self._defer_render = not native_recording
            self._slot_stepped.clear()
            self._slot_last_action.clear()

            env.reset_eval_state()
            env.reset(seed=int(seed))
            self._cached_init_seed = int(seed)
            slot0 = torch.tensor([0], dtype=torch.long, device=env.device)
            self._cached_init_rel_state = _slice_scene_state(
                env.scene.get_state(is_relative=True), slot0
            )
            self._render_dirty = True
            self.flush_render_if_dirty()

            sid = session_id or "__default__"
            self._session_to_slot[sid] = 0
            self._slot_to_session[0] = sid
            return RoboLabEpisodeEnvFacade(
                env,
                self._instruction,
                {
                    "task": task,
                    "seed": int(seed),
                    "max_episode_steps": int(max_episode_steps),
                    "native_max_episode_steps": int(env.max_episode_length),
                    "device_id": self.device,
                    "num_envs": self._scene_num_envs,
                    "slot_id": 0,
                },
                cameras=active_cameras,
                slot_id=0,
                runtime=self,
                effective_slots=self._scene_num_envs,
            )
        except BaseException:
            self._scene_failed = True
            try:
                self._release_scene()
            except Exception:
                logger.exception("RoboLab could not release a failed scene")
            raise

    def _release_scene(self) -> None:
        env, self._scene = self._scene, None
        scratch, self._scratch = self._scratch, None
        self._scene_key = None
        self._scene_num_envs = 0
        self._session_to_slot.clear()
        self._slot_to_session.clear()
        self._slot_stepped.clear()
        self._slot_last_action.clear()
        self._cached_init_seed = None
        self._cached_init_rel_state = None
        self._render_dirty = True
        try:
            if env is not None:
                from robolab.core.environments.runtime import end_episode
                from robolab.core.world.world_state import clear_world_cache

                try:
                    _destroy_scene_cameras(env)
                finally:
                    try:
                        end_episode(env)
                    finally:
                        try:
                            env.close()
                        finally:
                            clear_world_cache()
                try:
                    import omni.usd

                    omni.usd.get_context().new_stage()
                    if self._app is not None:
                        self._app.update()
                except Exception:
                    pass
                gc.collect()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
        finally:
            if scratch is not None:
                scratch.cleanup()

    def close_slot(self, session_id: str) -> None:
        """Release one Cohort slot while keeping the Isaac scene warm for reuse."""
        slot_id = self._session_to_slot.pop(session_id, None)
        if slot_id is not None:
            self._slot_to_session.pop(slot_id, None)
            self._slot_last_action.pop(slot_id, None)
        if self._scene_failed:
            self._release_scene()
            raise RuntimeError(
                "RoboLab scene initialization failed; restart the worker"
            )

    def close_episode(self) -> None:
        """Release the active single-slot episode while keeping the scene warm if healthy."""
        self.close_slot("__default__")

    def close(self) -> None:
        """Release the scene and Isaac application."""
        try:
            self._release_scene()
        finally:
            if self._app is not None:
                app, self._app = self._app, None
                app.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native RoboLab DROID env RPC server")
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--transport", choices=("http", "socket"), default="http")
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument("--render-quality", choices=("high", "fast"), default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_episode_steps <= 0:
        raise ValueError("max episode steps must be positive")
    runtime = RoboLabEpisodeRuntime(
        cuda_device=args.cuda_device, render_quality=args.render_quality
    )
    try:
        facade = runtime.open_episode(
            task=args.task,
            seed=args.seed,
            max_episode_steps=args.max_episode_steps,
            save_dir=args.save_dir,
        )
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
