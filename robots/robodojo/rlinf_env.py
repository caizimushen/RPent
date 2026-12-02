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

"""RPent agent operations over the RLinf RoboDojo training adapter."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from robots.robodojo.agent_support import (
    _arm_target,
    _gripper_value,
    _motion_robot,
    _motion_state,
    _obs_dict,
    _plan_arm_path,
    _reward_details,
    _SafetyMonitor,
    _solve_ik_position,
    _status,
    _VideoRecorder,
)
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

_COMMON_KIT_FLAGS = (
    "--enable isaacsim.replicator.behavior",
    "--enable isaacsim.sensors.camera",
    "--/renderer/multiGpu/enabled=false",
    "--/renderer/multiGpu/autoEnable=false",
    "--/app/livestream/enabled=false",
    "--/physics/numThreads=2",
    "--/persistent/physics/numThreads=2",
    # RoboDojo uses CPU PhysX with use_fabric=False while IsaacLab's headless
    # rendering .kit disables updateToUsd and enables FabricSceneDelegate.
    # Re-enable USD sync so Hydra/RTX renders live arm, gripper, and object motion.
    "--/physics/updateToUsd=true",
    "--/app/useFabricSceneDelegate=false",
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
)
# Balanced RTX preset: preserves DLAA/denoiser & translucency while cutting VRAM.
_FAST_KIT_FLAGS = (
    "--/rtx/ambientOcclusion/enabled=false",
    "--/rtx/reflections/enabled=false",
    "--/rtx-transient/resourcemanager/memoryBudget=0.04",
    "--/rtx/hydra/materialSyncLoads=true",
)
_FAST_CAMERA_RESOLUTION = [512, 384]
# Multiple render passes after suppressed trajectory stepping flush DLAA/TAA
# temporal history cleanly on moving wrist cameras (~17 ms/pass).
_RENDER_FLUSH_FRAMES = 3


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid RoboDojo render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _find_headless_rendering_kit() -> str | None:
    """Locate ``isaaclab.python.headless.rendering.kit`` across editable or wheel installs."""
    try:
        import isaaclab

        pkg = Path(isaaclab.__file__).resolve()
        for parent in (pkg.parent, *pkg.parents[:5]):
            cand = parent / "apps" / "isaaclab.python.headless.rendering.kit"
            if cand.is_file():
                return str(cand)
    except Exception:
        pass
    return None


def _ensure_curobo_configs(assets_path: str) -> None:
    """Expand ``curobo_tmp.yml`` -> ``curobo.yml`` without importing curobo or rlinf."""
    robots_dir = Path(assets_path) / "Assets" / "Robots"
    if not robots_dir.is_dir():
        return
    for robot_dir in sorted(robots_dir.iterdir()):
        if not robot_dir.is_dir():
            continue
        cfg = robot_dir / "curobo.yml"
        if cfg.is_file():
            try:
                text = cfg.read_text()
                if "${ASSETS_PATH}" not in text and assets_path in text:
                    continue
            except OSError:
                pass
        tpl = robot_dir / "curobo_tmp.yml"
        if not tpl.is_file():
            continue
        content = tpl.read_text().replace("${ASSETS_PATH}", str(assets_path))
        tmp = cfg.with_name(f".{cfg.name}.{os.getpid()}.tmp")
        tmp.write_text(content)
        try:
            os.replace(tmp, cfg)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _release_batch_planners(env: Any) -> None:
    """Release unused ``BatchMotionPlanner`` (~1.7 GiB VRAM) after scene creation."""
    robot_mgr = getattr(env, "robot_manager", None)
    planners = getattr(robot_mgr, "planner", None)
    if isinstance(planners, dict):
        for planner in planners.values():
            if hasattr(planner, "motion_planner_batch"):
                planner.motion_planner_batch = None
            if hasattr(planner, "_batch_pad_templates"):
                planner._batch_pad_templates = None
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _slice_scene_state(state: dict[str, Any], env_ids: Any) -> dict[str, Any]:
    """Recursively slice ``InteractiveScene.get_state()`` tensors along dim 0."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            out[key] = _slice_scene_state(value, env_ids)
        elif hasattr(value, "clone"):
            out[key] = value[env_ids].clone()
        else:
            out[key] = value
    return out


def _isaac_scene(env: Any) -> Any:
    """Return the underlying IsaacLab ``InteractiveScene`` from a RoboDojo ``CollectEnv``."""
    for cand in (
        getattr(env, "scene", None),
        getattr(getattr(env, "robot_manager", None), "scene", None),
    ):
        if cand is not None:
            return cand
    sim_env = getattr(env, "sim", None)
    if sim_env is not None:
        unwrapped = getattr(sim_env, "unwrapped", sim_env)
        scene = getattr(unwrapped, "scene", None) or getattr(sim_env, "scene", None)
        if scene is not None:
            return scene
    return None


def _isaac_sim_ctx(env: Any) -> Any:
    """Return the underlying IsaacLab ``SimulationContext`` owning ``.render()``."""
    sim_env = getattr(env, "sim", None)
    if sim_env is not None:
        unwrapped = getattr(sim_env, "unwrapped", sim_env)
        for obj in (
            getattr(unwrapped, "sim", None),
            getattr(sim_env, "sim", None),
            unwrapped,
            sim_env,
        ):
            if obj is not None and hasattr(obj, "render"):
                return obj
    return None


def _isaac_ep_len_buf(env: Any) -> Any:
    """Return ``episode_length_buf`` from either ``CollectEnv`` or its wrapped ``DirectRLEnv``."""
    buf = getattr(env, "episode_length_buf", None)
    if buf is not None:
        return buf
    sim_env = getattr(env, "sim", None)
    if sim_env is not None:
        unwrapped = getattr(sim_env, "unwrapped", sim_env)
        buf = getattr(unwrapped, "episode_length_buf", None)
        if buf is not None:
            return buf
        return getattr(sim_env, "episode_length_buf", None)
    return None


def _scene_device(env: Any, scene: Any) -> Any:
    """Resolve the torch device used by ``InteractiveScene`` tensors."""
    dev = getattr(scene, "device", None)
    if dev is not None:
        return dev
    env_origins = getattr(scene, "env_origins", None)
    if env_origins is not None and hasattr(env_origins, "device"):
        return env_origins.device
    return getattr(env, "device", "cuda:0")


@contextmanager
def _suppress_sim_render(env: Any, *, enabled: bool):
    """Skip per-substep RTX rendering during trajectory stepping; flush on get_obs()."""
    if not enabled:
        yield
        return
    sim_ctx = _isaac_sim_ctx(env)
    if sim_ctx is None or not hasattr(sim_ctx, "render"):
        yield
        return
    orig_render = sim_ctx.render
    sim_ctx.render = lambda *args, **kwargs: None
    try:
        yield
    finally:
        sim_ctx.render = orig_render


def _infer_action_type(action: dict) -> str:
    return "ee" if any(key.endswith("_ee_pose") for key in action) else "joint"


def _policy_action(action: Any) -> dict:
    """Convert one ARX-X5 policy vector to the native four-joint-key action."""
    if isinstance(action, dict):
        return action
    array = np.asarray(action, dtype=np.float64)
    if array.shape != (14,) or not np.isfinite(array).all():
        raise ValueError(
            "RoboDojo policy action must have shape (14,) and finite values"
        )
    return dict(
        zip(
            (
                "left_arm_joint_state",
                "right_arm_joint_state",
                "left_ee_joint_state",
                "right_ee_joint_state",
            ),
            np.split(array, [6, 12, 13]),
        )
    )


def _bind_sorting_demo(scene, eval_seed: int) -> None:
    """Keep the native imitation demonstration synchronized with robot actions.

    Idempotent across warm reuses (guarded by ``_rpent_sorting_bound``) and
    isolates unstable-demo failures per slot in multi-slot Cohort workers.
    """
    scene.eval_seed = eval_seed
    scene._rpent_unstable_slots = set()
    if getattr(scene, "_rpent_sorting_bound", False):
        return
    native_apply = scene.apply_target

    def apply_target(control, env_idx=0):
        manager = scene.robot_manager.control_manager
        native_push = manager.push
        scene._rpent_active_apply_slot = int(env_idx)

        def push_with_demo(indices, sequences):
            for index, sequence in zip(indices, sequences, strict=True):
                pending = scene.support_arm_action[index]
                count = min(len(pending), len(sequence))
                for substep, target in zip(
                    sequence[:count], pending[:count], strict=True
                ):
                    substep.update(target)
                del pending[:count]
            native_push(indices, sequences)

        manager.push = push_with_demo
        try:
            native_apply(control, env_idx)
        finally:
            manager.push = native_push
            scene._rpent_active_apply_slot = None
        scene.query_support_arm_traj(env_idx=env_idx)
        scene.check_support_arm_stable(env_idx=env_idx)

    def reject_unstable_demo(env_idx):
        slot = int(env_idx)
        unstable = getattr(scene, "_rpent_unstable_slots", None)
        if isinstance(unstable, set):
            unstable.add(slot)
        active = getattr(scene, "_rpent_active_apply_slot", None)
        if active is None or active == slot:
            raise RuntimeError(
                f"RoboDojo sorting demonstration was unstable in slot {slot}"
            )

    scene.apply_target = apply_target
    scene.mark_env_unstable = reject_unstable_demo
    scene._rpent_sorting_bound = True


class RoboDojoAgentEnv:
    """Own RLinf's single-scene runtime directly on the RPC server main thread."""

    def __init__(self, cfg, *, meta: dict, video_dir: str = "") -> None:
        self.meta = meta
        self.eval_fair = meta.get("mode", "dev") == "eval-fair"
        self.recorder = _VideoRecorder(video_dir)
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        from rlinf.envs.sim.robodojo.assets import create_curobo_configs
        from robodojo_runtime.bridge import VectorEnv

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac construction must run on the main thread")
        assets = cfg.get("assets_path") or os.environ.get("ROBODOJO_ASSETS_ROOT")
        if assets:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets)
            create_curobo_configs(str(assets))
        self._closed = False
        max_steps = int(
            cfg.get("max_episode_steps")
            or cfg.task_config.get("max_episode_steps")
            or meta.get("max_episode_steps")
            or 10000
        )
        self._max_episode_steps = max_steps
        os.environ["ROBODOJO_STEP_LIM"] = str(max_steps)
        self.venv = VectorEnv(
            task_config=OmegaConf.to_container(cfg.task_config, resolve=True),
            n_envs=1,
            env_seeds=[meta["layout"]],
        )
        try:
            self.env.step_lim = self._max_episode_steps
            seed_manager = self.env.seed_manager
            seed_manager.config["seed"] = meta.get("seed", 0)
            seed_manager.init_eval()
            if meta.get("task") == "imitate_sorting_sequence":
                _bind_sorting_demo(self.env, seed_manager.eval_seed)
            self.venv.reset(env_seeds=[meta["layout"]])
            self.env.step_lim = self._max_episode_steps
        except BaseException:
            self.close()
            raise

    def _sub_env(self, env_id: int = 0) -> Any:
        """Return the local runtime slot; RPC owns exactly one environment."""
        if env_id != 0:
            raise IndexError(f"invalid RoboDojo env_id: {env_id}")
        return self.venv.envs[env_id]

    @property
    def env(self) -> Any:
        return self._sub_env().env

    def get_native_obs(self, *, capture: bool = True) -> dict:
        """Return native observations, optionally recording their RGB frames."""
        return _obs_dict(self.env, self.recorder if capture else None)

    def reset(self, env_idx=None, env_seeds=None):
        """Reset through RLinf and reinitialize agent episode diagnostics."""
        result = self.venv.reset(env_idx=env_idx, env_seeds=env_seeds)
        self.env.step_lim = self._max_episode_steps
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        return result

    def _observation(self, *, capture: bool = True) -> dict:
        obs = self.get_native_obs(capture=capture)
        if self.eval_fair:
            from robots.robodojo.access import public_observation

            return public_observation(obs)
        return obs

    # ---- unified facade contract ----
    def get_env_meta(self) -> dict[str, Any]:
        """Return the meta info this server was launched with."""
        return dict(self.meta)

    def get_task_language(self) -> str:
        from robots.robodojo.tasks import resolve_instruction

        return resolve_instruction(self.env)

    def get_camera_meta(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, Any]:
        cam = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if cam is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        meta: dict[str, Any] = {
            "camera_name": camera_name,
            "intrinsic_matrix": cam.get("intrinsic_matrix"),
            "extrinsic_matrix": cam.get("extrinsic_matrix"),
        }
        color = cam.get("color")
        if color is not None:
            shape = np.asarray(color).shape
            meta["height"], meta["width"] = int(shape[0]), int(shape[1])
        return meta

    def render_camera(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
        depth: bool = False,
    ) -> Any:
        del height, width  # Isaac Sim cameras render at a fixed resolution
        cam = (self.env.get_obs(env_idx=0).get("vision") or {}).get(camera_name)
        if cam is None:
            raise ValueError(f"unknown camera: {camera_name!r}")
        rgb = np.asarray(cam.get("color"))
        if not depth:
            return rgb
        depth_map = cam.get("distance_to_image_plane")
        if depth_map is None:
            depth_map = cam.get("depth")
        return rgb, (np.asarray(depth_map) if depth_map is not None else None)

    def reset_episode(self) -> dict[str, Any]:
        if self.eval_fair:
            raise RuntimeError("eval-fair does not allow episode reset")
        self.venv.reset(env_seeds=[self.meta["layout"]])
        self.bottle_mon = _SafetyMonitor(self.meta.get("task", ""))
        return self.get_native_obs()

    def get_motion_state(self) -> dict[str, Any]:
        """Return measured robot poses/openings and held controller targets."""
        return _motion_state(self.env)

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return _plan_arm_path(self.env, arm, target_pose)

    def step_joint_update(
        self,
        arm: str,
        arm_qpos: list[float] | None = None,
        gripper: float | None = None,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
    ) -> dict[str, Any]:
        """Execute one waypoint while retaining every unspecified target."""
        try:
            robot = _motion_robot(self.env, arm)
            if arm_qpos is None and gripper is None:
                raise ValueError("set arm_qpos and/or gripper")
            if arm_qpos is not None:
                arm_qpos = _arm_target(self.env, robot, arm_qpos)
            if gripper is not None:
                gripper = _gripper_value(gripper)
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return self._action_receipt(self._rejected(str(exc), capture=capture))
        info = self._receipt(int(self.env.take_action_cnt[0]))
        if info["terminated"] or info["truncated"]:
            return self._action_receipt(
                self._stopped_step(info, capture=capture, render=render)
            )
        action = self.get_motion_state()["targets"]
        if arm_qpos is not None:
            action[f"{arm}_arm_joint_state"] = arm_qpos
        if gripper is not None:
            action[f"{arm}_ee_joint_state"] = [gripper]
        if not render:
            return self._action_receipt(
                self.step_native(
                    action, expected_step=expected_step, capture=capture, render=False
                )
            )
        return self._action_receipt(
            self.step_native(action, expected_step=expected_step, capture=capture)
        )

    def step_joint_trajectory(
        self,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        """Execute a sequence of joint/gripper waypoints in one RPC call.

        Skips intermediate RGB-D camera rendering when ``render=False``,
        eliminating per-waypoint observation serialization overhead during
        planned trajectories and settling hold steps.
        """
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return self._action_receipt(
                self._rejected(
                    "native action counter differs from expected_step",
                    capture=False,
                    render=render,
                )
            )
        try:
            robot = _motion_robot(self.env, arm)
            validated: list[tuple[list[float] | None, float | None]] = []
            for item in updates:
                arm_qpos = item.get("arm_qpos")
                gripper = item.get("gripper")
                if arm_qpos is None and gripper is None:
                    raise ValueError("set arm_qpos and/or gripper")
                q = (
                    _arm_target(self.env, robot, arm_qpos)
                    if arm_qpos is not None
                    else None
                )
                g = _gripper_value(gripper) if gripper is not None else None
                validated.append((q, g))
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return self._action_receipt(
                self._rejected(str(exc), capture=False, render=render)
            )

        info = self._receipt(before)
        if not validated or info["terminated"] or info["truncated"]:
            return self._action_receipt(
                self._stopped_step(info, capture=False, render=render)
            )

        action = self.get_motion_state()["targets"]
        sub_env = self._sub_env(0)
        for q, g in validated:
            cur_step = int(self.env.take_action_cnt[0])
            if cur_step >= int(self.env.step_lim) or bool(self.env.end_flag[0]):
                break
            if q is not None:
                action[f"{arm}_arm_joint_state"] = q
            if g is not None:
                action[f"{arm}_ee_joint_state"] = [g]
            flat_action = _policy_action(action)
            action_type = _infer_action_type(flat_action)
            sub_env.apply_action(flat_action, action_type, eval_fair=self.eval_fair)
            if self.meta.get("episode_protocol") and self.is_success():
                break

        obs = self._observation() if render else None
        final_info = self._receipt(before)
        receipt = self._action_receipt((obs, 0.0, final_info["terminated"], final_info))
        receipt["motion_state"] = self.get_motion_state()
        return receipt

    def step_native(
        self,
        flat_action,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
    ):
        """Apply one native action, returning observation and authoritative counts.

        Compare expected_step with the native action count before execution.
        Execution exceptions propagate without a zero-action receipt.
        """
        try:
            flat_action = _policy_action(flat_action)
            action_type = _infer_action_type(flat_action)
        except (ValueError, TypeError, KeyError) as exc:
            if expected_step is None:
                raise
            return self._rejected(str(exc), capture=capture, render=render)
        before = int(self.env.take_action_cnt[0])
        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return self._rejected(
                "native action counter differs from expected_step",
                capture=capture,
                render=render,
            )
        info = self._receipt(before)
        if info["terminated"] or info["truncated"]:
            if (
                self.eval_fair
                and expected_step is None
                and before >= info["status"]["step_limit"]
            ):
                raise RuntimeError("Episode step budget exhausted")
            return self._stopped_step(info, capture=capture, render=render)
        if capture:
            # Flush the previous camera frame before reading each captured observation.
            self.env.get_obs(env_idx=0)
            before_observation = deepcopy(self._observation(capture=False))
        self._sub_env(0).apply_action(
            flat_action, action_type, eval_fair=self.eval_fair
        )
        if capture:
            self.env.get_obs(env_idx=0)
        if self.eval_fair:
            obs = self._observation() if (render or capture) else None
            result = obs, 0.0, False, self._receipt(before)
        else:
            alarms = self.bottle_mon.check(self.env)
            if alarms:
                logger.warning("SAFETY ALARM: %s", alarms)
            obs = self.get_native_obs()
            reward_details = _reward_details(self.env, self.bottle_mon)
            reward = float(reward_details.get("reward", 0.0) or 0.0)
            info = self._receipt(before)
            info.update(step_limit=int(self.env.step_lim), safety=alarms)
            result = obs, reward, info["terminated"], info
        if capture:
            return {
                "result": result,
                "before_observation": before_observation,
                "action": flat_action,
                "action_type": action_type,
            }
        return result

    # ---- RoboDojo-specific RPC ----
    def get_obs(self) -> dict[str, Any]:
        return self._observation()

    def get_status(self) -> dict[str, Any]:
        if self.eval_fair:
            return {
                "step": int(self.env.take_action_cnt[0]),
                "step_limit": int(self.env.step_lim),
                **(
                    {"success": self.is_success()}
                    if self.meta.get("episode_protocol")
                    else {}
                ),
            }
        return _status(self.env, self.bottle_mon)

    def get_reward_details(self) -> dict[str, Any]:
        return _reward_details(self.env, self.bottle_mon)

    def solve_ik_position(self, arm: str, xyz: list) -> dict[str, Any]:
        return _solve_ik_position(self.env, arm, xyz)

    def get_safety_status(self) -> dict[str, Any]:
        return self.bottle_mon.status()

    def is_success(self) -> bool:
        return bool(self.env.is_success(env_idx=0))

    def get_score(self) -> float:
        """Read cached native scoring state after is_success finalizes rewards."""
        if not hasattr(self.env, "get_score"):
            return 0.0
        return float(self.env.reward_manager.get_score()[0])

    def close(self, clear_cache: bool = True) -> None:
        """Flush video before the bridge releases cameras and the Isaac app."""
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        logger.info("[robodojo-env] shutdown begin")
        try:
            paths = self.recorder.close()
            logger.info("[robodojo-env] videos written: %s", paths)
        finally:
            self._closed = True
            self.venv.close(clear_cache)
            logger.info("[robodojo-env] shutdown complete")

    def _receipt(self, before, *, rejection=None):
        status = self.get_status()
        return {
            "step_before": before,
            "step_after": status["step"],
            "executed_actions": status["step"] - before,
            "status": status,
            "terminated": bool(status.get("success")),
            "truncated": status["step"] >= status["step_limit"]
            or bool(self.env.end_flag[0]),
            **({"rejection": rejection} if rejection else {}),
        }

    def _rejected(self, message, *, capture, render: bool = True):
        before = int(self.env.take_action_cnt[0])
        return self._stopped_step(
            self._receipt(before, rejection=message), capture=capture, render=render
        )

    def _stopped_step(self, info, *, capture, render: bool = True):
        obs = self._observation() if (render or capture) else None
        result = obs, 0.0, info["terminated"], info
        return {"result": result} if capture else result

    @staticmethod
    def _action_receipt(response):
        captured = isinstance(response, dict)
        result = response["result"] if captured else response
        obs, _, _, info = result
        receipt = dict(info)
        receipt["episode_status"] = receipt.pop("status")
        if captured:
            return {**response, "result": receipt, "step_result": result}
        receipt["observation"] = obs
        return receipt


# ---------------------------------------------------------------------------
# In-process persistent RoboDojo runtime (single-slot & Cohort multi-slot)
# ---------------------------------------------------------------------------


class RoboDojoSlotEnv:
    """Per-slot RoboDojo host adapter backed by a shared ``RoboDojoEpisodeRuntime``."""

    def __init__(
        self,
        runtime: RoboDojoEpisodeRuntime,
        *,
        slot_id: int,
        meta: dict[str, Any],
        effective_slots: int = 1,
    ) -> None:
        self._runtime = runtime
        self.slot_id = int(slot_id)
        self.effective_slots = int(effective_slots)
        self._meta = dict(meta)
        self._episode_ended = False
        self.last_info: dict[str, Any] = {
            "init_state_id": meta.get("layout", meta.get("seed", 0)),
            "slot_id": self.slot_id,
        }

    @property
    def episode_ended(self) -> bool:
        return self._episode_ended

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def get_task_language(self) -> str:
        from robots.robodojo.tasks import resolve_instruction

        return resolve_instruction(self._runtime.env, env_idx=self.slot_id)

    def coordinate_calibration(self) -> dict[str, Any]:
        from robots.robodojo.coordinates import calibrate

        return calibrate(self._runtime.env, env_idx=self.slot_id)

    def get_status(self) -> dict[str, Any]:
        env = self._runtime.env
        idx = self.slot_id
        step = int(env.take_action_cnt[idx])
        limit = int(env.step_lim)
        success = bool(env.is_success(env_idx=idx))
        if success or step >= limit or bool(env.end_flag[idx]):
            self._episode_ended = True
        return {
            "step": step,
            "step_limit": limit,
            "success": success,
        }

    def get_motion_state(self) -> dict[str, Any]:
        return _motion_state(self._runtime.env, env_idx=self.slot_id)

    def get_obs(self) -> dict[str, Any]:
        from robots.robodojo.access import public_observation

        self._runtime.flush_render_if_dirty()
        obs = _obs_dict(self._runtime.env, None, env_idx=self.slot_id)
        return public_observation(obs)

    def plan_arm_path(self, arm: str, target_pose: list[float]) -> dict[str, Any]:
        return _plan_arm_path(self._runtime.env, arm, target_pose, env_idx=self.slot_id)

    def step_joint_trajectory(
        self,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        receipt = self._runtime.step_slot_trajectory(
            self.slot_id,
            arm,
            updates,
            expected_step=expected_step,
            render=render,
        )
        if receipt.get("terminated") or receipt.get("truncated"):
            self._episode_ended = True
        return receipt

    def step_joint_update(
        self,
        arm: str,
        arm_qpos: list[float] | None = None,
        gripper: float | None = None,
        *,
        expected_step: int | None = None,
        capture: bool = False,
        render: bool = True,
    ) -> dict[str, Any]:
        del capture
        return self.step_joint_trajectory(
            arm,
            [{"arm_qpos": arm_qpos, "gripper": gripper}],
            expected_step=expected_step,
            render=render,
        )

    def close(self) -> None:
        # Lifecycle is managed by RoboDojoEpisodeRuntime.close_slot / close.
        return None


class RoboDojoEpisodeRuntime:
    """Persistent in-process Isaac Sim 5.1 / RoboDojo runtime with Cohort packing.

    Eliminates per-episode ``ProcessDaemon`` cold boots (~64 s), Base64 HTTP RPC,
    and ``RLinf`` PYTHONPATH leakage while supporting ``slots_per_worker`` in {1, 8}
    (automatically respecting upstream ``*_random`` clutter cap = 5).
    """

    def __init__(
        self,
        *,
        cuda_device: int | None,
        scratch_dir: Path | None = None,
        assets_path: str | None = None,
        source_root: str | None = None,
        render_quality: str | None = None,
        slots_per_worker: int = 1,
    ) -> None:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("RoboDojo Isaac runtime must start on the main thread")
        self.device = cuda_device
        self._scratch_dir = scratch_dir
        if scratch_dir is not None:
            scratch_dir.mkdir(parents=True, exist_ok=True)
        self._render_quality = _resolve_render_quality(render_quality)
        self._slots_per_worker = max(1, int(slots_per_worker))

        if cuda_device is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)

        import robodojo_runtime

        resolved_source = (
            Path(source_root).expanduser().resolve()
            if source_root
            else robodojo_runtime.source_root()
        )
        os.environ["ROBODOJO_SOURCE_ROOT"] = str(resolved_source)
        os.environ["ROBODOJO_ROOT"] = str(resolved_source)
        if assets_path:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(
                Path(assets_path).expanduser().resolve()
            )
        resolved_assets = str(robodojo_runtime.assets_root())
        os.environ["ROBODOJO_ASSETS_ROOT"] = resolved_assets
        _ensure_curobo_configs(resolved_assets)
        if str(resolved_source) not in sys.path:
            sys.path.insert(0, str(resolved_source))

        # IMPORTANT: Do NOT import curobo before AppLauncher (pip warp shadows omni.warp.core).
        from isaaclab.app import AppLauncher

        exp = _find_headless_rendering_kit() or ""
        kit_parts = list(_COMMON_KIT_FLAGS)
        if self._render_quality == "fast":
            kit_parts.extend(_FAST_KIT_FLAGS)
        if cuda_device is not None:
            kit_parts.append(f"--/renderer/activeGpu={cuda_device}")
        extra_kit = os.environ.get("RPENT_ISAAC_KIT_ARGS", "").strip()
        if extra_kit:
            kit_parts.append(extra_kit)

        self._app = AppLauncher(
            headless=True,
            enable_cameras=True,
            device="cuda:0",
            experience=exp,
            kit_args=" ".join(kit_parts),
        ).app
        self._env: Any = None
        self._scene_key: tuple[Any, ...] | None = None
        self._scene_num_envs: int = 0
        self._orig_real_map_res: dict[str, list[int]] | None = None
        self._render_dirty: bool = True
        self._scene_failed: bool = False
        self._session_to_slot: dict[str, int] = {}
        self._slot_to_session: dict[int, str] = {}
        self._slot_stepped: set[int] = set()
        self._cached_init_key: tuple[int, int, bool] | None = None
        self._cached_init_rel_state: dict[str, Any] | None = None
        self._cached_init_prev_ctrl: dict[str, Any] | None = None

    @property
    def env(self) -> Any:
        if self._env is None:
            raise RuntimeError("RoboDojo scene is not initialized")
        return self._env

    def _apply_real_map_resolution(self) -> None:
        """Override ``CameraManager.REAL_MAP`` resolution before ``create_collect_env()``.

        ``CameraManager`` ignores ``env_cfg.camera`` width/height and computes both
        TiledCamera dimensions and ``get_camera_intrinsics()`` directly from ``REAL_MAP``.
        """
        from env.camera_manager import camera_manager as cm

        real_map = getattr(cm, "REAL_MAP", None)
        if not isinstance(real_map, dict):
            return
        if self._orig_real_map_res is None:
            self._orig_real_map_res = {
                k: list(v["resolution"])
                for k, v in real_map.items()
                if isinstance(v, dict) and "resolution" in v
            }
        for key, orig_res in self._orig_real_map_res.items():
            entry = real_map.get(key)
            if isinstance(entry, dict) and "resolution" in entry:
                entry["resolution"] = (
                    list(_FAST_CAMERA_RESOLUTION)
                    if self._render_quality == "fast"
                    else list(orig_res)
                )

    def flush_render_if_dirty(self) -> None:
        """Flush RTX render passes before camera observation readback."""
        if not self._render_dirty or self._env is None:
            return
        sim_ctx = _isaac_sim_ctx(self._env)
        if sim_ctx is not None:
            for _ in range(_RENDER_FLUSH_FRAMES):
                sim_ctx.render()
        scene = _isaac_scene(self._env)
        if scene is not None and hasattr(scene, "update"):
            scene.update(dt=0.0)
        self._render_dirty = False

    def _reset_scene_all(
        self,
        *,
        task_name: str,
        layout: int,
        seed: int,
        max_episode_steps: int,
        random_mode: bool,
        initial: bool = False,
    ) -> None:
        import torch
        from robodojo_runtime.bridge import _random_reset, _standard_reset

        env = self._env
        env.step_lim = int(max_episode_steps)
        seed_manager = env.seed_manager
        seed_manager.config["seed"] = int(seed)
        seed_manager.init_eval()
        if task_name == "imitate_sorting_sequence":
            _bind_sorting_demo(env, seed_manager.eval_seed)

        with _suppress_sim_render(env, enabled=not initial):
            if random_mode:
                _random_reset(env)
            else:
                _standard_reset(env, [int(layout)] * self._scene_num_envs)
        env.step_lim = int(max_episode_steps)

        # Fetch InteractiveScene AFTER reset() because BaseEnv lazily launches sim on first reset.
        scene = _isaac_scene(env)
        self._slot_stepped.clear()
        self._cached_init_key = (int(layout), int(seed), bool(random_mode))
        slot0 = torch.tensor([0], dtype=torch.long, device=_scene_device(env, scene))
        self._cached_init_rel_state = _slice_scene_state(
            scene.get_state(is_relative=True), slot0
        )
        self._cached_init_prev_ctrl = deepcopy(
            env.robot_manager.control_manager.prev_control[0]
        )
        self._render_dirty = True

    def _restore_slot_initial(self, slot_id: int) -> None:
        """Restore ``slot_id`` to the cached initial state without touching other slots."""
        import torch

        env = self._env
        scene = _isaac_scene(env)
        if self._cached_init_rel_state is None:
            raise RuntimeError("Cached RoboDojo initial state unavailable")
        slot_tensor = torch.tensor(
            [slot_id], dtype=torch.long, device=_scene_device(env, scene)
        )
        scene.reset_to(
            self._cached_init_rel_state, env_ids=slot_tensor, is_relative=True
        )
        scene.write_data_to_sim()
        if self._cached_init_prev_ctrl is not None:
            env.robot_manager.control_manager.prev_control[slot_id] = deepcopy(
                self._cached_init_prev_ctrl
            )
        env.take_action_cnt[slot_id] = 0
        env.end_flag[slot_id] = False
        env.success[slot_id] = True
        ep_len = _isaac_ep_len_buf(env)
        if ep_len is not None:
            ep_len[slot_id] = 0
        unstable = getattr(env, "_rpent_unstable_slots", None)
        if isinstance(unstable, set):
            unstable.discard(slot_id)
        self._slot_stepped.discard(slot_id)
        self._render_dirty = True

    def step_slot_trajectory(
        self,
        slot_id: int,
        arm: str,
        updates: list[dict[str, Any]],
        *,
        expected_step: int | None = None,
        render: bool = False,
    ) -> dict[str, Any]:
        """Step ``slot_id`` across ``updates`` while freezing all idle Cohort slots."""
        import torch
        from robodojo_runtime.bridge import _control_info_from_action

        env = self.env
        before = int(env.take_action_cnt[slot_id])

        def _make_status() -> dict[str, Any]:
            return {
                "step": int(env.take_action_cnt[slot_id]),
                "step_limit": int(env.step_lim),
                "success": bool(env.is_success(env_idx=slot_id)),
            }

        def _make_receipt(rejection: str | None = None) -> dict[str, Any]:
            status = _make_status()
            terminated = bool(status["success"])
            truncated = (not terminated) and (
                status["step"] >= status["step_limit"] or bool(env.end_flag[slot_id])
            )
            out: dict[str, Any] = {
                "step_before": before,
                "step_after": status["step"],
                "executed_actions": status["step"] - before,
                "episode_status": status,
                "terminated": terminated,
                "truncated": truncated,
                "motion_state": _motion_state(env, env_idx=slot_id),
            }
            if rejection is not None:
                out["rejection"] = rejection
            if render:
                from robots.robodojo.access import public_observation

                self.flush_render_if_dirty()
                out["observation"] = public_observation(
                    _obs_dict(env, None, env_idx=slot_id)
                )
            else:
                out["observation"] = None
            return out

        if expected_step is not None and (
            type(expected_step) is not int or expected_step != before
        ):
            return _make_receipt("native action counter differs from expected_step")

        try:
            robot = _motion_robot(env, arm)
            validated: list[tuple[list[float] | None, float | None]] = []
            for item in updates:
                arm_qpos = item.get("arm_qpos")
                gripper = item.get("gripper")
                if arm_qpos is None and gripper is None:
                    raise ValueError("set arm_qpos and/or gripper")
                q = (
                    _arm_target(env, robot, arm_qpos, env_idx=slot_id)
                    if arm_qpos is not None
                    else None
                )
                g = _gripper_value(gripper) if gripper is not None else None
                validated.append((q, g))
        except (ValueError, TypeError) as exc:
            if expected_step is None:
                raise
            return _make_receipt(str(exc))

        pre_status = _make_status()
        if (
            not validated
            or pre_status["success"]
            or pre_status["step"] >= pre_status["step_limit"]
            or bool(env.end_flag[slot_id])
        ):
            return _make_receipt()

        action = _motion_state(env, env_idx=slot_id)["targets"]
        num_envs = self._scene_num_envs
        scene = _isaac_scene(env)
        idle_ids = [i for i in range(num_envs) if i != slot_id]
        idle_tensor = (
            torch.tensor(idle_ids, dtype=torch.long, device=_scene_device(env, scene))
            if idle_ids
            else None
        )

        saved_scene = None
        saved_ep_len = None
        saved_prev_ctrl = None
        saved_cnt = None
        saved_end = None
        saved_succ = None
        if idle_tensor is not None:
            saved_scene = _slice_scene_state(
                scene.get_state(is_relative=False), idle_tensor
            )
            ep_len = _isaac_ep_len_buf(env)
            if ep_len is not None:
                saved_ep_len = ep_len[idle_tensor].clone()
            ctrl_mgr = env.robot_manager.control_manager
            saved_prev_ctrl = {i: deepcopy(ctrl_mgr.prev_control[i]) for i in idle_ids}
            saved_cnt = {i: env.take_action_cnt[i] for i in idle_ids}
            saved_end = {i: env.end_flag[i] for i in idle_ids}
            saved_succ = {i: env.success[i] for i in idle_ids}

        self._slot_stepped.add(slot_id)
        try:
            with _suppress_sim_render(env, enabled=True):
                for q, g in validated:
                    cur_step = int(env.take_action_cnt[slot_id])
                    if cur_step >= int(env.step_lim) or bool(env.end_flag[slot_id]):
                        break
                    if q is not None:
                        action[f"{arm}_arm_joint_state"] = q
                    if g is not None:
                        action[f"{arm}_ee_joint_state"] = [g]
                    flat_action = _policy_action(action)
                    action_type = _infer_action_type(flat_action)
                    control = _control_info_from_action(env, flat_action, action_type)
                    env.take_action_cnt[slot_id] += 1
                    env.apply_target(control, slot_id)
                    if bool(env.is_success(env_idx=slot_id)):
                        break
        finally:
            if idle_tensor is not None and saved_scene is not None:
                scene.reset_to(saved_scene, env_ids=idle_tensor, is_relative=False)
                scene.write_data_to_sim()
                ep_len = _isaac_ep_len_buf(env)
                if ep_len is not None and saved_ep_len is not None:
                    ep_len[idle_tensor] = saved_ep_len
                ctrl_mgr = env.robot_manager.control_manager
                if saved_prev_ctrl is not None:
                    for i, prev in saved_prev_ctrl.items():
                        ctrl_mgr.prev_control[i] = prev
                if saved_cnt is not None:
                    for i, cnt in saved_cnt.items():
                        env.take_action_cnt[i] = cnt
                if saved_end is not None:
                    for i, flag in saved_end.items():
                        env.end_flag[i] = flag
                if saved_succ is not None:
                    for i, succ in saved_succ.items():
                        env.success[i] = succ
            self._render_dirty = True

        return _make_receipt()

    def open_episode(
        self,
        *,
        task_name: str,
        layout: int,
        seed: int,
        env_cfg_type: str = "arx_x5",
        max_episode_steps: int = 10000,
        random_mode: bool = False,
        session_id: str | None = None,
    ) -> RoboDojoSlotEnv:
        """Open (or warm-reuse / Cohort-allocate) a seeded RoboDojo episode."""
        if self._scene_failed:
            raise RuntimeError(
                "RoboDojo scene initialization failed; restart the worker"
            )
        requested_envs = self._slots_per_worker if session_id is not None else 1
        os.environ["ROBODOJO_STEP_LIM"] = str(int(max_episode_steps))
        scene_key = (
            str(task_name),
            str(env_cfg_type),
            bool(random_mode),
            int(requested_envs),
            self._render_quality,
        )

        # Warm reuse / Cohort allocation when task scene matches!
        if self._env is not None and self._scene_key == scene_key:
            sid = session_id or "__default__"
            if sid in self._session_to_slot:
                self.close_slot(sid)
            free_slots = [
                i for i in range(self._scene_num_envs) if i not in self._slot_to_session
            ]
            if not free_slots:
                raise RuntimeError(
                    f"RoboDojo Cohort worker full ({self._scene_num_envs} active slots)"
                )
            slot_id = free_slots[0]
            init_key = (int(layout), int(seed), bool(random_mode))
            if (
                not random_mode
                and self._cached_init_key == init_key
                and self._cached_init_rel_state is not None
            ):
                if slot_id in self._slot_stepped:
                    self._restore_slot_initial(slot_id)
                else:
                    self._env.take_action_cnt[slot_id] = 0
                    self._env.end_flag[slot_id] = False
                    self._env.success[slot_id] = True
            elif not self._slot_to_session:
                self._reset_scene_all(
                    task_name=task_name,
                    layout=int(layout),
                    seed=int(seed),
                    max_episode_steps=int(max_episode_steps),
                    random_mode=bool(random_mode),
                )
            else:
                raise RuntimeError(
                    "RoboDojo Cohort worker cannot mix different layouts concurrently "
                    f"(active={self._cached_init_key}, requested={init_key})"
                )
            self._env.step_lim = int(max_episode_steps)
            self._session_to_slot[sid] = slot_id
            self._slot_to_session[slot_id] = sid
            return RoboDojoSlotEnv(
                self,
                slot_id=slot_id,
                effective_slots=self._scene_num_envs,
                meta={
                    "action_protocol_version": 1,
                    "task": task_name,
                    "layout": int(layout),
                    "seed": int(seed),
                    "env_cfg_type": env_cfg_type,
                    "device_id": int(self.device) if self.device is not None else 0,
                    "num_envs": self._scene_num_envs,
                    "slot_id": slot_id,
                    "max_episode_steps": int(max_episode_steps),
                    "random": bool(random_mode),
                    "episode_protocol": True,
                    "mode": "eval-fair",
                },
            )

        if self._slot_to_session:
            raise RuntimeError(
                f"Cannot switch RoboDojo scene to {task_name!r} while "
                f"{len(self._slot_to_session)} Cohort slots remain open"
            )
        self._release_scene()

        try:
            from robodojo_runtime.bridge import _build_env_cfg
            from src.collect_client.collect_env import create_collect_env

            self._apply_real_map_resolution()
            save_dir = (
                str(self._scratch_dir) if self._scratch_dir is not None else os.getcwd()
            )
            cfg_args = argparse.Namespace(
                task=str(task_name),
                env_cfg_type=str(env_cfg_type),
                num_envs=int(requested_envs),
                cuda_device=0,
                save_dir=save_dir,
            )
            env_cfg = _build_env_cfg(cfg_args)
            if self._render_quality == "fast":
                for k, v in (
                    ("enable_translucency", True),
                    ("enable_reflections", False),
                    ("enable_ambient_occlusion", False),
                ):
                    OmegaConf.update(env_cfg, f"sim.render.{k}", v, force_add=True)
            env = create_collect_env(env_cfg, self._app)
            _release_batch_planners(env)
            self._env = env
            self._scene_key = scene_key
            self._scene_num_envs = int(env.num_envs)
            self._reset_scene_all(
                task_name=task_name,
                layout=int(layout),
                seed=int(seed),
                max_episode_steps=int(max_episode_steps),
                random_mode=bool(random_mode),
                initial=True,
            )
            self.flush_render_if_dirty()

            sid = session_id or "__default__"
            self._session_to_slot[sid] = 0
            self._slot_to_session[0] = sid
            return RoboDojoSlotEnv(
                self,
                slot_id=0,
                effective_slots=self._scene_num_envs,
                meta={
                    "action_protocol_version": 1,
                    "task": task_name,
                    "layout": int(layout),
                    "seed": int(seed),
                    "env_cfg_type": env_cfg_type,
                    "device_id": int(self.device) if self.device is not None else 0,
                    "num_envs": self._scene_num_envs,
                    "slot_id": 0,
                    "max_episode_steps": int(max_episode_steps),
                    "random": bool(random_mode),
                    "episode_protocol": True,
                    "mode": "eval-fair",
                },
            )
        except BaseException:
            self._scene_failed = True
            try:
                self._release_scene()
            except Exception:
                logger.exception("RoboDojo could not release a failed scene")
            raise

    def _release_scene(self) -> None:
        env, self._env = self._env, None
        self._scene_key = None
        self._scene_num_envs = 0
        self._session_to_slot.clear()
        self._slot_to_session.clear()
        self._slot_stepped.clear()
        self._cached_init_key = None
        self._cached_init_rel_state = None
        self._cached_init_prev_ctrl = None
        self._render_dirty = True
        if env is None:
            return
        try:
            # Detach tiled camera annotators cleanly before destroying the capture manager.
            manager = getattr(env, "capture_manager", None) or getattr(
                getattr(env, "obs_manager", None), "capture_manager", None
            )
            if manager is not None:
                for camera in getattr(manager, "tiled_cameras", ()) or ():
                    annotators = getattr(camera, "_annotators", None)
                    rp_path = getattr(camera, "_render_product_path", None)
                    if isinstance(annotators, dict):
                        for ann in list(annotators.values()):
                            try:
                                if rp_path:
                                    ann.detach([rp_path])
                            except Exception:
                                pass
                        annotators.clear()
                destroy = getattr(manager, "destroy", None)
                if callable(destroy):
                    try:
                        destroy()
                    except Exception:
                        pass
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            try:
                import omni.usd

                omni.usd.get_context().new_stage()
                if self._app is not None:
                    self._app.update()
            except Exception:
                pass
        finally:
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    def close_slot(self, session_id: str) -> None:
        slot_id = self._session_to_slot.pop(session_id, None)
        if slot_id is not None:
            self._slot_to_session.pop(slot_id, None)
        if self._scene_failed:
            self._release_scene()
            raise RuntimeError(
                "RoboDojo scene initialization failed; restart the worker"
            )

    def close_episode(self) -> None:
        self.close_slot("__default__")

    def close(self) -> None:
        try:
            self._release_scene()
        finally:
            if self._app is not None:
                app, self._app = self._app, None
                try:
                    import omni.replicator.core as rep

                    rep.orchestrator.stop()
                except Exception:
                    pass
                app.close()
                gc.collect()
