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

"""Declarative plugin registry (``EnvSpec`` + ``WorkerBackend``) for RL simulators.

Centralizes all per-simulator metadata (cameras, default image sizes, GPU mode,
VRAM admission policy, action batch kind, and worker lifecycle hooks) so adding a
new simulator touches only its adapter module plus one ``EnvSpec`` registration.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from robots.rl.protocol.validation import register_env_action_kind

ActionKind = Literal["single_arm", "position_only", "dual_arm", "mobile", "dynamic"]
GpuMode = Literal["egl", "cuda"]
ResizePolicy = Literal["non_native", "always", "never"]


class WorkerBackend:
    """Lifecycle adapter bridging ``_WorkerSessionHost`` and one simulator family."""

    needs_scratch_dir: bool = False

    def preload(self, assets_path: str | None) -> None:
        """Import heavy simulator libraries once inside the warm worker process."""

    def start(self, host: Any, *, scratch_dir: Path | None = None) -> None:
        """Initialize any persistent worker-lifetime runtime (e.g. Isaac Sim)."""

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        raise NotImplementedError

    def toolkit_options(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return environment-specific toolkit options from the task request."""
        return {}

    def close_episode(self, host: Any) -> None:
        """Release per-episode runtime state (called before generic env/daemon cleanup)."""

    @property
    def retained_case(self) -> str | None:
        """Return the case a worker can reset without opening a new runtime."""
        return None

    def evict_idle(self) -> None:
        """Release a retained episode runtime without stopping the worker."""

    def shutdown(self, host: Any) -> None:
        """Release worker-lifetime runtime state."""

    def extract_init_state_id(self, task: dict[str, Any], env: Any) -> Any:
        init_state_id = task.get("init_state_id")
        if init_state_id is None and hasattr(env, "last_info"):
            init_state_id = env.last_info.get("init_state_id", task.get("seed"))
        if init_state_id is None:
            init_state_id = task.get("seed")
        return init_state_id


# ---------------------------------------------------------------------------
# Built-in WorkerBackends
# ---------------------------------------------------------------------------


class LiberoBackend(WorkerBackend):
    def preload(self, assets_path: str | None) -> None:
        del assets_path
        os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import torch  # noqa: F401

        from robots.rl.envs import libero  # noqa: F401

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del output_dir
        from robots.rl.envs.libero import LocalLiberoEnv

        return LocalLiberoEnv(
            suite=str(task["suite"]),
            task=int(task["task"]),
            seed=int(task["seed"]),
            libero_type=task.get("libero_type") or host.libero_type,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )


class ManiSkillBackend(WorkerBackend):
    def preload(self, assets_path: str | None) -> None:
        del assets_path
        import mani_skill.envs  # noqa: F401

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del record_artifacts, output_dir
        from robots.rl.envs.maniskill import LocalManiSkillEnv

        return LocalManiSkillEnv(
            task_name=str(task["task_name"]),
            seed=int(task["seed"]),
            max_episode_steps=max_episode_steps,
            render_device=0
            if host.gpu is not None
            and os.environ.get("CUDA_VISIBLE_DEVICES") == str(host.gpu)
            else host.gpu,
        )


class MetaWorldBackend(WorkerBackend):
    def preload(self, assets_path: str | None) -> None:
        del assets_path
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import metaworld  # noqa: F401
        import mujoco  # noqa: F401

        import robots.rl.envs.metaworld  # noqa: F401

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del host, record_artifacts, output_dir
        from robots.rl.envs.metaworld import LocalMetaWorldEnv

        seed = int(
            task.get("seed", task.get("task_index", task.get("init_state_id", 0)))
        )
        return LocalMetaWorldEnv(
            task_name=str(task["task_name"]),
            index=seed,
            max_episode_steps=max_episode_steps,
            task_language=task.get("task_language"),
        )


class RoboTwinBackend(WorkerBackend):
    def preload(self, assets_path: str | None) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        if assets_path:
            os.environ["ROBOTWIN_ASSETS_PATH"] = assets_path
            os.environ["ROBOTWIN_ASSETS_ROOT"] = assets_path
        from robots.robotwin import env_server  # noqa: F401

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del output_dir
        from robots.rl.envs.robotwin import LocalRoboTwinEnv

        assets = str(task.get("assets_path") or host.assets_path or "")
        if not assets:
            raise ValueError("RoboTwin worker requires --assets-path")
        return LocalRoboTwinEnv(
            task_name=str(task["task_name"]),
            task_config=str(task.get("task_config", "demo_randomized")),
            seed=int(task["seed"]),
            assets_path=assets,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
        )


class RoboCasaBackend(WorkerBackend):
    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del max_episode_steps, record_artifacts, output_dir
        return host._spawn_remote_env(
            "robots/robocasa/env_server.py",
            [
                "--task-name",
                str(task["task_name"]),
                "--split",
                str(task.get("split", "target")),
                "--seed",
                str(int(task["seed"])),
                "--camera-h",
                "1024",
                "--camera-w",
                "1024",
            ],
            lambda rpc: __import__(
                "robots.robocasa.env_client", fromlist=["RoboCasaEnvClient"]
            ).RoboCasaEnvClient(rpc),
        )


class RoboDojoBackend(WorkerBackend):
    def preload(self, assets_path: str | None) -> None:
        if assets_path:
            os.environ["ROBODOJO_ASSETS_ROOT"] = assets_path

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        del record_artifacts, output_dir
        task_name = str(task["task_name"])
        layout = int(task.get("layout", 0))
        seed = int(task["seed"])
        env_cfg_type = str(task.get("env_cfg_type", "arx_x5"))
        assets = task.get("assets_path") or host.assets_path
        if assets:
            os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets)
        source_root = (
            task.get("source_root")
            or task.get("robodojo_source_root")
            or os.environ.get("ROBODOJO_SOURCE_ROOT")
        )
        script_args = [
            "--task",
            task_name,
            "--layout",
            str(layout),
            "--seed",
            str(seed),
            "--env-cfg-type",
            env_cfg_type,
            "--max-episode-steps",
            str(max_episode_steps),
            "--mode",
            "eval-fair",
            "--episode-protocol",
            "--headless",
            "--enable_cameras",
        ]
        if source_root:
            script_args.extend(["--source-root", str(source_root)])
        expected_meta = {
            "action_protocol_version": 1,
            "task": task_name,
            "layout": layout,
            "seed": seed,
            "env_cfg_type": env_cfg_type,
            "device_id": int(host.gpu) if host.gpu is not None else 0,
            "num_envs": 1,
            "max_episode_steps": max_episode_steps,
            "random": False,
            "episode_protocol": True,
            "mode": "eval-fair",
        }
        return host._spawn_remote_env(
            "robots/robodojo/env_server.py",
            script_args,
            lambda rpc: __import__(
                "robots.robodojo.env_client", fromlist=["RoboDojoEnvClient"]
            ).RoboDojoEnvClient(
                rpc,
                expected_meta=expected_meta,
                record_vpp2_history=False,
            ),
        )

    def extract_init_state_id(self, task: dict[str, Any], env: Any) -> Any:
        del env
        init_state_id = task.get("init_state_id")
        if init_state_id is None:
            init_state_id = int(task.get("layout", task.get("seed", 0)))
        return init_state_id


class RoboLabBackend(WorkerBackend):
    needs_scratch_dir: bool = True

    def start(self, host: Any, *, scratch_dir: Path | None = None) -> None:
        from robots.robolab.episode_server import RoboLabEpisodeRuntime

        host._robolab_runtime = RoboLabEpisodeRuntime(
            cuda_device=host.gpu, scratch_dir=scratch_dir
        )

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        assert host._robolab_runtime is not None
        return host._robolab_runtime.open_episode(
            task=str(task["task_name"]),
            seed=int(task["seed"]),
            max_episode_steps=max_episode_steps,
            save_dir=Path(output_dir) / "native"
            if record_artifacts and output_dir
            else None,
        )

    def close_episode(self, host: Any) -> None:
        if host._robolab_runtime is not None:
            host._env = None
            host._robolab_runtime.close_episode()

    def shutdown(self, host: Any) -> None:
        if host._robolab_runtime is not None:
            host._robolab_runtime.close()

    def extract_init_state_id(self, task: dict[str, Any], env: Any) -> Any:
        del env
        init_state_id = task.get("init_state_id")
        if init_state_id is None:
            init_state_id = int(task["seed"])
        return init_state_id


class RoboUniverseBackend(WorkerBackend):
    """Open official RoboUniverse episodes in an isolated simulator interpreter."""

    needs_scratch_dir: bool = True

    def __init__(self) -> None:
        self._scratch_dir: Path | None = None
        self._session: Any = None

    @property
    def retained_case(self) -> str | None:
        return self._session.reusable_case if self._session is not None else None

    def evict_idle(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.close()

    def close_episode(self, host: Any) -> None:
        if self._session is not None and host._env is self._session:
            if self.retained_case is not None:
                host._env = None
            else:
                self._session = None

    def shutdown(self, host: Any) -> None:
        self.evict_idle()

    def start(self, host: Any, *, scratch_dir: Path | None = None) -> None:
        del host
        self._scratch_dir = scratch_dir

    def open_episode(
        self,
        host: Any,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ) -> Any:
        from robots.rl.robouniverse.runtime import RoboUniverseSession

        data_root = host.assets_path or os.environ.get("ROBOUNIVERSE_DATA_ROOT")
        rlinf_root = os.environ.get("ROBOUNIVERSE_RLINF_ROOT")
        sim_python = os.environ.get("ROBOUNIVERSE_SIM_PYTHON")
        if not data_root or not rlinf_root or not sim_python:
            raise ValueError(
                "RoboUniverse needs --assets-path or ROBOUNIVERSE_DATA_ROOT, "
                "ROBOUNIVERSE_RLINF_ROOT, and ROBOUNIVERSE_SIM_PYTHON"
            )
        reuse = task.get("reuse_runtime") is True and not record_artifacts
        if (
            reuse
            and self.retained_case == task.get("case")
            and self._session is not None
        ):
            try:
                self._session.reopen(task, max_episode_steps)
            except BaseException:
                self.evict_idle()
                raise
            return self._session

        self.evict_idle()
        if task.get("_require_reuse") is True:
            raise RuntimeError("Retained simulator process exited before reuse")
        session = RoboUniverseSession(
            task,
            max_episode_steps,
            data_root=data_root,
            rlinf_root=rlinf_root,
            sim_python=sim_python,
            gpu=host.gpu,
            output_dir=Path(output_dir) / "native"
            if record_artifacts and output_dir
            else None,
            scratch_parent=self._scratch_dir,
        )
        if reuse:
            self._session = session
        return session

    def toolkit_options(self, task: dict[str, Any]) -> dict[str, Any]:
        return {
            "joint_target_ticks": task.get("joint_target_ticks", 1),
            "confirm_finish": task.get("confirm_finish", False),
        }

    def extract_init_state_id(self, task: dict[str, Any], env: Any) -> int:
        del task
        return env.get_env_meta()["seed"]


def _check_robolab_eula() -> None:
    from robots.robolab.access import require_isaac_eula

    require_isaac_eula()


# ---------------------------------------------------------------------------
# Declarative EnvSpec + global registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvSpec:
    """Declarative specification for one RL simulator adapter."""

    name: str
    cameras: tuple[str, ...]
    default_image_size: int | None
    resize_policy: ResizePolicy
    action_kind: ActionKind
    gpu_mode: GpuMode
    default_vram_policy_gb: tuple[float, float]
    primitives_module: str
    primitives_cls_name: str
    backend_cls: type[WorkerBackend]
    refresh_coords_before_action: bool = False
    merge_action_result_fields: bool = True
    pre_serve_check: Callable[[], None] | None = None
    finalize_on_exit: bool = False
    custom_system_prompt: bool = False

    def load_primitives_cls(self) -> type[Any]:
        module = importlib.import_module(self.primitives_module)
        return getattr(module, self.primitives_cls_name)


ENV_SPECS: dict[str, EnvSpec] = {}
CAMERAS: dict[str, tuple[str, ...]] = {}
DEFAULT_IMAGE_SIZE: dict[str, int | None] = {}
DEFAULT_VRAM_POLICY_GB: dict[str, tuple[float, float]] = {}


def register_env(spec: EnvSpec) -> EnvSpec:
    ENV_SPECS[spec.name] = spec
    CAMERAS[spec.name] = spec.cameras
    DEFAULT_IMAGE_SIZE[spec.name] = spec.default_image_size
    DEFAULT_VRAM_POLICY_GB[spec.name] = spec.default_vram_policy_gb
    register_env_action_kind(spec.name, spec.action_kind)
    return spec


def get_env_spec(environment: str) -> EnvSpec:
    try:
        return ENV_SPECS[environment]
    except KeyError as exc:
        raise ValueError(f"Unsupported RL environment: {environment!r}") from exc


def all_env_names() -> tuple[str, ...]:
    return tuple(ENV_SPECS.keys())


def primitive_owner(environment: str) -> type[Any]:
    """Return the primitive adapter class for ``environment``."""
    return get_env_spec(environment).load_primitives_cls()


# Register built-in simulators in canonical order.
for _spec in (
    EnvSpec(
        name="libero",
        cameras=("agentview", "wrist"),
        default_image_size=512,
        resize_policy="non_native",
        action_kind="single_arm",
        gpu_mode="egl",
        default_vram_policy_gb=(2.0, 0.8),
        primitives_module="robots.rl.envs.libero",
        primitives_cls_name="LiberoRLPrimitives",
        backend_cls=LiberoBackend,
        merge_action_result_fields=False,
    ),
    EnvSpec(
        name="robotwin",
        cameras=("head", "left_wrist", "right_wrist"),
        default_image_size=None,  # keeps native 320x240
        resize_policy="never",
        action_kind="dual_arm",
        gpu_mode="cuda",
        default_vram_policy_gb=(5.0, 2.0),
        primitives_module="robots.rl.envs.robotwin",
        primitives_cls_name="RoboTwinRLPrimitives",
        backend_cls=RoboTwinBackend,
    ),
    EnvSpec(
        name="robocasa",
        cameras=("agentview", "agentview_right", "wrist"),
        default_image_size=512,
        resize_policy="non_native",
        action_kind="mobile",
        gpu_mode="egl",
        default_vram_policy_gb=(0.0, 0.0),
        primitives_module="robots.rl.envs.robocasa",
        primitives_cls_name="RoboCasaRLPrimitives",
        backend_cls=RoboCasaBackend,
        refresh_coords_before_action=True,
    ),
    EnvSpec(
        name="robodojo",
        cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
        default_image_size=None,  # keeps native 640x480
        resize_policy="never",
        action_kind="dual_arm",
        gpu_mode="cuda",
        default_vram_policy_gb=(6.0, 3.0),
        primitives_module="robots.rl.envs.robodojo",
        primitives_cls_name="RoboDojoRLPrimitives",
        backend_cls=RoboDojoBackend,
    ),
    EnvSpec(
        name="metaworld",
        cameras=("corner2", "gripperPOV"),
        default_image_size=512,
        resize_policy="non_native",
        action_kind="position_only",
        gpu_mode="egl",
        default_vram_policy_gb=(0.0, 0.0),
        primitives_module="robots.rl.envs.metaworld",
        primitives_cls_name="MetaWorldRLPrimitives",
        backend_cls=MetaWorldBackend,
    ),
    EnvSpec(
        name="robolab",
        cameras=("over_shoulder_left_camera", "wrist_cam"),
        default_image_size=768,  # 1280x720 -> 768x432
        resize_policy="always",
        action_kind="single_arm",
        gpu_mode="cuda",
        default_vram_policy_gb=(6.0, 3.0),
        primitives_module="robots.rl.envs.robolab",
        primitives_cls_name="RoboLabRLPrimitives",
        backend_cls=RoboLabBackend,
        pre_serve_check=_check_robolab_eula,
    ),
    EnvSpec(
        name="maniskill",
        cameras=("base_camera",),
        default_image_size=512,
        resize_policy="non_native",
        action_kind="dynamic",
        gpu_mode="cuda",
        default_vram_policy_gb=(2.0, 0.8),
        primitives_module="robots.rl.envs.maniskill",
        primitives_cls_name="ManiSkillRLPrimitives",
        backend_cls=ManiSkillBackend,
    ),
    EnvSpec(
        name="robouniverse",
        cameras=("external", "wrist"),
        default_image_size=640,
        resize_policy="always",
        action_kind="dynamic",
        gpu_mode="cuda",
        default_vram_policy_gb=(10.0, 8.0),
        primitives_module="robots.rl.envs.robouniverse",
        primitives_cls_name="RoboUniverseRLPrimitives",
        backend_cls=RoboUniverseBackend,
        finalize_on_exit=True,
        custom_system_prompt=True,
    ),
):
    register_env(_spec)
