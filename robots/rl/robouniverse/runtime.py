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

"""Isolate a single RoboUniverse operable environment from the RPent worker."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import pickle
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_RLINF_DATA_PACKAGE = "rlinf.envs.sim.robouniverse"
_CAMERA_ROLES = ("external", "wrist")
_VERDICTS = ("success", "failure", "inconclusive")
_STARTUP_TIMEOUT_S = 300.0
_OPERATION_TIMEOUT_S = 120.0
_GRADING_TIMEOUT_S = 300.0
_CLOSE_TIMEOUT_S = 10.0
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class RoboUniverseRuntimeError(RuntimeError):
    """The simulator process failed to complete a requested operation."""


class RoboUniverseGradingError(RoboUniverseRuntimeError):
    """The official verifier failed to return a valid task verdict."""


def _recv_exact(connection: socket.socket, remaining: int) -> bytes:
    parts = bytearray()
    while remaining:
        part = connection.recv(min(remaining, 1 << 20))
        if not part:
            raise EOFError("RoboUniverse episode connection closed")
        parts.extend(part)
        remaining -= len(part)
    return bytes(parts)


def _receive(connection: socket.socket) -> Any:
    (size,) = struct.unpack("!I", _recv_exact(connection, 4))
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError(f"RoboUniverse IPC message exceeds {_MAX_MESSAGE_BYTES} bytes")
    return pickle.loads(_recv_exact(connection, size))


def _send(connection: socket.socket, value: Any) -> None:
    payload = pickle.dumps(value, protocol=4)
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError(f"RoboUniverse IPC message exceeds {_MAX_MESSAGE_BYTES} bytes")
    connection.sendall(struct.pack("!I", len(payload)))
    connection.sendall(payload)


def _environment_for_kit(gpu: int | None) -> tuple[int, dict[str, str]]:
    env = dict(os.environ)
    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        devices = visible.split(",")
        if not all(device.strip().isdigit() for device in devices):
            raise ValueError(
                "RoboUniverse's Kit runtime requires numeric CUDA device indices"
            )
        if gpu is None:
            gpu = int(devices[0])
        env.pop("CUDA_VISIBLE_DEVICES")
    device = 0 if gpu is None else gpu
    if type(device) is not int or device < 0:
        raise ValueError("RoboUniverse GPU index must be a nonnegative integer")
    env["EMBODY_SIM_GPU"] = str(device)
    return device, env


def _control_space(task: dict[str, Any]) -> str:
    space = task.get("control_space", "auto")
    if space not in ("auto", "cartesian", "joints"):
        raise ValueError(
            "RoboUniverse control_space must be auto, cartesian, or joints"
        )
    return space


def _episode_parameters(task: dict[str, Any], max_episode_steps: int) -> dict[str, Any]:
    case = task.get("case")
    if (
        not isinstance(case, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case) is None
    ):
        raise ValueError("RoboUniverse task requires a published case ID")
    seed = task.get("seed")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("RoboUniverse seed must be a nonnegative integer")
    if type(max_episode_steps) is not int or max_episode_steps <= 0:
        raise ValueError("RoboUniverse max_episode_steps must be a positive integer")
    return {
        "case": case,
        "seed": seed,
        "robot": task.get("robot"),
        "max_episode_steps": max_episode_steps,
        "control_space": _control_space(task),
    }


class RoboUniverseSession:
    """Own the subprocess for one task and expose its public episode state."""

    def __init__(
        self,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        data_root: str | Path,
        rlinf_root: str | Path,
        sim_python: str | Path,
        gpu: int | None = None,
        output_dir: str | Path | None = None,
        scratch_parent: str | Path | None = None,
    ) -> None:
        """Start a simulator interpreter and reset the selected published case."""
        episode = _episode_parameters(task, max_episode_steps)
        upstream = Path(rlinf_root).expanduser().resolve()
        bridge = upstream / "rlinf" / "envs" / "sim" / "robouniverse"
        if (
            not (bridge / "catalog.py").is_file()
            or not (bridge / "materializer.py").is_file()
        ):
            raise ValueError(
                f"RLinf checkout at {upstream} lacks RoboUniverse catalog and materializer"
            )

        device, env = _environment_for_kit(gpu)
        interpreter = os.path.expanduser(os.fspath(sim_python))
        if os.sep in interpreter:
            interpreter = os.path.abspath(interpreter)
        scratch = (
            None
            if scratch_parent is None
            else Path(scratch_parent).expanduser().resolve()
        )
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        self._connection: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._directory = tempfile.TemporaryDirectory(
            prefix="rpent-robouniverse-", dir=scratch
        )
        work_dir = Path(self._directory.name)
        self._log_path = work_dir / "simulator.log"
        if output_dir is not None:
            logs = Path(output_dir).expanduser().resolve()
            self._log_path = logs / f"{work_dir.name}.log"

        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection, child = socket.socketpair()
            with child, self._log_path.open("wb") as log:
                self._process = subprocess.Popen(
                    [
                        interpreter,
                        os.fspath(Path(__file__).resolve()),
                        str(child.fileno()),
                    ],
                    env=env,
                    cwd=work_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
            opened = self._request(
                "open",
                {
                    **episode,
                    "data_root": str(Path(data_root).expanduser().resolve()),
                    "rlinf_root": str(upstream),
                    "work_dir": str(work_dir),
                    "device": device,
                },
                timeout=_STARTUP_TIMEOUT_S,
            )
            self._set_episode(opened)
        except BaseException:
            self.close()
            raise

    def _set_episode(self, opened: dict[str, Any]) -> None:
        self._metadata = opened["metadata"]
        self._instruction = opened["instruction"]
        self._observation = opened["observation"]
        self._limit = self._metadata["max_episode_steps"]
        self._lower = np.asarray(self._metadata["action_lower"], dtype=np.float64)
        self._upper = np.asarray(self._metadata["action_upper"], dtype=np.float64)
        self._verdict: str | None = None
        self._grading_error: RoboUniverseGradingError | None = None

    @property
    def reusable_case(self) -> str | None:
        """Identify the loaded case while the native process can accept a reset."""
        if (
            self._connection is None
            or self._process is None
            or self._process.poll() is not None
        ):
            return None
        return self._metadata["case"]

    def reopen(self, task: dict[str, Any], max_episode_steps: int) -> None:
        """Reset a loaded case and start a fresh episode in the same process."""
        episode = _episode_parameters(task, max_episode_steps)
        if episode["case"] != self._metadata["case"]:
            raise ValueError("A RoboUniverse process can only reset its loaded case")
        if episode["robot"] not in (None, self._metadata["robot"]):
            raise ValueError(
                f"Case {episode['case']!r} belongs to {self._metadata['robot']!r}"
            )
        opened = self._request("reset", episode, timeout=_STARTUP_TIMEOUT_S)
        self._set_episode(opened)

    def _request(
        self,
        operation: str,
        value: Any = None,
        *,
        timeout: float = _OPERATION_TIMEOUT_S,
    ) -> Any:
        connection = self._connection
        if connection is None:
            raise RoboUniverseRuntimeError("RoboUniverse episode is closed")
        try:
            connection.settimeout(timeout)
            _send(connection, (operation, value))
            reply = _receive(connection)
        except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
            self._disconnect(graceful=False)
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation} did not complete. Simulator log {self._log_path}"
            ) from exc
        error = reply.get("error")
        if error:
            self._disconnect(graceful=False)
            error_type, message = error
            if operation in ("open", "reset") and error_type == "ValueError":
                raise ValueError(message)
            if operation == "finish":
                raise RoboUniverseGradingError(f"{error_type}: {message}")
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation}: {error_type}: {message}"
            )
        return reply["result"]

    def get_task_language(self) -> str:
        """Return the published task instruction."""
        return self._instruction

    def get_env_meta(self) -> dict[str, Any]:
        """Return the action specification and public calibration."""
        return copy.deepcopy(self._metadata)

    def get_obs(self) -> dict[str, Any]:
        """Return the latest two RGB views, proprioception, and step index."""
        return self._observation

    def step_joints(self, target: Any) -> dict[str, Any]:
        """Apply one finite joint position vector within the published limits."""
        if self._verdict is not None or self._grading_error is not None:
            raise RuntimeError("RoboUniverse episode has finished")
        if self._observation["step"] >= self._limit:
            raise RuntimeError("RoboUniverse episode reached its step limit")
        action = np.asarray(target, dtype=np.float64)
        if action.shape != self._lower.shape or not np.all(np.isfinite(action)):
            raise ValueError(
                f"Expected {self._lower.size} finite RoboUniverse joint targets"
            )
        action = np.clip(action, self._lower, self._upper)
        # Pass scalars across Python runtimes, where NumPy versions can differ.
        self._observation = self._request("step", action.tolist())
        return self._observation

    def finish(self) -> dict[str, str]:
        """Run the task verifier at most once and return the cached verdict."""
        if self._grading_error is not None:
            raise self._grading_error
        if self._verdict is None:
            try:
                self._verdict = self._request("finish", timeout=_GRADING_TIMEOUT_S)
            except RoboUniverseGradingError as exc:
                self._grading_error = exc
                raise
        return {"verdict": self._verdict}

    def _disconnect(self, *, graceful: bool) -> None:
        connection, self._connection = self._connection, None
        process, self._process = self._process, None
        try:
            if graceful and connection is not None and process is not None:
                try:
                    connection.settimeout(1.0)
                    _send(connection, ("close", None))
                    process.wait(timeout=_CLOSE_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        finally:
            if process is not None:
                # Packaged backends may start a separate Kit process in this group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if connection is not None:
                connection.close()

    def close(self) -> None:
        """Close the simulator and remove its per-episode working directory."""
        try:
            self._disconnect(graceful=True)
        finally:
            self._directory.cleanup()


def _workspace_entrypoint(value: str) -> Any:
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)


def _camera_metadata(
    workspace: Path, cameras: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    calibrations = {}
    for role, camera in cameras.items():
        calibration_path = camera.get("calibration_path")
        if not calibration_path:
            continue
        path = (workspace / calibration_path).resolve()
        if not path.is_relative_to(workspace):
            raise ValueError(
                f"Camera calibration for {role!r} escapes the task workspace"
            )
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and camera["id"] in data:
                calibrations[role] = data[camera["id"]]
    return calibrations


def _public_observation(
    raw: dict[str, Any], camera_ids: dict[str, str], joint_count: int, step: int
) -> dict[str, Any]:
    rgb = {}
    for role, camera_id in camera_ids.items():
        image = np.asarray(raw["rgb"][camera_id])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"Expected an H×W×3 uint8 RGB image for camera {camera_id!r}"
            )
        rgb[role] = np.ascontiguousarray(image)
    joint_position = np.asarray(raw["proprio"]["joint_position"], dtype=np.float64)
    if joint_position.shape != (joint_count,) or not np.all(
        np.isfinite(joint_position)
    ):
        raise ValueError(f"Expected {joint_count} finite measured joint positions")
    return {"rgb": rgb, "joint_position": joint_position, "step": step}


def _official_verdict(backend: Any, spec: dict[str, Any], work_dir: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="evidence-", dir=work_dir) as path:
        evidence = Path(path)
        exported = backend.export_evidence(evidence)
        if not exported or not exported.get("files"):
            raise ValueError("RoboUniverse export_evidence returned no files")
        evaluate = _workspace_entrypoint(spec["evaluator_entrypoint"])
        verdict = evaluate(run_dir=evidence).get("verdict")
        if verdict not in _VERDICTS:
            raise ValueError(
                f"RoboUniverse verifier returned an invalid verdict {verdict!r}"
            )
        return verdict


def _load_upstream_data_module(directory: Path, name: str) -> ModuleType:
    # Execute the pinned data helper in this private interpreter. The enclosing
    # RLinf packages initialize the training stack, which Isaac does not need.
    qualified_name = f"{_RLINF_DATA_PACKAGE}.{name}"
    spec = importlib.util.spec_from_file_location(
        qualified_name, directory / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot load RLinf RoboUniverse data module {name!r} from {directory}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified_name] = module
    spec.loader.exec_module(module)
    return module


def _episode_seed(spec: dict[str, Any], request: dict[str, Any]) -> int:
    seeds = spec["reset"]["supported_seeds"]
    seed = seeds[0] if request["seed"] is None else request["seed"]
    if seed not in seeds:
        raise ValueError(
            f"Case {request['case']!r} does not support seed {seed}. Supported seeds {seeds}"
        )
    return seed


def _load_task(
    request: dict[str, Any],
) -> tuple[Any, dict[str, str], dict[str, Any], dict[str, Any]]:
    upstream = Path(request["rlinf_root"]).joinpath(*_RLINF_DATA_PACKAGE.split("."))
    catalog = _load_upstream_data_module(upstream, "catalog")
    materializer = _load_upstream_data_module(upstream, "materializer")

    work_dir = Path(request["work_dir"])
    data_root = request["data_root"]
    (record,) = catalog.RoboUniverseCatalog(data_root).select(cases=[request["case"]])
    if request["robot"] is not None and request["robot"] != record.robot:
        raise ValueError(
            f"Case {record.case!r} belongs to the {record.robot!r} robot family"
        )
    task = materializer.TaskMaterializer(
        data_root,
        work_dir,
        asset_cache_dir=os.environ.get("RPENT_ROBOUNIVERSE_ASSET_CACHE"),
        max_cached_tasks=1,
        verify_sha256=True,
    ).materialize(record)
    spec = task.env_spec
    if spec.get("delivery_api") != "operable-env/0.1":
        raise ValueError(
            f"Unsupported RoboUniverse delivery API {spec.get('delivery_api')!r}"
        )
    seed = _episode_seed(spec, request)

    action = spec["action"]
    if action["kind"] != "joint_position_target":
        raise ValueError(f"Expected joint position targets, found {action['kind']!r}")
    names, units = action["names"], action["units"]
    lower, upper = (
        np.asarray(action[bound], dtype=np.float64) for bound in ("lower", "upper")
    )
    shape = (len(names),)
    if (
        not names
        or len(units) != len(names)
        or lower.shape != shape
        or upper.shape != shape
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(lower > upper)
    ):
        raise ValueError("Invalid RoboUniverse action names, units, or bounds")
    cameras = {
        camera.get("role", camera["id"]): camera
        for camera in spec["observation"]["cameras"]
    }
    if not all(role in cameras for role in _CAMERA_ROLES):
        raise ValueError(
            "RoboUniverse task must provide external and wrist RGB cameras"
        )
    camera_ids = {role: cameras[role]["id"] for role in _CAMERA_ROLES}
    workspace = Path(task.workspace_dir).resolve()
    runtime = Path(task.runtime_dir).resolve()
    metadata = {
        "robot": record.robot,
        "case": record.case,
        "seed": seed,
        "max_episode_steps": request["max_episode_steps"],
        "control_space": request["control_space"],
        "archive_sha256": record.sha256,
        "joint_names": names,
        "joint_units": units,
        "action_lower": lower.tolist(),
        "action_upper": upper.tolist(),
        "control_dt_s": spec["timing"]["control_dt_s"],
        "camera_calibration": _camera_metadata(
            workspace, {role: cameras[role] for role in _CAMERA_ROLES}
        ),
    }
    piper_urdf = (
        runtime
        / "models/agilex/piper_isaac_sim/piper_description/urdf/piper_description_v100_camera.urdf"
    )
    if record.robot == "agilex" and piper_urdf.is_file():
        metadata["piper_urdf"] = str(piper_urdf)
    sys.path.insert(0, str(workspace))
    os.chdir(workspace)
    (workspace / "output").mkdir(exist_ok=True)
    create_backend = _workspace_entrypoint(spec["backend_entrypoint"])
    backend = create_backend(
        workspace=workspace, runtime_root=runtime, device=request["device"]
    )
    return (
        backend,
        camera_ids,
        spec,
        {"metadata": metadata, "instruction": task.instruction},
    )


def _robot_mounts(robot: str) -> dict[str, Any]:
    """Read rigid robot links from the live USD stage after a reset."""
    usd = sys.modules.get("omni.usd")
    if usd is None or (stage := usd.get_context().get_stage()) is None:
        return {}
    from pxr import Usd, UsdGeom, UsdPhysics

    joint_name, base_name, tip_name = (
        ("panda_joint1", "panda_link0", "panda_hand")
        if robot == "franka"
        else ("joint1", "arm_base", "link6")
    )
    expected = {"arm"} if robot == "franka" else {"left", "right"}
    stage_scale = UsdGeom.GetStageMetersPerUnit(stage)

    def pose(prim):
        xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        rotation = np.asarray(xform)[:3, :3]
        if not np.allclose(
            rotation @ rotation.T, np.eye(3), atol=1e-5
        ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
            raise ValueError("Robot link frame is not a rigid world transform")
        quat = xform.ExtractRotationQuat()
        return (
            [float(v) * stage_scale for v in xform.ExtractTranslation()],
            [float(quat.GetReal()), *(float(v) for v in quat.GetImaginary())],
        )

    mounts = {}
    for prim in stage.Traverse():
        if prim.GetName() != joint_name or not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        targets = UsdPhysics.RevoluteJoint(prim).GetBody0Rel().GetTargets()
        if len(targets) != 1:
            continue
        base = stage.GetPrimAtPath(targets[0])
        if base.GetName() != base_name:
            continue
        key = "arm"
        if robot == "agilex":
            path = str(base.GetPath()).lower()
            sides = [side for side in expected if side in path]
            if len(sides) != 1:
                continue
            key = sides[0]
        tips = [p for p in Usd.PrimRange(base.GetParent()) if p.GetName() == tip_name]
        if len(tips) != 1 or key in mounts:
            return {}
        base_pos, base_quat = pose(base)
        tip_pos, tip_quat = pose(tips[0])
        mounts[key] = {
            "mount_xyz_m": base_pos,
            "mount_quat_wxyz": base_quat,
            "tip_xyz_m": tip_pos,
            "tip_quat_wxyz": tip_quat,
        }
    return mounts if set(mounts) == expected else {}


def _watch_for_disconnect(connection: socket.socket) -> None:
    """Reap the simulator group if the RPent worker is killed during a command."""
    poll = select.poll()
    events = select.POLLHUP | select.POLLERR | getattr(select, "POLLRDHUP", 0)
    poll.register(connection, events)
    if any(flags & events for _, flags in poll.poll()):
        os.killpg(os.getpgrp(), signal.SIGKILL)


def _serve(connection: socket.socket) -> None:
    threading.Thread(
        target=_watch_for_disconnect, args=(connection,), daemon=True
    ).start()
    backend = None
    try:
        operation, request = _receive(connection)
        if operation != "open":
            raise ValueError("Expected a RoboUniverse open request")
        backend, cameras, spec, opened = _load_task(request)
        metadata = opened["metadata"]
        joint_count = len(metadata["joint_names"])

        def reset_episode(episode: dict[str, Any]) -> dict[str, Any]:
            current = {
                **metadata,
                "seed": _episode_seed(spec, episode),
                "max_episode_steps": episode["max_episode_steps"],
                "control_space": episode["control_space"],
            }
            state = backend.reset(seed=current["seed"])
            if current["control_space"] != "joints":
                try:
                    current["robot_mounts"] = _robot_mounts(current["robot"])
                except (RuntimeError, ValueError):
                    current["robot_mounts"] = {}
            return {
                **opened,
                "metadata": current,
                "observation": _public_observation(state, cameras, joint_count, 0),
            }

        step = 0
        _send(connection, {"result": reset_episode(request)})
        finished = False
        while True:
            operation, value = _receive(connection)
            if operation == "close":
                return
            if operation == "reset":
                result = reset_episode(value)
                step = 0
                finished = False
                _send(connection, {"result": result})
                continue
            if finished:
                raise RuntimeError("RoboUniverse episode has finished")
            if operation == "step":
                state = backend.step(np.asarray(value, dtype=np.float64))
                step += 1
                result = _public_observation(state, cameras, joint_count, step)
            elif operation == "finish":
                finished = True
                result = _official_verdict(backend, spec, Path(request["work_dir"]))
            else:
                raise ValueError(f"Unknown RoboUniverse operation {operation!r}")
            _send(connection, {"result": result})
    except EOFError:
        pass
    except Exception as exc:
        _send(connection, {"error": (type(exc).__name__, str(exc))})
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        _serve(channel)
