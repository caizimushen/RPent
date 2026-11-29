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
            raise ValueError(
                "RoboUniverse max_episode_steps must be a positive integer"
            )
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
        self._limit = max_episode_steps
        self._verdict: str | None = None
        self._grading_error: RoboUniverseGradingError | None = None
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
                    "case": case,
                    "seed": seed,
                    "robot": task.get("robot"),
                    "max_episode_steps": max_episode_steps,
                    "data_root": str(Path(data_root).expanduser().resolve()),
                    "rlinf_root": str(upstream),
                    "work_dir": str(work_dir),
                    "device": device,
                },
                timeout=_STARTUP_TIMEOUT_S,
            )
            self._metadata = opened["metadata"]
            self._instruction = opened["instruction"]
            self._observation = opened["observation"]
            self._lower = np.asarray(self._metadata["action_lower"], dtype=np.float64)
            self._upper = np.asarray(self._metadata["action_upper"], dtype=np.float64)
        except BaseException:
            self.close()
            raise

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
            error_type, message = error
            if operation == "open" and error_type == "ValueError":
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
    evidence = work_dir / "evidence"
    evidence.mkdir()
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
    seeds = spec["reset"]["supported_seeds"]
    seed = seeds[0] if request["seed"] is None else request["seed"]
    if seed not in seeds:
        raise ValueError(
            f"Case {record.case!r} does not support seed {seed}. Supported seeds {seeds}"
        )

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
        "joint_names": names,
        "joint_units": units,
        "action_lower": lower.tolist(),
        "action_upper": upper.tolist(),
        "control_dt_s": spec["timing"]["control_dt_s"],
        "camera_calibration": _camera_metadata(
            workspace, {role: cameras[role] for role in _CAMERA_ROLES}
        ),
    }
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
        state = backend.reset(seed=metadata["seed"])
        step = 0
        opened["observation"] = _public_observation(state, cameras, joint_count, step)
        _send(connection, {"result": opened})
        finished = False
        while True:
            operation, value = _receive(connection)
            if operation == "close":
                return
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
