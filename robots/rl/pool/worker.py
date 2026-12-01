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

"""Unix-socket worker subprocess host and binary pickle IPC framing."""

from __future__ import annotations

import argparse
import asyncio
import gc
import os
import pickle
import socket
import struct
import sys
import tempfile
import traceback
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from robots.rl.envs.registry import get_env_spec
from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")


# ---------------------------------------------------------------------------
# Length-prefixed binary framing over Unix domain socket
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        part = conn.recv(n - len(chunks))
        if not part:
            raise EOFError("worker socket closed")
        chunks.extend(part)
    return bytes(chunks)


def _send_msg(conn: socket.socket, obj: Any) -> None:
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("!I", len(body)) + body)


def _recv_msg(conn: socket.socket) -> Any:
    (size,) = struct.unpack("!I", _recv_exact(conn, 4))
    return pickle.loads(_recv_exact(conn, size))


async def _async_send(writer: asyncio.StreamWriter, obj: Any) -> None:
    body = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    writer.write(struct.pack("!I", len(body)) + body)
    await writer.drain()


async def _async_recv(reader: asyncio.StreamReader) -> Any:
    header = await reader.readexactly(4)
    (size,) = struct.unpack("!I", header)
    body = await reader.readexactly(size)
    return pickle.loads(body)


# ---------------------------------------------------------------------------
# Persistent GPU simulator worker subprocess
# ---------------------------------------------------------------------------


def _configure_worker_gpu(environment: str, gpu: int | None) -> None:
    if gpu is None:
        return
    spec = get_env_spec(environment)
    if spec.gpu_mode == "egl":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        from rpent.utils.egl import configure_egl_device

        configure_egl_device(gpu)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)


def _preload_simulator(environment: str, assets_path: str | None) -> None:
    """Import heavy simulator libraries once so episode opens stay warm."""
    get_env_spec(environment).backend_cls().preload(assets_path)


class _WorkerSessionHost:
    """Owns one active simulator scene + RLToolkit inside a worker process."""

    def __init__(
        self,
        environment: str,
        sam3_endpoint: str | None,
        sam3_timeout_s: float,
        assets_path: str | None,
        libero_type: str | None,
        gpu: int | None,
    ) -> None:
        self.environment = environment
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.gpu = gpu
        self._spec = get_env_spec(environment)
        self._backend = self._spec.backend_cls()
        self._sam3 = None
        self._env = None
        self._daemon = None
        self._daemon_log_path: Path | None = None
        self._toolkit = None
        self._robolab_runtime = None

    def start(self, *, scratch_dir: Path | None = None) -> None:
        """Start any runtime owned for the lifetime of this worker."""
        self._backend.start(self, scratch_dir=scratch_dir)

    def _get_sam3(self):
        if self._sam3 is None and self.sam3_endpoint:
            from rpent.robots.components.sam3_client import Sam3Client
            from rpent.utils.rpc import make_rpc_client

            self._sam3 = Sam3Client(
                make_rpc_client(self.sam3_endpoint), timeout_s=self.sam3_timeout_s
            )
        return self._sam3

    def _build_env(
        self,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        record_artifacts: bool = False,
        output_dir: str | None = None,
    ):
        return self._backend.open_episode(
            self,
            task,
            max_episode_steps,
            record_artifacts=record_artifacts,
            output_dir=output_dir,
        )

    def _spawn_remote_env(self, script: str, script_args: list[str], client_factory):
        from rpent.utils.config import get_repo_root
        from rpent.utils.daemon import ProcessDaemon
        from rpent.utils.rpc import make_rpc_client, wait_for_endpoint, wait_for_ready

        fd, log_path_str = tempfile.mkstemp(prefix="rpent-env-", suffix=".log")
        os.close(fd)
        log_file = Path(log_path_str)
        cuda = ["--cuda-device", str(self.gpu)] if self.gpu is not None else []
        daemon = ProcessDaemon(
            name=f"{self.environment}_env",
            cmd=[
                sys.executable,
                str(get_repo_root() / script),
                *script_args,
                "--transport",
                "http",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--parent-watch",
                *cuda,
            ],
            log_path=str(log_file),
        )
        daemon.start()
        try:
            timeout_s = float(os.getenv("RPENT_BENCHMARK_STARTUP_TIMEOUT_S", "300"))
            endpoint = wait_for_endpoint(daemon, timeout_s=timeout_s)
            rpc = make_rpc_client(endpoint)
            wait_for_ready(rpc, timeout_s=60.0)
            self._daemon = daemon
            self._daemon_log_path = log_file
            return client_factory(rpc)
        except BaseException:
            daemon.stop()
            try:
                log_file.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def open(self, req: dict[str, Any]) -> dict[str, Any]:
        self.close()
        from robots.rl.toolkit import RLToolkit, openai_tool_schemas, render_prompts

        task = dict(req["task"])
        task["_require_reuse"] = req.get("require_reuse") is True
        max_episode_steps = int(req.get("max_episode_steps", 10000))
        max_actions = int(req.get("max_actions_per_call", 3))
        raw_image_size = req.get("image_size")
        image_size = None if raw_image_size is None else int(raw_image_size)
        reasoning = bool(req.get("reasoning", True))
        include_jaw_mm = bool(req.get("include_jaw_mm", False))
        record_artifacts = bool(req.get("record_artifacts", False))
        output_dir = req.get("output_dir")
        from rpent.utils.logging import init_output_dir

        init_output_dir(output_dir or tempfile.gettempdir())

        env = self._build_env(
            task,
            max_episode_steps,
            record_artifacts=record_artifacts,
            output_dir=output_dir,
        )
        self._env = env
        runtime_kwargs: dict[str, Any] = {
            "env": env,
            "sam3_client": self._get_sam3(),
            "max_episode_steps": max_episode_steps,
            **self._backend.toolkit_options(task),
        }
        toolkit = RLToolkit(
            runtime_kwargs=runtime_kwargs,
            environment=self.environment,
            output_dir=output_dir,
            record_artifacts=record_artifacts,
            image_size=image_size,
            max_actions_per_call=max_actions,
            reasoning=reasoning,
            include_jaw_mm=include_jaw_mm,
        )
        self._toolkit = toolkit
        primitives = toolkit._primitives
        has_gripper = bool(
            getattr(primitives, "tool_capabilities", {}).get("gripper", True)
        )
        effective_jaw_mm = include_jaw_mm and has_gripper
        toolkit.include_jaw_mm = effective_jaw_mm
        sys_prompt, usr_msg = render_prompts(
            self.environment,
            reasoning=reasoning,
            max_actions_per_call=max_actions,
            include_jaw_mm=effective_jaw_mm,
            native_joint_actions=primitives.native_joint_actions,
            **primitives.episode_options(),
        )
        init_obs = toolkit.initial_observation()
        init_state_id = self._backend.extract_init_state_id(task, env)
        result = {
            "environment": self.environment,
            "system_prompt": sys_prompt,
            "user_message": usr_msg,
            "tools": openai_tool_schemas(toolkit.list_tools()),
            "initial_observation": init_obs.to_text(),
            "image_cameras": [
                str(item["camera"]) for item in init_obs.data.get("images", [])
            ],
            "images": [bytes(img) for img in init_obs.images],
            "init_state_id": init_state_id,
            "done": toolkit.completion_result() is not None,
            "success": bool(toolkit.solved()),
            "truncated": bool(toolkit.truncated),
        }
        if self._spec.finalize_on_exit:
            result["finalize_on_exit"] = True
        return result

    def execute(self, req: dict[str, Any]) -> dict[str, Any]:
        if self._toolkit is None:
            raise RuntimeError("No active session in worker")
        if req.get("finalize"):
            if (
                not self._spec.finalize_on_exit
                or req["name"] != "finish"
                or req["arguments"]
            ):
                raise ValueError(
                    "Evaluator finalization requires a supported session and finish with no arguments"
                )
            result = self._toolkit.finalize_episode()
        else:
            result = self._toolkit.execute_tool(req["name"], req["arguments"])
        return {
            "text": result.to_text(),
            "images": [bytes(img) for img in result.images],
            "done": self._toolkit.completion_result() is not None,
            "success": bool(self._toolkit.solved()),
            "truncated": bool(self._toolkit.truncated),
            "infrastructure_error": self._toolkit.infrastructure_error,
            "sam3_service_errors": list(self._toolkit.sam3_service_errors),
        }

    def _close_env(self) -> None:
        env, self._env = self._env, None
        try:
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception as exc:
            logger.warning("Ignoring env.close() error during worker cleanup: %r", exc)

    def close(self) -> dict[str, Any]:
        """Finalize artifacts and release all session-owned resources."""
        with ExitStack() as resources:
            daemon_log, self._daemon_log_path = self._daemon_log_path, None
            if daemon_log is not None:

                def remove_daemon_log() -> None:
                    try:
                        daemon_log.unlink(missing_ok=True)
                    except OSError:
                        pass

                resources.callback(remove_daemon_log)
            if self._daemon is not None:
                resources.callback(self._daemon.stop)
                self._daemon = None
            resources.callback(self._close_env)
            resources.callback(self._backend.close_episode, self)
            toolkit, self._toolkit = self._toolkit, None
            if toolkit is not None:
                toolkit.close()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        result: dict[str, Any] = {"closed": True}
        if case := self._backend.retained_case:
            result["retained_case"] = case
        return result

    def evict_idle(self) -> dict[str, Any]:
        """Release cached simulator memory for an idle worker."""
        if self._toolkit is not None or self._env is not None:
            raise RuntimeError("Only an idle worker can evict its runtime")
        self._backend.evict_idle()
        return {"evicted": True}

    def shutdown(self) -> None:
        """Close the session and release process-owned simulators."""
        try:
            self.close()
        finally:
            self._backend.shutdown(self)


def _run_worker(args: argparse.Namespace) -> None:
    _configure_worker_gpu(args.env, args.gpu)
    _preload_simulator(args.env, args.assets_path)
    host = _WorkerSessionHost(
        environment=args.env,
        sam3_endpoint=args.sam3_endpoint,
        sam3_timeout_s=args.sam3_timeout_s,
        assets_path=args.assets_path,
        libero_type=args.libero_type,
        gpu=args.gpu,
    )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        host.start(scratch_dir=Path(args.socket).parent / f"worker-{args.worker_id}")
        sock.connect(args.socket)
        _send_msg(
            sock,
            {"ready": True, "worker_id": args.worker_id, "pid": os.getpid()},
        )
        while True:
            try:
                cmd = _recv_msg(sock)
            except EOFError:
                break
            op = cmd.get("op")
            if op == "shutdown":
                host.close()
                _send_msg(sock, {"ok": True, "result": {"shutdown": True}})
                break
            try:
                if op == "open":
                    result = host.open(cmd)
                elif op == "execute":
                    result = host.execute(cmd)
                elif op == "close":
                    result = host.close()
                elif op == "evict_idle":
                    result = host.evict_idle()
                else:
                    raise ValueError(f"Unknown worker op: {op}")
                _send_msg(sock, {"ok": True, "result": result})
            except Exception as exc:
                _send_msg(
                    sock,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                )
    finally:
        try:
            host.shutdown()
        finally:
            sock.close()
