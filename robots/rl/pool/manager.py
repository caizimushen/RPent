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

"""Async warm GPU worker pool manager with Layer 1 NVML VRAM admission & OOM self-healing."""

from __future__ import annotations

import asyncio
import os
import random
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from robots.rl.envs.registry import DEFAULT_VRAM_POLICY_GB, get_env_spec
from robots.rl.pool.vram import (
    SimPoolCapacityError,
    _GpuVramMonitor,
    _PendingVramTracker,
    _VramReservation,
    is_oom_or_crash_error,
)
from robots.rl.pool.worker import _async_recv, _async_send
from rpent.utils.logging import get_logger

logger = get_logger("rl_sim_pool")

# Kept as module alias for backwards compatibility with callers/tests.
_DEFAULT_VRAM_POLICY_GB = DEFAULT_VRAM_POLICY_GB


@dataclass(eq=False)
class _WorkerHandle:
    worker_id: int
    gpu: int | None
    proc: subprocess.Popen
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    episodes: int = 0
    busy: bool = False
    alive: bool = True
    replaced: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    scratch_dir: Path | None = None
    retained_case: str | None = None

    async def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self.lock:
            self.busy = True
            try:
                await _async_send(self.writer, payload)
                reply = await _async_recv(self.reader)
            except BaseException:
                self.alive = False
                raise
            finally:
                self.busy = False
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "worker error"))
        return reply["result"]

    def kill(self) -> None:
        self.alive = False
        try:
            self.writer.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        if self.scratch_dir is not None:
            shutil.rmtree(self.scratch_dir, ignore_errors=True)


class SimPoolManager:
    """Manages N persistent warm GPU workers and active RL episode sessions."""

    def __init__(
        self,
        *,
        environment: str,
        gpus: list[int],
        num_workers: int,
        sim_python: str,
        sam3_endpoint: str | None,
        sam3_timeout_s: float = 120.0,
        assets_path: str | None = None,
        libero_type: str | None = None,
        max_episodes_per_worker: int = 30,
        sleepable: bool = False,
        max_concurrent_spawns: int = 16,
        log_dir: Path | None = None,
        min_free_vram_gb: float | None = None,
        open_est_vram_gb: float | None = None,
        open_vram_wait_timeout_s: float = 15.0,
        open_oom_retries: int = 3,
        open_oom_backoff_s: float = 3.0,
        vram_cache_ttl_s: float = 1.0,
        vram_provider: Callable[[], dict[int, float]] | None = None,
    ) -> None:
        self.environment = environment
        self._spec = get_env_spec(environment)
        self.gpus = gpus
        self.num_workers = num_workers
        self.sim_python = sim_python
        self.sam3_endpoint = sam3_endpoint
        self.sam3_timeout_s = sam3_timeout_s
        self.assets_path = assets_path
        self.libero_type = libero_type
        self.max_episodes_per_worker = max_episodes_per_worker
        self.sleepable = sleepable
        self.max_concurrent_spawns = max_concurrent_spawns
        self.log_dir = log_dir

        default_min_gb, default_est_gb = self._spec.default_vram_policy_gb
        if min_free_vram_gb is None:
            env_min = os.environ.get("RPENT_MIN_FREE_VRAM_GB")
            min_free_vram_gb = (
                float(env_min) if env_min not in (None, "") else default_min_gb
            )
        if open_est_vram_gb is None:
            env_est = os.environ.get("RPENT_OPEN_EST_VRAM_GB")
            open_est_vram_gb = (
                float(env_est) if env_est not in (None, "") else default_est_gb
            )
        self.min_free_vram_mb = max(0.0, float(min_free_vram_gb)) * 1024.0
        self.open_est_vram_mb = max(0.0, float(open_est_vram_gb)) * 1024.0
        self.open_vram_wait_timeout_s = max(0.0, float(open_vram_wait_timeout_s))
        self.open_oom_retries = max(0, int(open_oom_retries))
        self.open_oom_backoff_s = max(0.0, float(open_oom_backoff_s))
        self._vram_monitor = _GpuVramMonitor(
            cache_ttl_s=vram_cache_ttl_s, provider=vram_provider
        )
        self._pending_vram = _PendingVramTracker()
        self._oom_retries = 0
        self._oom_failures = 0
        self._vram_waits = 0

        self._sock_dir = Path(tempfile.mkdtemp(prefix=f"rpent-{environment}-pool-"))
        self._sock_path = self._sock_dir / "pool.sock"
        self._server: asyncio.AbstractServer | None = None
        self._ready_waiters: dict[
            int, asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]]
        ] = {}
        self._idle: asyncio.Queue[_WorkerHandle] = asyncio.Queue()
        self._sessions: dict[str, _WorkerHandle] = {}
        self._session_cohorts: dict[str, str | None] = {}
        self._workers: set[_WorkerHandle] = set()
        self._next_worker_id = 0
        self._shutting_down = False
        self._sleeping = False
        self._lifecycle_lock = asyncio.Lock()
        self._spawn_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(max_concurrent_spawns)
            if max_concurrent_spawns > 0
            else None
        )

    @property
    def _pending_open_vram_mb(self) -> dict[int, float]:
        return self._pending_vram.snapshot_mb()

    async def start(self) -> None:
        if self._sock_path.exists():
            self._sock_path.unlink()
        self._server = await asyncio.start_unix_server(
            self._on_worker_connect, path=str(self._sock_path)
        )
        await asyncio.gather(
            *(
                self._spawn_worker(self.gpus[i % len(self.gpus)] if self.gpus else None)
                for i in range(self.num_workers)
            )
        )
        logger.info(
            "SimPoolManager(%s) ready: %d warm workers on GPUs %s",
            self.environment,
            len(self._workers),
            self.gpus,
        )

    async def _on_worker_connect(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            ready = await asyncio.wait_for(_async_recv(reader), timeout=180.0)
        except Exception:
            writer.close()
            return
        wid = ready.get("worker_id") if ready.get("ready") else None
        waiter = self._ready_waiters.pop(wid, None)
        if waiter is None or waiter.done():
            writer.close()
            return
        waiter.set_result((reader, writer))

    async def _spawn_worker(
        self, gpu: int | None, *, max_attempts: int = 3
    ) -> _WorkerHandle:
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._spawn_sem is not None:
                    async with self._spawn_sem:
                        return await self._spawn_worker_impl(gpu)
                return await self._spawn_worker_impl(gpu)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts or self._shutting_down or self._sleeping:
                    raise
                logger.warning(
                    "SimPoolManager(%s) worker spawn on GPU %s failed (attempt %d/%d): %s; retrying",
                    self.environment,
                    gpu,
                    attempt,
                    max_attempts,
                    exc,
                )
                await asyncio.sleep(1.0)
        assert last_exc is not None
        raise last_exc

    async def _spawn_worker_impl(self, gpu: int | None) -> _WorkerHandle:
        wid = self._next_worker_id
        self._next_worker_id += 1
        scratch_dir = (
            self._sock_dir / f"worker-{wid}"
            if self._spec.backend_cls.needs_scratch_dir
            else None
        )
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = (
            loop.create_future()
        )
        self._ready_waiters[wid] = waiter

        cmd = [
            self.sim_python,
            "-m",
            "robots.rl.server",
            "worker",
            "--env",
            self.environment,
            "--socket",
            str(self._sock_path),
            "--worker-id",
            str(wid),
            "--sam3-timeout-s",
            str(self.sam3_timeout_s),
        ]
        if gpu is not None:
            cmd.extend(["--gpu", str(gpu)])
        if self.sam3_endpoint:
            cmd.extend(["--sam3-endpoint", self.sam3_endpoint])
        if self.assets_path:
            cmd.extend(["--assets-path", self.assets_path])
        if self.libero_type:
            cmd.extend(["--libero-type", self.libero_type])

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")

        log_fh = subprocess.DEVNULL
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_fh = (self.log_dir / f"{self.environment}_worker_{wid}.log").open("ab")

        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        if log_fh is not subprocess.DEVNULL:
            log_fh.close()

        try:
            deadline = loop.time() + 240.0
            while not waiter.done():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError(
                        f"{self.environment} worker {wid} on GPU {gpu} timed out waiting for ready"
                    )
                rc = proc.poll()
                if rc is not None:
                    raise RuntimeError(
                        f"{self.environment} worker {wid} on GPU {gpu} exited early with code {rc}"
                    )
                try:
                    await asyncio.wait_for(
                        asyncio.shield(waiter), timeout=min(0.5, remaining)
                    )
                except asyncio.TimeoutError:
                    continue
            reader, writer = waiter.result()
            if self._sleeping or self._shutting_down:
                writer.close()
                raise asyncio.CancelledError(
                    "SimPoolManager entered sleep/shutdown during spawn"
                )
        except BaseException:
            self._ready_waiters.pop(wid, None)
            try:
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        logger.warning(
                            "%s worker %d (pid=%d) did not exit within 15s after SIGKILL",
                            self.environment,
                            wid,
                            proc.pid,
                        )
            finally:
                if scratch_dir is not None:
                    shutil.rmtree(scratch_dir, ignore_errors=True)
            raise
        handle = _WorkerHandle(wid, gpu, proc, reader, writer, scratch_dir=scratch_dir)
        self._workers.add(handle)
        await self._idle.put(handle)
        return handle

    async def _replace_worker(self, handle: _WorkerHandle) -> None:
        if handle.replaced:
            return
        handle.replaced = True
        self._workers.discard(handle)
        handle.kill()
        if not self._shutting_down and not self._sleeping:
            try:
                await self._spawn_worker(handle.gpu)
            except Exception:
                logger.exception(
                    "Failed to respawn %s worker on GPU %s",
                    self.environment,
                    handle.gpu,
                )

    async def _sleep_cancellable(self, delay_s: float, is_disconnected=None) -> None:
        if delay_s <= 0:
            return
        deadline = time.monotonic() + delay_s
        while True:
            if self._sleeping or self._shutting_down:
                raise asyncio.CancelledError("SimPoolManager entered sleep/shutdown")
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError("Client disconnected during retry backoff")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.25, remaining))

    async def _acquire_idle_worker(
        self,
        is_disconnected=None,
        *,
        avoid_gpus: set[int] | None = None,
        preferred_case: str | None = None,
    ) -> tuple[_WorkerHandle, _VramReservation | None]:
        """Acquire a live idle worker preferring the GPU with the most free VRAM.

        Applies pre-open VRAM admission gating with NVML FIFO-drain reservation
        reconciliation when ``min_free_vram_mb > 0`` and GPU telemetry is available.
        """
        vram_wait_start: float | None = None
        last_wait_log = 0.0
        avoid = avoid_gpus or set()

        def matches_case(w: _WorkerHandle) -> bool:
            return preferred_case is not None and w.retained_case == preferred_case

        want_vram = bool(self.gpus) and (
            self.min_free_vram_mb > 0.0 or len(set(self.gpus)) > 1
        )

        while True:
            if self._sleeping:
                raise RuntimeError("SimPoolManager is sleeping; call /pool/wake first")
            if self._shutting_down:
                raise asyncio.CancelledError("SimPoolManager is shutting down")
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError(
                    "Client disconnected before acquiring worker"
                )

            if self._idle.empty():
                try:
                    first = await asyncio.wait_for(self._idle.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if not first.alive or first.proc.poll() is not None:
                    asyncio.create_task(self._replace_worker(first))
                    continue
                self._idle.put_nowait(first)

            free_mib = await self._vram_monitor.get_free_mib() if want_vram else {}

            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError(
                    "Client disconnected upon acquiring worker"
                )

            # Atomically inspect all currently idle workers without yielding.
            live_candidates: list[_WorkerHandle] = []
            while not self._idle.empty():
                cand = self._idle.get_nowait()
                if not cand.alive or cand.proc.poll() is not None:
                    asyncio.create_task(self._replace_worker(cand))
                else:
                    live_candidates.append(cand)

            if not live_candidates:
                continue

            has_gpu_telemetry = bool(free_mib) and any(
                w.gpu is not None and w.gpu in free_mib for w in live_candidates
            )

            if has_gpu_telemetry:
                self._pending_vram.reconcile(free_mib)

                def _eff_free(w: _WorkerHandle) -> float:
                    if w.gpu is None or w.gpu not in free_mib:
                        return float("inf")
                    return free_mib[w.gpu] - self._pending_vram.pending_for_gpu(w.gpu)

                if self.min_free_vram_mb > 0.0:
                    eligible = [
                        w
                        for w in live_candidates
                        if matches_case(w)
                        or w.gpu is None
                        or w.gpu not in free_mib
                        or _eff_free(w) >= self.min_free_vram_mb
                    ]
                else:
                    eligible = live_candidates

                if not eligible:
                    cached = next((w for w in live_candidates if w.retained_case), None)
                    if cached is not None:
                        for cand in live_candidates:
                            if cand is not cached:
                                self._idle.put_nowait(cand)
                        try:
                            await asyncio.wait_for(
                                cached.rpc({"op": "evict_idle"}), timeout=30.0
                            )
                        except asyncio.CancelledError:
                            asyncio.create_task(self._replace_worker(cached))
                            raise
                        except Exception:
                            asyncio.create_task(self._replace_worker(cached))
                        else:
                            cached.retained_case = None
                            self._idle.put_nowait(cached)
                        self._vram_monitor.invalidate()
                        continue
                    idle_gpus = sorted(
                        {w.gpu for w in live_candidates if w.gpu is not None}
                    )
                    for cand in live_candidates:
                        self._idle.put_nowait(cand)
                    now = time.monotonic()
                    if vram_wait_start is None:
                        vram_wait_start = now
                        self._vram_waits += 1
                    waited = now - vram_wait_start
                    if waited >= self.open_vram_wait_timeout_s:
                        eff_snap = {
                            g: round(
                                free_mib[g] - self._pending_vram.pending_for_gpu(g), 0
                            )
                            for g in sorted(free_mib)
                        }
                        raw_snap = {g: round(free_mib[g], 0) for g in sorted(free_mib)}
                        raise SimPoolCapacityError(
                            f"SimPoolManager({self.environment}) timed out after {waited:.1f}s "
                            f"waiting for >= {self.min_free_vram_mb / 1024.0:.1f} GiB free VRAM "
                            f"(idle_gpus={idle_gpus}, effective_free_mib={eff_snap}, raw_free_mib={raw_snap})"
                        )
                    if now - last_wait_log >= 5.0:
                        last_wait_log = now
                        logger.warning(
                            "SimPoolManager(%s) delaying open (waited %.1fs/%.1fs): "
                            "all idle GPUs %s below %.1f GiB effective free VRAM",
                            self.environment,
                            waited,
                            self.open_vram_wait_timeout_s,
                            idle_gpus,
                            self.min_free_vram_mb / 1024.0,
                        )
                    self._vram_monitor.invalidate()
                    await self._sleep_cancellable(0.5, is_disconnected)
                    continue

                chosen = max(
                    eligible,
                    key=lambda w: (
                        matches_case(w),
                        0 if (w.gpu is not None and w.gpu in avoid) else 1,
                        _eff_free(w),
                    ),
                )
            else:
                non_avoid = [
                    w for w in live_candidates if w.gpu is None or w.gpu not in avoid
                ]
                chosen = next(
                    (w for w in live_candidates if matches_case(w)),
                    (non_avoid or live_candidates)[0],
                )

            for cand in live_candidates:
                if cand is not chosen:
                    self._idle.put_nowait(cand)

            reserve_token: _VramReservation | None = None
            if (
                not matches_case(chosen)
                and chosen.gpu is not None
                and self.open_est_vram_mb > 0.0
            ):
                reserve_token = self._pending_vram.reserve(
                    chosen.gpu, self.open_est_vram_mb, free_mib
                )
            return chosen, reserve_token

    async def open_session(
        self, req: dict[str, Any], *, is_disconnected=None
    ) -> dict[str, Any]:
        if self._sleeping:
            raise RuntimeError("SimPoolManager is sleeping; call /pool/wake first")
        avoid_gpus: set[int] = set()
        task = req["task"]
        preferred_case = (
            task.get("case")
            if task.get("reuse_runtime") is True
            and not req.get("record_artifacts", False)
            else None
        )
        for attempt in range(self.open_oom_retries + 1):
            worker, reserve_token = await self._acquire_idle_worker(
                is_disconnected, avoid_gpus=avoid_gpus, preferred_case=preferred_case
            )
            opening = {"op": "open", **req}
            if preferred_case is not None and worker.retained_case == preferred_case:
                opening["require_reuse"] = True
            worker.retained_case = None
            sid = uuid4().hex
            cohort_id = req.get("cohort_id")
            self._sessions[sid] = worker
            self._session_cohorts[sid] = cohort_id
            closed_cleanly = False
            try:
                try:
                    result = await worker.rpc(opening)
                finally:
                    self._pending_vram.release(worker.gpu, reserve_token)
                if sid not in self._sessions or worker.replaced:
                    closed_cleanly = True
                    raise asyncio.CancelledError("Session closed during open")
                if is_disconnected is not None and await is_disconnected():
                    await self.close_session(sid)
                    closed_cleanly = True
                    raise asyncio.CancelledError("Client disconnected during open")
                return {"session_id": sid, **result}
            except asyncio.CancelledError:
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                if not closed_cleanly and not worker.replaced:
                    asyncio.create_task(self._replace_worker(worker))
                raise
            except Exception as exc:
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                if is_oom_or_crash_error(exc, worker):
                    asyncio.create_task(self._replace_worker(worker))
                    self._vram_monitor.invalidate()
                    if worker.gpu is not None:
                        avoid_gpus.add(worker.gpu)
                    if attempt < self.open_oom_retries:
                        self._oom_retries += 1
                        delay = (
                            min(self.open_oom_backoff_s * (2**attempt), 30.0)
                            * random.uniform(0.8, 1.2)
                            if self.open_oom_backoff_s > 0.0
                            else 0.0
                        )
                        logger.warning(
                            "SimPoolManager(%s) open hit OOM/crash on GPU %s "
                            "(attempt %d/%d); recycling worker and retrying in %.1fs: %s",
                            self.environment,
                            worker.gpu,
                            attempt + 1,
                            self.open_oom_retries + 1,
                            delay,
                            exc,
                        )
                        await self._sleep_cancellable(delay, is_disconnected)
                        continue
                    self._oom_failures += 1
                    raise SimPoolCapacityError(
                        f"SimPoolManager({self.environment}) open failed after "
                        f"{self.open_oom_retries + 1} attempts due to GPU OOM/crash: {exc}"
                    ) from exc

                if not worker.replaced and worker.alive and worker.proc.poll() is None:
                    try:
                        receipt = await worker.rpc({"op": "close"})
                        worker.retained_case = receipt.get("retained_case")
                        if not worker.replaced and worker.alive:
                            await self._idle.put(worker)
                    except Exception:
                        asyncio.create_task(self._replace_worker(worker))
                else:
                    asyncio.create_task(self._replace_worker(worker))
                raise
        raise AssertionError("unreachable")

    async def execute(
        self, sid: str, name: str, arguments: dict[str, Any], *, finalize: bool = False
    ) -> dict[str, Any]:
        worker = self._sessions.get(sid)
        if worker is None:
            raise KeyError(f"Unknown session {sid}")
        payload: dict[str, Any] = {
            "op": "execute",
            "name": name,
            "arguments": arguments,
        }
        if finalize:
            payload["finalize"] = True
        try:
            return await worker.rpc(payload)
        except Exception as exc:
            if is_oom_or_crash_error(exc, worker):
                self._sessions.pop(sid, None)
                self._session_cohorts.pop(sid, None)
                self._oom_failures += 1
                self._vram_monitor.invalidate()
                asyncio.create_task(self._replace_worker(worker))
                raise SimPoolCapacityError(
                    f"SimPoolManager({self.environment}) worker OOM/crash during "
                    f"execute on GPU {worker.gpu}: {exc}"
                ) from exc
            raise

    async def close_cohort(self, cohort_id: str) -> dict[str, Any]:
        sids = [
            sid for sid, cid in list(self._session_cohorts.items()) if cid == cohort_id
        ]
        if sids:
            await asyncio.gather(
                *(self.close_session(sid) for sid in sids), return_exceptions=True
            )
        return {"cohort_id": cohort_id, "closed": len(sids)}

    async def close_session(self, sid: str) -> dict[str, Any]:
        self._session_cohorts.pop(sid, None)
        worker = self._sessions.pop(sid, None)
        if worker is None:
            return {"closed": False, "already_closed": True}
        worker.episodes += 1
        at_limit = 0 < self.max_episodes_per_worker <= worker.episodes
        unavailable = not worker.alive or worker.busy or worker.proc.poll() is not None
        if worker.replaced or unavailable:
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}
        try:
            receipt = await asyncio.wait_for(worker.rpc({"op": "close"}), timeout=30.0)
            worker.retained_case = receipt.get("retained_case")
            if at_limit:
                asyncio.create_task(self._replace_worker(worker))
                return {"closed": True, "recycled": True}
            if not worker.replaced and worker.alive:
                await self._idle.put(worker)
            return {"closed": True, "recycled": False}
        except Exception:
            asyncio.create_task(self._replace_worker(worker))
            return {"closed": True, "recycled": True}

    async def sleep(self) -> dict[str, Any]:
        """Release all GPU workers on sleepable collocated nodes before training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            self._sleeping = True
            if self._sessions:
                await asyncio.gather(
                    *(self.close_session(sid) for sid in list(self._sessions)),
                    return_exceptions=True,
                )
            while not self._idle.empty():
                try:
                    self._idle.get_nowait()
                except asyncio.QueueEmpty:
                    break
            for worker in list(self._workers):
                worker.replaced = True
                worker.kill()
            self._workers.clear()
            self._sessions.clear()
            self._session_cohorts.clear()
            logger.info(
                "SimPoolManager(%s) asleep: 0 GPU workers resident", self.environment
            )
            return self.health()

    async def wake(self) -> dict[str, Any]:
        """Respawn warm GPU workers on sleepable collocated nodes after training."""
        async with self._lifecycle_lock:
            if not self.sleepable:
                return self.health()
            if not self._sleeping and len(self._workers) >= self.num_workers:
                return self.health()
            self._sleeping = False
            needed = max(0, self.num_workers - len(self._workers))
            if needed:
                await asyncio.gather(
                    *(
                        self._spawn_worker(
                            self.gpus[i % len(self.gpus)] if self.gpus else None
                        )
                        for i in range(needed)
                    )
                )
            logger.info(
                "SimPoolManager(%s) awake: %d/%d warm workers ready",
                self.environment,
                len(self._workers),
                self.num_workers,
            )
            return self.health()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "environment": self.environment,
            "workers_target": self.num_workers,
            "workers_total": len(self._workers),
            "workers_idle": self._idle.qsize(),
            "active_sessions": len(self._sessions),
            "sleepable": self.sleepable,
            "sleeping": self._sleeping,
            "vram_waits": self._vram_waits,
            "oom_retries": self._oom_retries,
            "oom_failures": self._oom_failures,
        }

    async def shutdown(self) -> None:
        self._shutting_down = True
        self._vram_monitor.shutdown()
        for worker in list(self._workers):
            worker.kill()
        self._workers.clear()
        self._sessions.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if self._sock_path.exists():
            self._sock_path.unlink(missing_ok=True)
        shutil.rmtree(self._sock_dir, ignore_errors=True)
