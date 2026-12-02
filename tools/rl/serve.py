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

"""Launch and supervise SAM3 + Sam3Pool + warm simulator pools & routers from YAML."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from robots.rl.server import _raise_nofile_limit
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client, wait_for_ready

logger = get_logger("rpent_serve")


def _spawn(
    name: str,
    cmd: list[str],
    log_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    fh = (log_dir / f"{name}.log").open("ab")
    fh.write(
        f"\n===== [rpent_serve] starting {name} at {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode(
            "utf-8"
        )
    )
    fh.flush()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    fh.close()
    logger.info("Started %s (pid=%d): %s", name, proc.pid, " ".join(cmd))
    return proc


def _terminate_proc(proc: subprocess.Popen, timeout_s: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _probe_http_health(url: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{url}/health", timeout=timeout_s, trust_env=False)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def _probe_rpc_health(url: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    del timeout_s
    client = None
    try:
        client = make_rpc_client(url)
        res = client.call("healthz")
        return res if isinstance(res, dict) else {"ok": True}
    except Exception:
        return None
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def _wait_http_health(
    url: str, proc: subprocess.Popen, timeout_s: float = 600.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Service exited early with code {proc.returncode} ({url})"
            )
        status = _probe_http_health(url, timeout_s=10.0)
        if status is not None:
            return status
        time.sleep(1.0)
    _terminate_proc(proc)
    raise TimeoutError(f"Timed out waiting for {url}/health")


def _build_sim_cmd(
    sim_name: str,
    sim_cfg: dict[str, Any],
    *,
    default_host: str,
    sam3_pool_url: str | None,
    log_dir: Path,
) -> tuple[list[str], str]:
    sim_host = str(sim_cfg.get("host", default_host))
    port = int(sim_cfg["port"])
    sim_py = str(sim_cfg.get("python", sys.executable))
    endpoint = sim_cfg.get("sam3_endpoint", sam3_pool_url)
    cmd = [
        sim_py,
        "-m",
        "robots.rl.server",
        "serve",
        "--env",
        sim_name,
        "--host",
        sim_host,
        "--port",
        str(port),
        "--workers",
        str(int(sim_cfg["workers"])),
        "--sim-python",
        sim_py,
        "--sam3-timeout-s",
        str(float(sim_cfg.get("sam3_timeout_s", 120.0))),
        "--max-episodes-per-worker",
        str(int(sim_cfg.get("max_episodes_per_worker", 30))),
        "--max-concurrent-spawns",
        str(int(sim_cfg.get("max_concurrent_spawns", 16))),
        "--log-dir",
        str(log_dir / sim_name),
    ]
    if endpoint:
        cmd.extend(["--sam3-endpoint", str(endpoint)])
    if sim_cfg.get("sleepable"):
        cmd.append("--sleepable")
    if sim_cfg.get("gpus"):
        cmd.extend(["--gpus", *(str(g) for g in sim_cfg["gpus"])])
    if sim_cfg.get("assets_path"):
        cmd.extend(["--assets-path", str(sim_cfg["assets_path"])])
    if sim_cfg.get("libero_type"):
        cmd.extend(["--libero-type", str(sim_cfg["libero_type"])])
    for yaml_key, flag in (
        ("min_free_vram_gb", "--min-free-vram-gb"),
        ("open_est_vram_gb", "--open-est-vram-gb"),
        ("open_vram_wait_timeout_s", "--open-vram-wait-timeout-s"),
        ("open_oom_retries", "--open-oom-retries"),
        ("open_oom_backoff_s", "--open-oom-backoff-s"),
        ("render_quality", "--render-quality"),
        ("slots_per_worker", "--slots-per-worker"),
    ):
        if sim_cfg.get(yaml_key) is not None:
            cmd.extend([flag, str(sim_cfg[yaml_key])])
    health_host = "127.0.0.1" if sim_host == "0.0.0.0" else sim_host
    return cmd, f"http://{health_host}:{port}"


def main() -> None:
    _raise_nofile_limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated subset of simulators from YAML to launch",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        force=True,
    )

    cfg = yaml.safe_load(args.config.read_text())
    log_dir = Path(cfg["log_dir"])
    host = cfg.get("host", "127.0.0.1")
    common_env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
    only_sims: set[str] | None = (
        {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    )
    procs: list[tuple[str, subprocess.Popen]] = []

    def _shutdown(exit_code: int = 0) -> None:
        logger.info("Stopping all %d RPent services...", len(procs))
        for _name, p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 10.0
        for _name, p in reversed(procs):
            if p.poll() is None:
                try:
                    p.wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    p.kill()
        sys.exit(exit_code)

    signal.signal(signal.SIGINT, lambda *_: _shutdown(0))
    signal.signal(signal.SIGTERM, lambda *_: _shutdown(0))

    try:
        # name -> (cmd, env, health_url, probe_kind) for non-blocking auto-restart
        restartable_specs: dict[str, tuple[list[str], dict[str, str], str, str]] = {}

        # 1. Start local SAM3 backends + Sam3Pool (optional for sim-only nodes)
        sam3_pool_url: str | None = cfg.get("sam3_endpoint")
        if cfg.get("sam3"):
            sam3_cfg = cfg["sam3"]
            sam3_py = sam3_cfg.get("python", sys.executable)
            sam3_host = sam3_cfg.get("host", host)
            backend_host = sam3_cfg.get("backend_host", "127.0.0.1")
            sam3_env = {
                **common_env,
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                **{str(k): str(v) for k, v in (sam3_cfg.get("env") or {}).items()},
                "SAM3_CHECKPOINT_PATH": str(sam3_cfg["checkpoint"]),
            }
            inst_interactivity = bool(sam3_cfg.get("inst_interactivity", True))
            backend_urls: list[str] = []
            base_port = int(sam3_cfg["backend_base_port"])
            for idx, gpu in enumerate(sam3_cfg["gpus"]):
                port = base_port + idx
                url = f"http://{backend_host}:{port}"
                backend_urls.append(url)
                svc_name = f"sam3_{idx}_gpu{gpu}"
                sam3_cmd = [
                    sam3_py,
                    "-m",
                    "rpent.robots.components.sam3_server",
                    "--transport",
                    "http",
                    "--host",
                    backend_host,
                    "--port",
                    str(port),
                    "--cuda-device",
                    str(gpu),
                ]
                if not inst_interactivity:
                    sam3_cmd.append("--no-inst-interactivity")
                procs.append(
                    (
                        svc_name,
                        _spawn(
                            svc_name,
                            sam3_cmd,
                            log_dir,
                            sam3_env,
                        ),
                    )
                )
                restartable_specs[svc_name] = (sam3_cmd, sam3_env, url, "rpc")
            for url in backend_urls:
                client = make_rpc_client(url)
                wait_for_ready(client, timeout_s=240.0)
                client.close()
            logger.info("All %d SAM3 backends ready", len(backend_urls))

            extra_backends = [str(u) for u in (sam3_cfg.get("extra_backends") or [])]
            pool_port = int(sam3_cfg["pool_port"])
            sam3_pool_url = f"http://{sam3_host}:{pool_port}"
            pool_cmd = [
                sam3_py,
                "-m",
                "rpent.robots.components.sam3_pool",
                "--host",
                sam3_host,
                "--port",
                str(pool_port),
                "--max-pending",
                str(int(sam3_cfg.get("max_pending", 256))),
                "--timeout-s",
                str(float(sam3_cfg.get("timeout_s", 100.0))),
                "--backends",
                *backend_urls,
                *extra_backends,
            ]
            procs.append(
                ("sam3_pool", _spawn("sam3_pool", pool_cmd, log_dir, common_env))
            )
            health_sam3_host = "127.0.0.1" if sam3_host == "0.0.0.0" else sam3_host
            sam3_pool_health_url = f"http://{health_sam3_host}:{pool_port}"
            restartable_specs["sam3_pool"] = (
                pool_cmd,
                common_env,
                sam3_pool_health_url,
                "rpc",
            )
            client = make_rpc_client(sam3_pool_health_url)
            wait_for_ready(client, timeout_s=60.0)
            client.close()
            logger.info(
                "Sam3Pool ready at %s (max_pending=%s)",
                sam3_pool_url,
                sam3_cfg.get("max_pending", 256),
            )

        # 2. Start warm simulator pools (optional on router-only nodes)
        sim_procs: list[tuple[str, str, subprocess.Popen]] = []
        for sim_name, sim_cfg in (cfg.get("simulators") or {}).items():
            if only_sims is not None and sim_name not in only_sims:
                continue
            sim_env = {
                **common_env,
                **{str(k): str(v) for k, v in (sim_cfg.get("env") or {}).items()},
            }
            cmd, url = _build_sim_cmd(
                sim_name,
                sim_cfg,
                default_host=host,
                sam3_pool_url=sam3_pool_url,
                log_dir=log_dir,
            )
            svc_name = f"pool_{sim_name}"
            proc = _spawn(svc_name, cmd, log_dir, sim_env)
            procs.append((svc_name, proc))
            restartable_specs[svc_name] = (cmd, sim_env, url, "http")
            sim_procs.append((sim_name, url, proc))

        for sim_name, url, proc in sim_procs:
            status = _wait_http_health(url, proc, timeout_s=600.0)
            logger.info("Simulator pool %s ready at %s: %s", sim_name, url, status)

        # 3. Start multi-host SimPoolRouter frontends (optional)
        router_procs: list[tuple[str, str, subprocess.Popen]] = []
        for router_name, router_cfg in (cfg.get("routers") or {}).items():
            if only_sims is not None and router_name not in only_sims:
                continue
            router_host = router_cfg.get("host", host)
            port = int(router_cfg["port"])
            router_py = str(router_cfg.get("python", sys.executable))
            router_env = {
                **common_env,
                **{str(k): str(v) for k, v in (router_cfg.get("env") or {}).items()},
            }
            cmd = [
                router_py,
                "-m",
                "robots.rl.server",
                "router",
                "--env",
                str(router_cfg.get("env_name", router_name)),
                "--host",
                router_host,
                "--port",
                str(port),
                "--request-timeout-s",
                str(float(router_cfg.get("request_timeout_s", 1800.0))),
                "--backends",
                *(str(b) for b in router_cfg["backends"]),
            ]
            if router_cfg.get("failover_cooldown_s") is not None:
                cmd.extend(
                    ["--failover-cooldown-s", str(router_cfg["failover_cooldown_s"])]
                )
            svc_name = f"router_{router_name}"
            proc = _spawn(svc_name, cmd, log_dir, router_env)
            procs.append((svc_name, proc))
            health_host = "127.0.0.1" if router_host == "0.0.0.0" else router_host
            router_url = f"http://{health_host}:{port}"
            restartable_specs[svc_name] = (cmd, router_env, router_url, "http")
            router_procs.append((router_name, router_url, proc))

        for router_name, url, proc in router_procs:
            status = _wait_http_health(url, proc, timeout_s=120.0)
            logger.info("Simulator router %s ready at %s: %s", router_name, url, status)

        logger.info("ALL SERVICES READY. Monitoring child processes...")
        restart_history: dict[str, list[float]] = {}
        # Non-blocking restart state machine: never stalls supervision of sibling services.
        pending_restarts: dict[str, dict[str, Any]] = {}
        max_restarts_window = 10
        window_s = 1800.0
        health_timeout_s = 600.0

        while True:
            now = time.monotonic()

            # Advance any in-flight restarts without blocking the supervisor loop.
            for name in list(pending_restarts):
                st = pending_restarts[name]
                if st["phase"] == "backoff":
                    if now >= st["start_at"]:
                        cmd, svc_env, url, probe_kind = restartable_specs[name]
                        new_proc = _spawn(name, cmd, log_dir, svc_env)
                        procs[st["idx"]] = (name, new_proc)
                        st["phase"] = "health"
                        st["proc"] = new_proc
                        st["probe_kind"] = probe_kind
                        st["deadline"] = now + health_timeout_s
                elif st["phase"] == "health":
                    proc = st["proc"]
                    if proc.poll() is not None:
                        logger.error(
                            "Restarted %s exited before becoming healthy (code=%s)",
                            name,
                            proc.returncode,
                        )
                        pending_restarts.pop(name, None)
                        continue
                    status = (
                        _probe_rpc_health(st["url"], timeout_s=2.0)
                        if st.get("probe_kind") == "rpc"
                        else _probe_http_health(st["url"], timeout_s=2.0)
                    )
                    if status is not None:
                        logger.info(
                            "Restarted %s ready at %s: %s", name, st["url"], status
                        )
                        pending_restarts.pop(name, None)
                    elif now >= st["deadline"]:
                        logger.error(
                            "Restarted %s timed out waiting for %s after %.0fs; "
                            "killing hung process to retry cleanly",
                            name,
                            st["url"],
                            health_timeout_s,
                        )
                        _terminate_proc(proc)
                        pending_restarts.pop(name, None)

            for idx, (name, proc) in enumerate(list(procs)):
                if name in pending_restarts:
                    continue
                code = proc.poll()
                if code is not None:
                    if name in restartable_specs:
                        hist = [
                            ts
                            for ts in restart_history.get(name, [])
                            if now - ts < window_s
                        ]
                        if len(hist) >= max_restarts_window:
                            raise RuntimeError(
                                f"Service {name} crashed {len(hist)} times within "
                                f"{int(window_s)}s (last exit code {code}); aborting crash loop"
                            )
                        backoff_s = min(60.0, 2.0 * (2 ** min(len(hist), 5)))
                        hist.append(now)
                        restart_history[name] = hist
                        _, _, url, probe_kind = restartable_specs[name]
                        logger.error(
                            "Service %s exited with code %s; scheduling restart in %.1fs "
                            "(attempt %d/%d in %ds window) without blocking sibling services",
                            name,
                            code,
                            backoff_s,
                            len(hist),
                            max_restarts_window,
                            int(window_s),
                        )
                        pending_restarts[name] = {
                            "phase": "backoff",
                            "idx": idx,
                            "start_at": now + backoff_s,
                            "url": url,
                            "probe_kind": probe_kind,
                        }
                    else:
                        raise RuntimeError(
                            f"Service {name} exited unexpectedly with code {code}"
                        )
            time.sleep(2.0)
    except Exception:
        logger.exception("Service supervisor failed; shutting down")
        _shutdown(1)


if __name__ == "__main__":
    main()
