#!/usr/bin/env python3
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

"""Zero-shot RL-v2 deployment runner for real single/dual Franka + Robotiq 2F-85.

Connects an OpenAI-compatible VLM server (e.g. SGLang serving Qwen3.5-27B) and
the SAM3 segmentation service to ``RealFrankaRLPrimitives`` (2x RealSense RGB-D)
or ``RealDualFrankaRLPrimitives`` (3x RealSense RGB-D) using the exact same
``RLToolkit``, ``EpisodeConversation``, system prompt, and centimetre tool schema
used during 6-env simulation RL.

Episode termination on real hardware:
  - Operator terminal command at any time: type ``s`` + Enter (mark success),
    ``f`` + Enter (mark failure), or press Ctrl+C (emergency stop).
  - Hard turn cap via ``--max-turns`` (no ``finish`` tool is exposed to the VLM).
  - Optional interactive ``--confirm-before-move`` guardrail prints every target
    TCP pose before motion and requires operator ``y`` confirmation.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    SafetyConfig,
    cli_confirm_move,
)
from robots.rl.protocol.conversation import (
    CompactionConfig,
    EpisodeConversation,
    retry_message,
)
from robots.rl.sft.llm_client import split_inline_thinking
from robots.rl.sft.rollout import _normalize_tool_calls_for_turn
from robots.rl.toolkit import RLToolkit, openai_tool_schemas, render_prompts
from rpent.utils.logging import get_logger

logger = get_logger("real_franka_runner")


class _OperatorMonitor:
    """Non-blocking stdin listener allowing operator completion or abort at any turn."""

    def __init__(self, *, enabled: bool) -> None:
        self._enabled = enabled
        self._events: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._enabled or not sys.stdin.isatty():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            cmd = line.strip().lower()
            if cmd in {"s", "success", "done", "ok"}:
                self._events.put("success")
                return
            if cmd in {"f", "fail", "q", "quit", "stop", "abort"}:
                self._events.put("fail")
                return

    def poll(self) -> str | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


class _DryRunMockFrankaEnv:
    """In-memory mock Franka/DualFranka driver matching FrankaEnv & DualFrankaTCPEnv APIs."""

    def __init__(self, *, mode: str, task: str) -> None:
        self._mode = mode
        self._task = task
        self._pose = np.array([0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._left_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._right_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._grip = 1.0
        self._left_grip = 1.0
        self._right_grip = 1.0
        self.last_info: dict[str, Any] = {"init_state_id": 0}
        self._intrinsic = np.array(
            [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def get_task_language(self) -> str:
        return self._task

    # ---- Single-arm FrankaEnv API ----
    def get_tcp_pose(self) -> np.ndarray:
        return self._pose.copy()

    def get_gripper_position(self) -> float:
        return float(self._grip)

    def get_gripper_open(self) -> bool:
        return bool(self._grip >= 0.5)

    def move_to_pose(self, pose_xyzw: np.ndarray) -> None:
        self._pose = np.asarray(pose_xyzw, dtype=np.float64).copy()

    def set_gripper(self, *, open: bool) -> None:
        self._grip = 1.0 if open else 0.0

    def set_gripper_width(self, opening: float) -> None:
        self._grip = float(np.clip(opening, 0.0, 1.0))

    def get_live_camera_observation(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        return (
            {"third_person": rgb, "wrist_1": rgb.copy()},
            {"third_person": depth, "wrist_1": depth.copy()},
        )

    def get_camera_metadata(self) -> dict[str, dict[str, Any]]:
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        return {"third_person": dict(meta), "wrist_1": dict(meta)}

    # ---- Dual-arm DualFrankaTCPEnv API ----
    def get_arm_tcp_pose(self, arm: str) -> np.ndarray:
        return (self._left_pose if arm == "left" else self._right_pose).copy()

    def get_arm_gripper_position(self, arm: str) -> float:
        return float(self._left_grip if arm == "left" else self._right_grip)

    def move_arm_pose(self, arm: str, pose_xyzw: np.ndarray) -> None:
        arr = np.asarray(pose_xyzw, dtype=np.float64).copy()
        if arm == "left":
            self._left_pose = arr
        else:
            self._right_pose = arr

    def set_arm_gripper(self, arm: str, *, open: bool) -> None:
        val = 1.0 if open else 0.0
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def set_arm_gripper_width(self, arm: str, opening: float) -> None:
        val = float(np.clip(opening, 0.0, 1.0))
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def get_raw_camera_snapshot(self) -> dict[str, Any]:
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        return {
            "raw_frames": {
                "d455": rgb,
                "left_wrist": rgb.copy(),
                "right_wrist": rgb.copy(),
            },
            "raw_depths": {
                "d455": depth,
                "left_wrist": depth.copy(),
                "right_wrist": depth.copy(),
            },
            "camera_meta": {
                "d455": dict(meta),
                "left_wrist": dict(meta),
                "right_wrist": dict(meta),
            },
        }


def _build_hardware_env(cfg: dict[str, Any], *, task: str, dry_run: bool) -> Any:
    mode = str(cfg.get("mode", "single")).lower()
    if dry_run:
        logger.warning("Running in --dry-run-mock mode (no physical robot motion).")
        return _DryRunMockFrankaEnv(mode=mode, task=task)

    hw = cfg.get("hardware", {})
    if mode == "single":
        try:
            from rlinf.envs.real.franka.base import (
                FrankaEnv,  # type: ignore[import-not-found]
            )
        except ImportError as exc:
            raise RuntimeError(
                "Could not import rlinf.envs.real.franka.base.FrankaEnv. "
                "Install the Franka real-robot stack (franky, pyrealsense2, rlinf) "
                "or pass --dry-run-mock to test without hardware."
            ) from exc
        env = FrankaEnv(**hw)
    elif mode == "dual":
        try:
            from rlinf.envs.real.franka.dual_franka_tcp import (  # type: ignore[import-not-found]
                DualFrankaTCPEnv,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Could not import rlinf.envs.real.franka.dual_franka_tcp.DualFrankaTCPEnv. "
                "Install the Dual-Franka stack or pass --dry-run-mock to test without hardware."
            ) from exc
        env = DualFrankaTCPEnv(**hw)
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'single' or 'dual'.")

    if not hasattr(env, "get_task_language"):
        setattr(env, "get_task_language", lambda: task)
    return env


def _build_sam3_client(endpoint: str | None, timeout_s: float = 30.0) -> Any:
    if not endpoint:
        return None
    from rpent.robots.components.sam3_client import Sam3Client
    from rpent.utils.rpc import make_rpc_client

    return Sam3Client(make_rpc_client(endpoint), timeout_s=timeout_s)


def _call_vlm(
    client: httpx.Client,
    *,
    model_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    resp = client.post(
        f"{model_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def build_toolkit_from_config(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    confirm_override: bool | None = None,
    output_dir: Path | None = None,
    sam3_client: Any = None,
    env_override: Any = None,
) -> RLToolkit:
    mode = str(cfg.get("mode", "single")).lower()
    env_name = "real_dual_franka" if mode == "dual" else "real_franka"
    hw_env = (
        env_override
        if env_override is not None
        else _build_hardware_env(cfg, task=task, dry_run=dry_run)
    )
    robotiq_cfg = RobotiqGeometryConfig.from_mapping(cfg.get("robotiq"))
    safety_cfg = SafetyConfig.from_mapping(cfg.get("safety"))
    confirm = (
        safety_cfg.confirm_before_move
        if confirm_override is None
        else bool(confirm_override)
    )
    if confirm != safety_cfg.confirm_before_move:
        safety_cfg = replace(safety_cfg, confirm_before_move=confirm)
    cameras_cfg = cfg.get("cameras", {})
    raw_keys: dict[str, str] = {}
    calibrations: dict[str, str | np.ndarray] = {}
    for cam_name, cam_spec in cameras_cfg.items():
        if isinstance(cam_spec, dict):
            if cam_spec.get("raw_key"):
                raw_keys[cam_name] = str(cam_spec["raw_key"])
            if cam_spec.get("calibration_yaml") and not dry_run:
                calibrations[cam_name] = str(cam_spec["calibration_yaml"])
            elif dry_run:
                calibrations[cam_name] = np.eye(4, dtype=np.float64)

    inf = cfg.get("inference", {})
    sam3 = (
        sam3_client
        if sam3_client is not None
        else (None if dry_run else _build_sam3_client(inf.get("sam3_endpoint")))
    )

    runtime_kwargs: dict[str, Any] = {
        "env": hw_env,
        "sam3_client": sam3,
        "robotiq_cfg": robotiq_cfg,
        "safety_cfg": safety_cfg,
        "camera_raw_keys": raw_keys or None,
        "camera_calibrations": calibrations or None,
        "confirm_move_fn": cli_confirm_move if confirm else None,
    }
    if mode == "dual":
        runtime_kwargs["t_right_from_left"] = cfg["t_right_from_left"]
        runtime_kwargs["table_height_in_right_base_m"] = float(
            cfg.get("table_height_in_right_base_m", 0.0)
        )
    else:
        runtime_kwargs["table_height_above_base_m"] = float(
            cfg.get("table_height_above_base_m", 0.0)
        )

    return RLToolkit(
        runtime_kwargs=runtime_kwargs,
        environment=env_name,
        output_dir=output_dir,
        record_artifacts=output_dir is not None,
        image_size=int(inf.get("image_size", 512)),
        max_actions_per_call=int(inf.get("max_actions_per_call", 3)),
        reasoning=True,
        include_jaw_mm=bool(inf.get("include_jaw_mm", True)),
    )


def run_real_episode(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    confirm_override: bool | None = None,
    max_turns_override: int | None = None,
    output_dir: Path | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    inf = cfg.get("inference", {})
    max_turns = int(max_turns_override or inf.get("max_turns", 40))
    toolkit = build_toolkit_from_config(
        cfg,
        task=task,
        dry_run=dry_run,
        confirm_override=confirm_override,
        output_dir=output_dir,
    )
    sys_prompt, usr_msg = render_prompts(
        toolkit.environment,
        reasoning=toolkit.reasoning,
        max_actions_per_call=toolkit.max_actions_per_call,
        include_jaw_mm=toolkit.include_jaw_mm,
    )
    tools = openai_tool_schemas(toolkit.list_tools())
    init_obs = toolkit.initial_observation()
    init_cameras = [str(item["camera"]) for item in init_obs.data.get("images", [])]
    conv = EpisodeConversation(
        system_prompt=sys_prompt,
        user_message=usr_msg,
        initial_observation_text=init_obs.to_text(),
        tools=tools,
        environment=toolkit.environment,
        initial_images=list(init_obs.images),
        initial_image_cameras=init_cameras,
        compaction=CompactionConfig(
            strategy="dynamic",
            max_tokens=48000,
            keep_messages=6,
            keep_recent_images=2,
            keep_recent_thinking=2,
        ),
    )

    confirm_active = getattr(toolkit._primitives, "_confirm_move_fn", None) is not None
    # Only spawn background stdin reader when interactive confirm is NOT using stdin.
    monitor = _OperatorMonitor(enabled=not confirm_active)
    monitor.start()
    print(
        f"[RealFranka] Started {toolkit.environment} | task={task!r} | "
        f"max_turns={max_turns} | confirm_before_move={confirm_active}",
        flush=True,
    )
    if not confirm_active:
        print(
            "[RealFranka] Operator controls: type 's' + Enter (success), "
            "'f' + Enter (fail/stop), or Ctrl+C (abort).",
            flush=True,
        )

    started = time.perf_counter()
    stop_reason = "max_turns"
    turns_run = 0
    try:
        with httpx.Client(timeout=300.0, trust_env=False) as client:
            for turn_idx in range(max_turns):
                ev = monitor.poll()
                if ev is not None:
                    toolkit._primitives.mark_operator_complete(
                        success=(ev == "success")
                    )
                    stop_reason = f"operator_{ev}"
                    break
                if toolkit._primitives.ended:
                    stop_reason = (
                        "operator_complete" if toolkit.solved() else "truncated"
                    )
                    break

                turns_run = turn_idx + 1
                conv.maybe_compact()
                messages = conv.wire_messages(inline_base64=True)
                resp = _call_vlm(
                    client,
                    model_url=str(inf["model_url"]),
                    model_name=str(inf["model_name"]),
                    messages=messages,
                    tools=tools,
                    temperature=float(inf.get("temperature", 0.2)),
                    top_p=float(inf.get("top_p", 0.95)),
                    max_tokens=int(inf.get("max_tokens", 4096)),
                    api_key=api_key,
                )
                msg = resp["choices"][0]["message"]
                raw_content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content")
                if not reasoning and raw_content:
                    reasoning, raw_content = split_inline_thinking(raw_content)
                raw_calls = msg.get("tool_calls") or []
                wire_calls, parsed_calls = _normalize_tool_calls_for_turn(
                    raw_calls, turn_idx
                )
                conv.append_assistant(
                    content=raw_content,
                    reasoning_content=reasoning,
                    tool_calls=wire_calls or None,
                )
                if not parsed_calls:
                    r_msg = retry_message(
                        "No tool call was produced. Call view_env, segment, "
                        "back_project, or execute_actions to continue."
                    )
                    conv.messages.append(r_msg)
                    if conv.record_history:
                        conv.full_messages.append(r_msg)
                    continue

                for call in parsed_calls:
                    ev = monitor.poll()
                    if ev is not None:
                        toolkit._primitives.mark_operator_complete(
                            success=(ev == "success")
                        )
                        stop_reason = f"operator_{ev}"
                        break
                    args = call["arguments"]
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError as exc:
                            conv.append_tool_result(
                                tool_call_id=call["id"],
                                tool_name=call["name"],
                                text=json.dumps({"error": f"Invalid JSON: {exc}"}),
                                images=[],
                            )
                            continue
                    print(
                        f"[Turn {turns_run}] tool={call['name']} args={json.dumps(args)}",
                        flush=True,
                    )
                    tool_res = toolkit.execute_tool(call["name"], args)
                    conv.append_tool_result(
                        tool_call_id=call["id"],
                        tool_name=call["name"],
                        text=tool_res.to_text(),
                        images=list(tool_res.images),
                    )
                    if toolkit._primitives.ended:
                        stop_reason = (
                            "operator_complete" if toolkit.solved() else "truncated"
                        )
                        break

                if toolkit._primitives.ended or stop_reason.startswith("operator_"):
                    break
                if confirm_active and sys.stdin.isatty():
                    op = (
                        input(
                            "[Operator] Enter=continue, 's'=mark success & finish, "
                            "'f'=mark fail & finish: "
                        )
                        .strip()
                        .lower()
                    )
                    if op in {"s", "success"}:
                        toolkit._primitives.mark_operator_complete(success=True)
                        stop_reason = "operator_success"
                        break
                    if op in {"f", "fail", "q", "quit"}:
                        toolkit._primitives.mark_operator_complete(success=False)
                        stop_reason = "operator_fail"
                        break
    except KeyboardInterrupt:
        toolkit._primitives.mark_operator_complete(success=False)
        stop_reason = "keyboard_interrupt"
    finally:
        monitor.stop()
        toolkit.close()

    outcome = {
        "environment": toolkit.environment,
        "task": task,
        "success": bool(toolkit.solved()),
        "stop_reason": stop_reason,
        "turns": turns_run,
        "env_steps": toolkit._primitives.env_steps,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    print(f"[RealFranka] Finished: {json.dumps(outcome)}", flush=True)
    return outcome


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot RPent RL-v2 VLM agent on real single/dual Franka."
    )
    parser.add_argument("--config", required=True, help="Path to Franka YAML config.")
    parser.add_argument(
        "--task", required=True, help="Natural language task instruction."
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory to save RGB-D/step artifacts."
    )
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--confirm-before-move",
        dest="confirm",
        action="store_true",
        default=None,
        help="Require interactive operator confirmation before every move_to.",
    )
    parser.add_argument(
        "--no-confirm",
        dest="confirm",
        action="store_false",
        help="Disable interactive move confirmation (autonomous motion).",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Use mock in-memory Franka env instead of connecting to real hardware.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.output_dir) if args.output_dir else None
    run_real_episode(
        cfg,
        task=args.task,
        dry_run=args.dry_run_mock,
        confirm_override=args.confirm,
        max_turns_override=args.max_turns,
        output_dir=out,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
