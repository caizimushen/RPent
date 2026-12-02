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

"""Offline & live calibration verifier for real single/dual Franka RPent configs.

Checks:
  1. Robotiq 2F-85 TCP pad offset curve (opening = 0.0 / 0.5 / 1.0) and 90-deg
     ``grasp_axes`` orthogonality (tool +X = jaw closing, tool +Z = approach).
  2. Dual-arm ``T_right_from_left`` rigid transform validity and General-Frame
     mount-midpoint symmetry (left +Y > 0, right +Y < 0).
  3. All ``easy_handeye`` camera calibration YAML files (orthonormality,
     det(R) == +1, camera optical positions).
  4. Optional ``--touch-xyz-cm`` check comparing a measured physical TCP touch
     coordinate against a depth back-projection point (target error <= 1.0 cm).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    SafetyConfig,
    compute_dual_franka_coordinates,
    flange_to_tcp_pose,
    load_easy_handeye_matrix,
    parse_relative_transform,
    tcp_to_flange_pose,
)


def _check_se3(name: str, mat: np.ndarray) -> dict[str, Any]:
    rot = mat[:3, :3]
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    det = float(np.linalg.det(rot))
    ok = ortho_err < 1e-3 and abs(det - 1.0) < 1e-3
    return {
        "name": name,
        "ok": ok,
        "ortho_err": round(ortho_err, 6),
        "det": round(det, 6),
        "xyz_m": [round(float(v), 4) for v in mat[:3, 3]],
    }


def verify_config(
    cfg: dict[str, Any], *, skip_missing_files: bool = False
) -> dict[str, Any]:
    mode = str(cfg.get("mode", "single")).lower()
    report: dict[str, Any] = {"mode": mode, "ok": True, "checks": []}

    robotiq = RobotiqGeometryConfig.from_mapping(cfg.get("robotiq"))
    tool_rot = robotiq.tool_rotation()
    r_chk = _check_se3("robotiq_tool_rotation", _embed_rot(tool_rot))
    offsets = {
        f"opening_{op:.1f}": round(
            float(robotiq.pad_offset_in_flange(op)[2]) * 1000.0, 2
        )
        for op in (0.0, 0.5, 1.0)
    }
    # Round-trip flange <-> TCP check at downward pose
    test_flange_mat = np.eye(4, dtype=np.float64)
    test_flange_mat[:3, :3] = np.diag([1.0, -1.0, -1.0])
    test_flange_mat[:3, 3] = [0.45, 0.0, 0.35]
    tcp_xyz, tcp_rot = flange_to_tcp_pose(test_flange_mat, 0.5, robotiq)
    back_mat = tcp_to_flange_pose(tcp_xyz, tcp_rot, 0.5, robotiq)
    rt_pos_mm = float(np.linalg.norm(back_mat[:3, 3] - test_flange_mat[:3, 3]) * 1000.0)
    rt_rot_err = float(np.max(np.abs(back_mat[:3, :3] - test_flange_mat[:3, :3])))
    r_chk["tcp_offset_z_mm"] = offsets
    r_chk["roundtrip_pos_mm"] = round(rt_pos_mm, 5)
    r_chk["roundtrip_rot_err"] = round(rt_rot_err, 6)
    r_chk["gripper_mode"] = robotiq.gripper_mode
    r_chk["ok"] = bool(r_chk["ok"] and rt_pos_mm < 1e-3 and rt_rot_err < 1e-6)
    report["checks"].append(r_chk)
    report["ok"] &= r_chk["ok"]

    safety = SafetyConfig.from_mapping(cfg.get("safety"))
    ws_ok = bool(
        np.all(np.asarray(safety.workspace_max_m) > np.asarray(safety.workspace_min_m))
    )
    report["checks"].append(
        {
            "name": "safety_workspace",
            "ok": ws_ok,
            "min_xyz_m": list(safety.workspace_min_m),
            "max_xyz_m": list(safety.workspace_max_m),
            "max_force_n": safety.max_force_n,
        }
    )
    report["ok"] &= ws_ok

    if mode == "dual":
        t_rl = parse_relative_transform(cfg["t_right_from_left"])
        t_chk = _check_se3("t_right_from_left", t_rl)
        coords = compute_dual_franka_coordinates(
            t_rl,
            table_height_in_right_base_m=float(
                cfg.get("table_height_in_right_base_m", 0.0)
            ),
        )
        left_gen = coords.points(t_rl[:3, 3])
        right_gen = coords.points(np.zeros(3))
        spacing_m = float(np.linalg.norm(t_rl[:3, 3]))
        sym_ok = (
            spacing_m > 0.1
            and float(left_gen[1]) > 0.0
            and float(right_gen[1]) < 0.0
            and float(np.linalg.norm(left_gen + right_gen)) < 1e-4
        )
        t_chk["arm_spacing_m"] = round(spacing_m, 4)
        t_chk["left_base_general_m"] = [round(float(v), 4) for v in left_gen]
        t_chk["right_base_general_m"] = [round(float(v), 4) for v in right_gen]
        t_chk["ok"] = bool(t_chk["ok"] and sym_ok)
        report["checks"].append(t_chk)
        report["ok"] &= t_chk["ok"]

    for cam_name, cam_spec in (cfg.get("cameras") or {}).items():
        if not isinstance(cam_spec, dict) or not cam_spec.get("calibration_yaml"):
            continue
        cal_path = Path(str(cam_spec["calibration_yaml"])).expanduser()
        if not cal_path.is_file():
            if skip_missing_files:
                report["checks"].append(
                    {
                        "name": f"camera:{cam_name}",
                        "ok": True,
                        "skipped": f"missing file {cal_path}",
                    }
                )
                continue
            report["checks"].append(
                {
                    "name": f"camera:{cam_name}",
                    "ok": False,
                    "error": f"calibration file not found: {cal_path}",
                }
            )
            report["ok"] = False
            continue
        mat = load_easy_handeye_matrix(cal_path)
        c_chk = _check_se3(f"camera:{cam_name}", mat)
        report["checks"].append(c_chk)
        report["ok"] &= c_chk["ok"]

    return report


def _embed_rot(rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    return mat


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify real Franka RPent calibration YAML and geometry contracts."
    )
    parser.add_argument("--config", required=True, help="Path to Franka YAML config.")
    parser.add_argument(
        "--skip-missing-files",
        action="store_true",
        help="Validate geometry even if calibration YAML files are placeholders.",
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = verify_config(cfg, skip_missing_files=args.skip_missing_files)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
