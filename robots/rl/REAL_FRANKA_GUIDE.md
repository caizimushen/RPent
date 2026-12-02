# Real Franka Panda + Robotiq 2F-85 Zero-Shot Deployment Guide

This guide covers deploying a multi-env RL trained RPent VLM policy (e.g., Qwen3.5-27B) **zero-shot** onto physical single-arm (`real_franka`) or dual-arm (`real_dual_franka`) Franka Panda robots equipped with Robotiq 2F-85 parallel-jaw grippers and Intel RealSense RGB-D cameras.

---

## 1. Architecture & 100% Sim-to-Real Contract Parity

Both adapters (`robots/rl/envs/real_franka.py` and `robots/rl/envs/real_dual_franka.py`) reuse the existing hardware drivers (`rlinf.envs.real.franka.base.FrankaEnv` and `rlinf.envs.real.franka.dual_franka_tcp.DualFrankaTCPEnv`) while exposing the exact same `RLToolkit` interface trained in simulation:

| Layer | Single-Arm (`real_franka`) | Dual-Arm (`real_dual_franka`) | Simulation Counterpart |
| :--- | :--- | :--- | :--- |
| **General Frame** | `panda_link0` (`+X` forward, `+Y` left, `+Z` up) | Midpoint of left/right `panda_link0` via `T_right_from_left` | `robolab` / `libero` / `robotwin` / `robodojo` |
| **TCP Definition** | Dynamic Robotiq 2F-85 inner-pad midpoint, 90° Z `grasp_axes` (`+X` closing, `+Z` approach) | Same per arm | Exact match with RoboLab DROID + ManiSkill |
| **Cameras (all RGB-D)** | `third_person` (eye-on-base) + `wrist` (eye-on-hand) | `overview` (eye-on-base) + `left_wrist` + `right_wrist` (eye-on-hand) | 2-view single-arm / 3-view dual-arm (`512×384`) |
| **Perception Tools** | `view_env`, `segment` (SAM3), `back_project` (MAD outlier filter + 1px mask erosion) | Same across all 3 cameras | Stage 3 Sim2Real pipeline |
| **Action Batch** | `execute_actions` (`move_to`, `set_gripper`, `observe`) — **no `finish` tool** | Same with `arm: "left" \| "right"` | Unified RL-v2 schema |
| **Gripper Modes** | `continuous` (`0..1` + `jaw_mm`) **or** `binary` (`<0.5` close / `>=0.5` open) | Same per arm | Switchable in YAML |
| **Termination** | Operator terminal (`s`/`f`/Ctrl+C) + `--max-turns` hard cap | Same | Zero `finish` tool |

---

## 2. Prerequisites & Dependencies

1. **Robot Control Machine (RT kernel recommended)**:
   - `franky` / `libfranka` matching your Franka FCI firmware.
   - `pyrealsense2` (`librealsense2`) with USB 3.0 ports (1 port per RealSense D435/D455).
   - Robotiq 2F-85 RS-485 USB adapter (`chmod a+rw /dev/ttyUSB*` or udev rule).
   - Existing `rlinf.envs.real.franka` package on `PYTHONPATH`.
2. **Inference Services (can run on a GPU server over LAN)**:
   - **VLM**: SGLang / vLLM OpenAI-compatible server serving your RL checkpoint (`--model-url http://<host>:8000/v1`).
   - **SAM3**: RPent SAM3 segmentation RPC server (`--sam3-endpoint http://<host>:9000`).

---

## 3. Hardware Calibration Checklist

### 3.1 Robotiq 2F-85 Mounting Angle (`flange_yaw_offset_rad`)
Our General-Frame grasp convention defines:
- **Tool `+Z`**: approach axis pointing outward from flange through the gripper pads.
- **Tool `+X`**: jaw closing axis (the line along which the two pads move toward each other).

Measure the angle between `panda_link8` `+X` and the Robotiq jaw closing axis:
- Standard RoboLab/DROID mounting rotates by **90°** (`flange_yaw_offset_rad: 1.5707963267948966`).
- Adjust `flange_to_palm_m` (default `0.149 m`) and `finger_length_m` (default `0.055 m`) if you mount a wrist-camera bracket or spacer plate between `panda_link8` and the Robotiq coupling!

### 3.2 Eye-on-Base & Eye-on-Hand Camera Calibration (`easy_handeye`)
All cameras (both overview and wrist RealSense cameras) run `segment` + `back_project`, so **every** camera needs an accurate hand-eye YAML:
- **Single-arm**:
  - `third_person`: eye-on-base calibration `T_base_from_cam` (camera optical frame → `panda_link0`).
  - `wrist`: eye-on-hand calibration `T_flange_from_cam` (camera optical frame → `panda_link8`).
- **Dual-arm**:
  - `overview`: eye-on-base calibration `T_right_base_from_cam` (expressed in `right_base`).
  - `left_wrist`: eye-on-hand calibration `T_left_flange_from_cam`.
  - `right_wrist`: eye-on-hand calibration `T_right_flange_from_cam`.

### 3.3 Dual-Arm Inter-Base Transform (`t_right_from_left`)
Measure the rigid 6-DoF transform `T_right_from_left` mapping points from `left_base` into `right_base` (for example, by touching 4+ shared fiducial points on the table with both arms and solving Kabsch alignment). Place `xyz` and `quat_xyzw` (or a `4×4` matrix) in your YAML config.

### 3.4 Verify Configuration Offline
Copy the example config and run the verifier before enabling robot motion:

```bash
cp robots/rl/configs/real_franka_single.example.yaml my_franka.yaml
# Edit robot_ip, gripper_port, camera serials, calibration YAMLs, and endpoints
python3 tools/rl/verify_real_franka_calib.py --config my_franka.yaml
```

Confirm `"ok": true`, check the reported `tcp_offset_z_mm` at openings `0.0 / 0.5 / 1.0`, and verify dual-arm `left_base_general_m` (`+Y > 0`) vs `right_base_general_m` (`-Y < 0`).

---

## 4. Dry-Run & Zero-Shot Launch

### Step 1 — Dry-Run Without Moving Hardware
Verify prompt rendering, tool schemas, and VLM/SAM3 connectivity using `--dry-run-mock`:

```bash
python3 tools/rl/run_real_franka.py \
  --config my_franka.yaml \
  --task "pick up the red block and place it in the bowl" \
  --dry-run-mock \
  --max-turns 3
```

### Step 2 — Supervised Hardware Run (`--confirm-before-move`)
Always start with `--confirm-before-move` (enabled by default in the example YAMLs) and keep a hand on the Franka physical E-stop:

```bash
python3 tools/rl/run_real_franka.py \
  --config my_franka.yaml \
  --task "pick up the red block and place it in the bowl" \
  --confirm-before-move \
  --output-dir runs/real_franka_demo_01
```

Before every `move_to`, the terminal prints the current and target TCP pose in centimetres and waits for `y` / `n` / `q`. After each turn, press Enter to continue, `s` to mark task success and finish cleanly, or `f` to mark failure and stop.

### Step 3 — Autonomous Hardware Run (`--no-confirm`)
Once calibration accuracy (`<= 1 cm` between `back_project` and TCP touch) and workspace bounds are verified:

```bash
python3 tools/rl/run_real_franka.py \
  --config my_franka.yaml \
  --task "pick up the red block and place it in the bowl" \
  --no-confirm \
  --max-turns 30 \
  --output-dir runs/real_franka_auto_01
```

While running autonomously, type `s` + Enter at any moment to record success and terminate the episode, `f` + Enter to stop as failure, or press `Ctrl+C` to abort immediately.

---

## 5. Safety Guardrails Built into the Adapter
- **Workspace box clipping**: `safety.workspace_min_xyz_m` / `workspace_max_xyz_m` clamp every Cartesian target before stepping.
- **Step rate limits**: `safety.max_step_m` (default `2.5 cm/tick`) and `safety.max_step_rad` (`0.15 rad/tick`).
- **Contact force/torque abort**: external wrench exceeding `max_force_n` (default `35 N`) or `max_torque_nm` (`8 Nm`) aborts motion immediately with `status="partial", reason="contact_force_limit"`.
- **RealSense near-field protection**: depth pixels `< 12 cm` on wrist cameras and `> 2.5 m` are filtered as `NaN`, and `back_project` runs MAD outlier rejection (`3.5σ`) + 1px SAM3 mask erosion by default.
