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

"""Unit tests for Tier 1/2 multi-env optimizations, Cohort scheduling, and bug fixes."""

from __future__ import annotations

import io
import pickle
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from robots.rl import geometry
from robots.rl.envs.libero import (
    _grab_language_from_filename,
    _load_init_states_file,
    _rewrite_xml_textures,
)
from robots.rl.perception import CameraCapture
from robots.rl.pool.manager import _task_affinity_key
from robots.rl.protocol.validation import argument_hint
from robots.rl.sim2real import Sim2RealPerturbationConfig, Sim2RealPerturber
from robots.rl.toolkit import ActionBatch
from robots.robodojo.rlinf_env import _bind_sorting_demo
from rpent.tools import ToolResult


def test_back_project_pixels_matches_world_from_depth_opencv_and_usd():
    rng = np.random.default_rng(7)
    h, w = 32, 40
    depth = rng.uniform(0.3, 1.8, size=(h, w)).astype(np.float32)
    depth[0, 0] = np.nan
    depth[3, 5] = 0.0

    k_mat = [[320.0, 0.0, 20.0], [0.0, 320.0, 16.0], [0.0, 0.0, 1.0]]
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    ext[:3, 3] = [0.25, -0.15, 0.85]

    opencv_meta = {"intrinsic_K": k_mat, "extrinsic_cam2world": ext.tolist()}
    full_cv = geometry.world_from_depth(depth, opencv_meta)
    rows = np.array([1, 5, 10, 20, 0, 3])
    cols = np.array([2, 8, 15, 30, 0, 5])
    sparse_cv = geometry.back_project_pixels(depth, rows, cols, opencv_meta)
    np.testing.assert_allclose(sparse_cv[:4], full_cv[rows[:4], cols[:4]], atol=1e-5)
    assert np.isnan(sparse_cv[4]).all()
    assert np.isnan(sparse_cv[5]).all()

    # USD convention: camera_to_world = ext @ diag(1, -1, -1, 1)
    usd_c2w = ext @ np.diag([1.0, -1.0, -1.0, 1.0])
    usd_meta = {"intrinsic_matrix": k_mat, "camera_to_world": usd_c2w.tolist()}
    sparse_usd = geometry.back_project_pixels(depth, rows[:4], cols[:4], usd_meta)
    np.testing.assert_allclose(sparse_usd, sparse_cv[:4], atol=1e-5)


def test_camera_capture_2d_depth_sampling_and_rgb_eviction():
    rgb = np.full((24, 32, 3), 128, dtype=np.uint8)
    depth = np.full((24, 32), 0.75, dtype=np.float32)
    cal = {
        "intrinsic_K": [[200.0, 0.0, 16.0], [0.0, 200.0, 12.0], [0.0, 0.0, 1.0]],
        "extrinsic_cam2world": np.eye(4).tolist(),
    }
    cap = CameraCapture(raw_rgb=rgb, annotated_rgb=rgb, depth_m=depth, calibration=cal)
    assert cap.shape == (24, 32)
    pt = cap.sample_pixel(12, 16)
    np.testing.assert_allclose(pt, [0.0, 0.0, 0.75], atol=1e-5)
    box_pts = cap.sample_box(8, 10, 16, 20)
    assert box_pts.shape == (80, 3)
    mask = np.zeros((24, 32), dtype=bool)
    mask[10:14, 12:18] = True
    mask_pts = cap.sample_mask(mask)
    assert mask_pts.shape == (24, 3)

    cap._raw_png = b"\x89PNG-fake"
    cap._annotated_png = b"\x89PNG-fake"
    cap.release_uncompressed_rgb()
    assert cap.raw_rgb is None
    assert cap.annotated_rgb is None
    assert cap.shape == (24, 32)


def test_sim2real_2d_depth_fast_path_folds_extrinsic_jitter():
    cfg = Sim2RealPerturbationConfig.stage3_default()
    perturber = Sim2RealPerturber(cfg, episode_seed=42)
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    depth = np.full((32, 32), 0.6, dtype=np.float32)
    depth[0:4, 0:4] = 0.02  # within RealSense blind zone
    cal = {
        "intrinsic_K": [[200.0, 0.0, 16.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]],
        "extrinsic_cam2world": np.eye(4).tolist(),
    }
    rgb2, depth2, cal2 = perturber.perturb_capture(
        "wrist", rgb, depth, cal, step_idx=0
    )
    assert rgb2.shape == rgb.shape
    assert depth2.ndim == 2 and depth2.dtype == np.float32
    assert np.isnan(depth2[0:4, 0:4]).all()
    assert cal2["extrinsic_cam2world"] != cal["extrinsic_cam2world"]


def test_bugfix1_stage3_gripper_delay_triggers_on_reached_status():
    cfg = Sim2RealPerturbationConfig(
        enabled=True,
        gripper_contact_delay_prob=1.0,
        photometric_jitter=0.0,
        rgb_noise_std=0.0,
        blur_prob=0.0,
        depth_noise_a_m=0.0,
        depth_noise_b_m=0.0,
        edge_dropout_prob=0.0,
        specular_hole_ratio=0.0,
        ext_trans_jitter_m=0.0,
        ext_rot_jitter_deg=0.0,
        wrist_trans_jitter_m=0.0,
        wrist_rot_jitter_deg=0.0,
        tcp_residual_m=0.0,
    )
    perturber = Sim2RealPerturber(cfg, episode_seed=1)
    recorded: list[dict] = []

    class _FakePrimitives:
        ended = False
        latest_step = 0
        _perturber = perturber

        def set_gripper(self, opening: float):
            return ToolResult(data={"status": "reached", "opening": opening})

        def terminal_flags(self, state):
            del state
            return {"terminated": False, "truncated": False}

    class _FakeToolkit:
        _primitives = _FakePrimitives()
        workflow_stats = {"batch_calls": 0, "atomic_actions": 0}
        action_error = None
        infrastructure_error = None

        def raise_if_cancelled(self):
            return None

        def frame_version(self, refresh: bool = False):
            del refresh
            return 0

        def solved(self):
            return False

        def _robot_state(self):
            return {}

        def get_env_state(self, *, command, result, elapsed_s, start_frame_version):
            del command, elapsed_s, start_frame_version
            recorded.append(result)
            return ToolResult(data=result)

        def view_env(self, camera="all"):
            del camera
            return ToolResult(data={})

        def robot_state_payload(self):
            return {}

    from robots.rl.toolkit import GripperAction

    batch = ActionBatch(_FakeToolkit())
    out = batch._execute_actions([GripperAction(action="set_gripper", opening=0.0)])
    assert recorded and recorded[0]["status"] == "partial"
    assert recorded[0]["reason"] == "opening_differs"
    assert out.data["results"][0]["status"] == "partial"
    assert out.data["results"][0]["reason"] == "opening_differs"


def test_bugfix2_real_franka_confirm_override_updates_safety_cfg():
    from tools.rl.run_real_franka import build_toolkit_from_config

    cfg = {
        "mode": "single",
        "safety": {"confirm_before_move": False},
        "cameras": {
            "third_person": {"raw_key": "third_person"},
            "wrist": {"raw_key": "wrist_1"},
        },
        "inference": {"image_size": 512, "max_actions_per_call": 3},
    }
    tk = build_toolkit_from_config(
        cfg, task="pick cube", dry_run=True, confirm_override=True
    )
    try:
        assert tk._primitives.safety.confirm_before_move is True
        assert tk._primitives._confirm_move_fn is not None
    finally:
        tk.close()


def test_bugfix3_validation_registers_real_franka_hints():
    single = argument_hint("execute_actions", "real_franka")
    dual = argument_hint("execute_actions", "real_dual_franka")
    assert "move_to" in single and "set_gripper" in single
    assert "selected arm" in dual


def test_bind_sorting_demo_idempotent_and_slot_isolated():
    calls = []

    class _FakeControlMgr:
        def push(self, indices, sequences):
            calls.append(("push", list(indices), len(sequences)))

    class _FakeScene:
        def __init__(self):
            self.robot_manager = SimpleNamespace(control_manager=_FakeControlMgr())
            self.support_arm_action = [[], []]

        def apply_target(self, control, env_idx=0):
            calls.append(("apply", env_idx))
            self.robot_manager.control_manager.push([env_idx], [[{"a": 1}]])

        def query_support_arm_traj(self, env_idx=0):
            calls.append(("query", env_idx))

        def check_support_arm_stable(self, env_idx=0):
            calls.append(("check", env_idx))

    scene = _FakeScene()
    _bind_sorting_demo(scene, eval_seed=7)
    first_apply = scene.apply_target
    _bind_sorting_demo(scene, eval_seed=9)
    # Must NOT double-wrap apply_target across warm reuses!
    assert scene.apply_target is first_apply
    assert scene.eval_seed == 9

    scene.apply_target({}, env_idx=0)
    assert calls.count(("query", 0)) == 1
    assert calls.count(("check", 0)) == 1

    # Unstable mark on idle slot 1 while slot 0 is active must NOT crash slot 0.
    scene._rpent_active_apply_slot = 0
    scene.mark_env_unstable(1)
    assert 1 in scene._rpent_unstable_slots
    with pytest.raises(RuntimeError, match="slot 0"):
        scene.mark_env_unstable(0)


def test_libero_zero_torch_init_loader_and_texture_downscale(tmp_path):
    arr = np.arange(20, dtype=np.float64).reshape(2, 10)
    archive = tmp_path / "sample.pruned_init"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(arr))

    loaded = _load_init_states_file(str(archive))
    np.testing.assert_array_equal(loaded, arr)

    assert (
        _grab_language_from_filename(
            "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.bddl"
        )
        == "turn on the stove and put the moka pot on it"
    )
    assert (
        _grab_language_from_filename("pick_up_the_black_bowl.bddl")
        == "pick up the black bowl"
    )

    big_tex = tmp_path / "big.png"
    Image.fromarray(np.zeros((1024, 1024, 3), dtype=np.uint8)).save(big_tex)
    xml = f'<mujoco><asset><texture name="t" file="{big_tex}"/></asset></mujoco>'
    rewritten = _rewrite_xml_textures(xml, max_dim=512)
    assert str(big_tex) not in rewritten
    out_path = rewritten.split('file="', 1)[1].split('"', 1)[0]
    with Image.open(out_path) as resized:
        assert max(resized.size) == 512


def test_task_affinity_key_groups_robodojo_cohorts_and_pool_lazy_import():
    k1 = _task_affinity_key(
        "robodojo", {"task_name": "put_bottles_into_dustbin", "layout": 3, "seed": 1}
    )
    k2 = _task_affinity_key(
        "robodojo", {"task_name": "put_bottles_into_dustbin", "layout": 4, "seed": 1}
    )
    assert k1 != k2
    assert k1 == "robodojo:put_bottles_into_dustbin:arx_x5:3:1:0"

    # Verify importing robots.rl.pool.worker does NOT pull in fastapi or uvicorn.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, robots.rl.pool.worker; "
            "assert 'fastapi' not in sys.modules and 'uvicorn' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
