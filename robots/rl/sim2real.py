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

"""Configurable Sim2Real RGB-D sensor, extrinsics, photometric, and control perturbations.

All observation perturbations run once per capture inside ``RecordedPerception``
before SAM3 and SGLang encoding, guaranteeing identical RGB/depth views for
segmentation, back-projection, and VLM replay (preserving SGLang SHA-256
multimodal prefix checks).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Sim2RealPerturbationConfig:
    """Knobs for Stage 3 Sim2Real observation/control regularization."""

    enabled: bool = False
    # RealSense-like quadratic axial depth noise: sigma(z) = a + b * z^2 (metres).
    depth_noise_a_m: float = 0.001
    depth_noise_b_m: float = 0.006
    # Edge flying-pixel dropout at high depth gradients.
    edge_dropout_prob: float = 0.20
    edge_grad_thresh_m: float = 0.015
    # Random specular / black-surface NaN hole patches.
    specular_hole_ratio: float = 0.04
    specular_patch_size: int = 8
    # RealSense D435 wrist near-field cutoff (< 12 cm -> NaN); never drops full channel.
    wrist_min_depth_m: float = 0.12
    # Per-episode fixed hand-eye calibration residual jitter.
    ext_trans_jitter_m: float = 0.006
    ext_rot_jitter_deg: float = 1.0
    wrist_trans_jitter_m: float = 0.003
    wrist_rot_jitter_deg: float = 0.8
    # Pre-SAM3 photometric & sensor degradation jitter.
    photometric_jitter: float = 0.15
    rgb_noise_std: float = 3.5
    jpeg_quality_min: int = 75
    jpeg_quality_max: int = 95
    blur_prob: float = 0.25
    # Execution residual & gripper contact compliance perturbation.
    tcp_residual_m: float = 0.0025
    gripper_contact_delay_prob: float = 0.05
    # Shared robust 3D point filtering (used in Stage 3 and on Real Franka).
    robust_point_filter: bool = False
    mad_sigma: float = 3.5
    mask_erode_px: int = 0

    @classmethod
    def stage3_default(cls) -> "Sim2RealPerturbationConfig":
        return cls(enabled=True, robust_point_filter=True, mask_erode_px=1)

    @classmethod
    def real_robot_filter(cls) -> "Sim2RealPerturbationConfig":
        """Disable synthetic noise while keeping robust MAD/IQR + mask erosion active."""
        return cls(
            enabled=False, robust_point_filter=True, mad_sigma=3.5, mask_erode_px=1
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> "Sim2RealPerturbationConfig":
        if not raw:
            return cls()
        if raw.get("preset") == "stage3":
            base = cls.stage3_default().__dict__.copy()
            base.update({k: v for k, v in raw.items() if k in base})
            return cls(**base)
        valid = cls().__dict__.copy()
        valid.update({k: v for k, v in raw.items() if k in valid})
        return cls(**valid)

    @classmethod
    def from_env(cls) -> "Sim2RealPerturbationConfig":
        spec = os.environ.get("RPENT_SIM2REAL_CONFIG", "").strip()
        if not spec:
            return cls()
        if spec.lower() in {"stage3", "1", "true", "on"}:
            return cls.stage3_default()
        if spec.startswith("{"):
            return cls.from_mapping(json.loads(spec))
        path = Path(spec).expanduser()
        if path.is_file():
            return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))
        raise ValueError(f"Unsupported RPENT_SIM2REAL_CONFIG value: {spec!r}")


def is_wrist_camera(camera_name: str) -> bool:
    low = camera_name.lower()
    return any(tok in low for tok in ("wrist", "hand_camera", "gripper"))


def erode_mask(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Lightly erode a 2D boolean mask to shed RealSense flying-pixel edges.

    Falls back to the original mask if erosion would leave too few pixels.
    """
    if pixels <= 0 or mask.ndim != 2 or not mask.any():
        return mask
    eroded = binary_erosion(mask, iterations=int(pixels))
    return eroded if int(eroded.sum()) >= 12 else mask


def filter_robust_points(
    points: np.ndarray, *, mad_sigma: float = 3.5, min_keep: int = 8
) -> np.ndarray:
    """Reject 3D depth flying-pixel outliers via per-axis Median Absolute Deviation."""
    if len(points) < max(min_keep, 10):
        return points
    med = np.median(points, axis=0)
    abs_dev = np.abs(points - med)
    mad = np.median(abs_dev, axis=0)
    # 1.4826 scales MAD to Gaussian std; clamp floor to 5 mm so tight flat planes survive.
    scale = np.maximum(1.4826 * mad, 0.005)
    keep = np.all(abs_dev <= float(mad_sigma) * scale, axis=1)
    return points[keep] if int(keep.sum()) >= min_keep else points


def _seed_uint32(seed_key: str) -> int:
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _cam2world_from_calibration(calibration: dict[str, Any]) -> np.ndarray | None:
    if "extrinsic_cam2world" in calibration:
        return np.asarray(calibration["extrinsic_cam2world"], dtype=np.float64)
    if "camera_to_world" in calibration:
        # RoboDojo stores USD (+X right, +Y up, -Z forward); convert to OpenCV axes.
        return np.asarray(calibration["camera_to_world"], dtype=np.float64) @ np.diag(
            [1.0, -1.0, -1.0, 1.0]
        )
    return None


class Sim2RealPerturber:
    """Episode-seeded observation and control perturber for Stage 3 Sim2Real RL."""

    def __init__(
        self,
        config: Sim2RealPerturbationConfig,
        *,
        episode_seed: int = 0,
    ) -> None:
        self.config = config
        self._episode_seed = int(episode_seed)
        self._ep_rng = np.random.default_rng(self._episode_seed)
        self._cam_jitters: dict[str, np.ndarray] = {}
        # Episode-consistent photometric parameters.
        j = float(config.photometric_jitter)
        self._brightness = (
            float(self._ep_rng.uniform(1.0 - j, 1.0 + j)) if j > 0 else 1.0
        )
        self._contrast = float(self._ep_rng.uniform(1.0 - j, 1.0 + j)) if j > 0 else 1.0
        self._gamma = (
            float(self._ep_rng.uniform(1.0 - 0.5 * j, 1.0 + 0.5 * j)) if j > 0 else 1.0
        )
        self._channel_gain = (
            self._ep_rng.uniform(1.0 - 0.5 * j, 1.0 + 0.5 * j, size=(1, 1, 3))
            if j > 0
            else np.ones((1, 1, 3), dtype=np.float64)
        )

    def _extrinsic_jitter(self, camera: str) -> np.ndarray:
        if camera not in self._cam_jitters:
            rng = np.random.default_rng(
                _seed_uint32(f"{self._episode_seed}:ext:{camera}")
            )
            wrist = is_wrist_camera(camera)
            t_lim = (
                self.config.wrist_trans_jitter_m
                if wrist
                else self.config.ext_trans_jitter_m
            )
            r_lim_rad = np.deg2rad(
                self.config.wrist_rot_jitter_deg
                if wrist
                else self.config.ext_rot_jitter_deg
            )
            mat = np.eye(4, dtype=np.float64)
            if r_lim_rad > 0:
                axis = rng.normal(size=3)
                norm = float(np.linalg.norm(axis))
                if norm > 1e-8:
                    angle = float(rng.uniform(-r_lim_rad, r_lim_rad))
                    mat[:3, :3] = Rotation.from_rotvec(axis / norm * angle).as_matrix()
            if t_lim > 0:
                mat[:3, 3] = rng.uniform(-t_lim, t_lim, size=3)
            self._cam_jitters[camera] = mat
        return self._cam_jitters[camera]

    def _perturb_rgb(self, rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        cfg = self.config
        img = np.asarray(rgb[..., :3], dtype=np.float32) / 255.0
        if cfg.photometric_jitter > 0:
            img = np.clip(img, 0.0, 1.0)
            img = np.power(img, self._gamma)
            img = (img - 0.5) * self._contrast + 0.5
            img = img * self._brightness * self._channel_gain
        img = np.clip(img * 255.0, 0.0, 255.0)
        if cfg.rgb_noise_std > 0:
            img = np.clip(
                img + rng.normal(0.0, cfg.rgb_noise_std, size=img.shape), 0.0, 255.0
            )
        out = img.astype(np.uint8)
        pil_img = Image.fromarray(out)
        if cfg.blur_prob > 0 and float(rng.random()) < cfg.blur_prob:
            pil_img = pil_img.filter(
                ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8)))
            )
        if cfg.jpeg_quality_max > 0 and cfg.jpeg_quality_min <= cfg.jpeg_quality_max:
            quality = int(rng.integers(cfg.jpeg_quality_min, cfg.jpeg_quality_max + 1))
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            pil_img = Image.open(buf).convert("RGB")
        return np.asarray(pil_img, dtype=np.uint8)

    def _perturb_world(
        self,
        camera: str,
        world: np.ndarray,
        calibration: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        cfg = self.config
        pts = np.asarray(world, dtype=np.float32).copy()
        valid = np.all(np.isfinite(pts), axis=-1)
        if not valid.any():
            return pts

        cam2world = _cam2world_from_calibration(calibration)
        if cam2world is None:
            # Fallback: isotropic Gaussian perturbation in world coordinates.
            noise = rng.normal(0.0, cfg.depth_noise_a_m, size=pts.shape).astype(
                np.float32
            )
            pts[valid] += noise[valid]
            return pts

        world2cam = np.linalg.inv(cam2world)
        r_wc = world2cam[:3, :3].astype(np.float32)
        t_wc = world2cam[:3, 3].astype(np.float32)
        cam_pts = np.einsum("ij,...j->...i", r_wc, pts) + t_wc
        z = cam_pts[..., 2]
        valid &= np.isfinite(z) & (z > 0.0)
        if not valid.any():
            return pts

        # 1) Wrist camera RealSense near-field blind zone (< wrist_min_depth_m).
        if is_wrist_camera(camera) and cfg.wrist_min_depth_m > 0:
            valid &= z >= cfg.wrist_min_depth_m

        # 2) Edge flying-pixel dropout at steep depth discontinuities.
        if cfg.edge_dropout_prob > 0 and z.ndim == 2:
            z_safe = np.where(valid, z, np.nan)
            gy = np.abs(np.diff(z_safe, axis=0, prepend=z_safe[:1, :]))
            gx = np.abs(np.diff(z_safe, axis=1, prepend=z_safe[:, :1]))
            edge = (
                np.isfinite(gy)
                & np.isfinite(gx)
                & (np.maximum(gy, gx) >= cfg.edge_grad_thresh_m)
            )
            drop_edge = edge & (rng.random(z.shape) < cfg.edge_dropout_prob)
            valid &= ~drop_edge

        # 3) Specular / dark-surface patch NaN holes.
        if cfg.specular_hole_ratio > 0 and z.ndim == 2:
            h, w = z.shape
            ps = max(2, int(cfg.specular_patch_size))
            gh, gw = max(1, (h + ps - 1) // ps), max(1, (w + ps - 1) // ps)
            grid_drop = rng.random((gh, gw)) < cfg.specular_hole_ratio
            full_drop = np.repeat(np.repeat(grid_drop, ps, axis=0), ps, axis=1)[:h, :w]
            valid &= ~full_drop

        # 4) Quadratic axial depth noise along optical rays.
        if cfg.depth_noise_a_m > 0 or cfg.depth_noise_b_m > 0:
            sigma = cfg.depth_noise_a_m + cfg.depth_noise_b_m * (z**2)
            dz = rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma
            scale = np.where(
                valid & (z > 1e-4),
                np.maximum(0.05, (z + dz) / np.maximum(z, 1e-4)),
                1.0,
            )
            cam_pts = cam_pts * scale[..., None]

        # 5) Per-episode hand-eye calibration residual jitter.
        jittered_c2w = (self._extrinsic_jitter(camera) @ cam2world).astype(np.float32)
        out = (
            np.einsum("ij,...j->...i", jittered_c2w[:3, :3], cam_pts)
            + jittered_c2w[:3, 3]
        )
        out[~valid] = np.nan
        return out.astype(np.float32)

    def _perturb_depth(
        self,
        camera: str,
        depth_m: np.ndarray,
        calibration: dict[str, Any],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = self.config
        z = np.asarray(depth_m, dtype=np.float32).copy()
        valid = np.isfinite(z) & (z > 0.0)
        if not valid.any():
            return z, calibration

        if is_wrist_camera(camera) and cfg.wrist_min_depth_m > 0:
            valid &= z >= cfg.wrist_min_depth_m

        if cfg.edge_dropout_prob > 0 and z.ndim == 2:
            z_safe = np.where(valid, z, np.nan)
            gy = np.abs(np.diff(z_safe, axis=0, prepend=z_safe[:1, :]))
            gx = np.abs(np.diff(z_safe, axis=1, prepend=z_safe[:, :1]))
            edge = (
                np.isfinite(gy)
                & np.isfinite(gx)
                & (np.maximum(gy, gx) >= cfg.edge_grad_thresh_m)
            )
            drop_edge = edge & (rng.random(z.shape) < cfg.edge_dropout_prob)
            valid &= ~drop_edge

        if cfg.specular_hole_ratio > 0 and z.ndim == 2:
            h, w = z.shape
            ps = max(2, int(cfg.specular_patch_size))
            gh, gw = max(1, (h + ps - 1) // ps), max(1, (w + ps - 1) // ps)
            grid_drop = rng.random((gh, gw)) < cfg.specular_hole_ratio
            full_drop = np.repeat(np.repeat(grid_drop, ps, axis=0), ps, axis=1)[:h, :w]
            valid &= ~full_drop

        if cfg.depth_noise_a_m > 0 or cfg.depth_noise_b_m > 0:
            sigma = cfg.depth_noise_a_m + cfg.depth_noise_b_m * (z**2)
            dz = rng.normal(0.0, 1.0, size=z.shape).astype(np.float32) * sigma
            z = np.where(valid & (z > 1e-4), np.maximum(0.05 * z, z + dz), z)

        z[~valid] = np.nan
        new_cal = dict(calibration)
        jitter = self._extrinsic_jitter(camera)
        if "extrinsic_cam2world" in new_cal:
            c2w = np.asarray(new_cal["extrinsic_cam2world"], dtype=np.float64)
            new_cal["extrinsic_cam2world"] = (jitter @ c2w).tolist()
        elif "camera_to_world" in new_cal:
            c2w = np.asarray(new_cal["camera_to_world"], dtype=np.float64)
            new_cal["camera_to_world"] = (jitter @ c2w).tolist()
        return z.astype(np.float32), new_cal

    def perturb_capture(
        self,
        camera: str,
        raw_rgb: np.ndarray,
        world_or_depth: np.ndarray,
        calibration: dict[str, Any],
        *,
        step_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Apply deterministic RGB + RGB-D perturbations prior to SAM3 and VLM encoding."""
        if not self.config.enabled:
            return raw_rgb, world_or_depth, calibration
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:step{step_idx}:{camera}")
        )
        new_rgb = self._perturb_rgb(raw_rgb, rng)
        arr = np.asarray(world_or_depth)
        if arr.ndim == 2:
            new_depth, new_cal = self._perturb_depth(camera, arr, calibration, rng)
            return new_rgb, new_depth, new_cal
        new_world = self._perturb_world(camera, arr, calibration, rng)
        return new_rgb, new_world, calibration

    def sample_tcp_residual(self, step_idx: int) -> np.ndarray:
        """Return a small 3D execution residual vector in metres (zeros when disabled)."""
        if not self.config.enabled or self.config.tcp_residual_m <= 0:
            return np.zeros(3, dtype=np.float64)
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:tcp:{step_idx}")
        )
        lim = float(self.config.tcp_residual_m)
        return rng.uniform(-lim, lim, size=3)

    def should_inject_gripper_delay(self, step_idx: int) -> bool:
        if not self.config.enabled or self.config.gripper_contact_delay_prob <= 0:
            return False
        rng = np.random.default_rng(
            _seed_uint32(f"{self._episode_seed}:grip:{step_idx}")
        )
        return bool(float(rng.random()) < self.config.gripper_contact_delay_prob)
