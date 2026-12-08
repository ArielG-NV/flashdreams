# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local policy worker and trajectory follower for Interactive Drive."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from interactive_drive.types import DriverCommand

CAMERAS = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
)
CAMERA_IDS = (0, 1, 2, 3, 5, 6)
# Cosmos's canonical order also keeps its forward-facing camera as the anchor.
DEFAULT_CAMERAS = (
    CAMERAS[1],
    CAMERAS[2],
    CAMERAS[4],
    CAMERAS[3],
    CAMERAS[0],
    CAMERAS[5],
)


def validate_cameras(camera_names):
    names = tuple(camera_names)
    if not names or names[0] != CAMERAS[1] or len(names) != len(set(names)):
        raise ValueError(
            "Policy mode requires a unique camera rig anchored on front wide"
        )
    missing = set(CAMERAS) - set(names)
    if missing:
        raise ValueError(
            f"Policy mode is missing cameras: {', '.join(sorted(missing))}"
        )
    return tuple(names.index(name) for name in CAMERAS)


class PolicyDrive:
    def __init__(self, camera_names, vehicle_config):
        self.view_indices = validate_cameras(camera_names)
        self.vehicle_config = vehicle_config
        self.process = None
        self.reset()

    def reset(self):
        self.poses = {}
        self.history = deque(maxlen=16)
        self.last_sample_us = None

    def observe(self, trajectory, chunk):
        for timestamp, pose in zip(
            trajectory.timestamps_us, trajectory.rig_poses_world, strict=True
        ):
            self.poses[int(timestamp)] = np.asarray(pose).copy()
        for frame in chunk.frames:
            timestamp = int(frame.timestamp_us)
            if timestamp not in self.poses:
                raise ValueError(
                    f"Policy frame timestamp {timestamp} has no matching ego pose"
                )
            if (
                self.last_sample_us is not None
                and timestamp - self.last_sample_us < 95_000
            ):
                continue
            if len(frame.view_model_rgb_host_uint8) <= max(self.view_indices):
                raise ValueError(
                    "Policy mode requires generated RGB frames from all six cameras"
                )
            views = tuple(
                copy_frame(frame.view_model_rgb_host_uint8[index])
                for index in self.view_indices
            )
            if any(
                image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8
                for image in views
            ):
                raise ValueError("Policy camera frames must be HWC RGB uint8 images")
            self.history.append((timestamp, self.poses[timestamp], views))
            self.last_sample_us = timestamp
        if chunk.frames:
            cutoff = int(chunk.frames[-1].timestamp_us)
            self.poses = {t: p for t, p in self.poses.items() if t > cutoff}

    def command(self, vehicle, timestamp_us):
        # Wait for a full 1.5-second history rather than inventing observations.
        if (
            len(self.history) < 16
            or self.history[-1][0] - self.history[0][0] < 1_450_000
        ):
            return DriverCommand(brake=1.0)
        times = np.array([entry[0] for entry in self.history])
        t0 = int(times[-1])
        if timestamp_us - t0 > 5_500_000:
            raise RuntimeError("Policy camera frames are too far behind the simulation")
        indices = [
            int(np.abs(times - (t0 - i * 100_000)).argmin()) for i in range(15, -1, -1)
        ]
        if (
            max(
                abs(int(times[j]) - (t0 - i * 100_000))
                for j, i in zip(indices, range(15, -1, -1))
            )
            > 55_000
        ):
            raise RuntimeError(
                "Policy needs continuous camera and pose history at 10 Hz"
            )
        poses = np.stack([self.history[j][1] for j in indices])
        local = np.linalg.inv(poses[-1]) @ poses
        images = np.stack(
            [np.stack(self.history[j][2]) for j in indices[-4:]]
        ).transpose(1, 0, 4, 2, 3)
        xyz = local[:, :3, 3].astype(np.float32)[None, None]
        rot = local[:, :3, :3].astype(np.float32)[None, None]
        with tempfile.TemporaryDirectory(prefix="flashdreams-policy-") as tmp:
            source, target = Path(tmp) / "input.npz", Path(tmp) / "output.npy"
            np.savez(source, images=images, xyz=xyz, rot=rot)
            worker = self._worker()
            try:
                worker.stdin.write(
                    json.dumps({"input": str(source), "output": str(target)}) + "\n"
                )
                worker.stdin.flush()
                response = worker.stdout.readline()
                result = json.loads(response)
            except (BrokenPipeError, ValueError, OSError) as exc:
                raise RuntimeError(
                    "Driving policy worker failed; see its stderr"
                ) from exc
            if not result.get("ok"):
                raise RuntimeError(
                    f"Driving policy inference failed: {result.get('error', 'worker exited')}"
                )
            path = np.load(target, allow_pickle=False)
        return follow_trajectory(
            path, poses[-1], vehicle, timestamp_us - t0, self.vehicle_config
        )

    def _worker(self):
        if self.process is None:
            python = os.environ.get("ALPAMAYO2_SUPER_PYTHON")
            if not python:
                raise RuntimeError(
                    "Set ALPAMAYO2_SUPER_PYTHON to the Python executable in the Alpamayo 2 environment"
                )
            script = (
                Path(__file__).resolve().parents[3]
                / "integrations_v2/alpamayo2_super/worker.py"
            )
            if not script.is_file():
                raise RuntimeError(
                    f"Driving policy worker not found: {script}; run from a FlashDreams source checkout"
                )
            self.process = subprocess.Popen(
                [python, "-u", str(script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        return self.process

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            self.process = None


def copy_frame(frame):
    # LazyCudaFrame.to_numpy() consumes its GPU backing; the presenter still
    # needs that backing so all frames in the chunk stay on the same device.
    if hasattr(frame, "to_cuda_tensor"):
        try:
            return frame.to_cuda_tensor().detach().cpu().numpy().copy()
        except RuntimeError:
            pass  # A previously materialized frame already has a host copy.
    return np.asarray(frame).copy()


def follow_trajectory(path, origin, vehicle, lag_us, config):
    path = np.asarray(path)
    if (
        path.ndim != 2
        or path.shape[1] != 3
        or len(path) < 2
        or not np.isfinite(path).all()
    ):
        raise ValueError("Driving policy returned an invalid trajectory")
    index = min(
        len(path) - 1, max(1, math.ceil((max(0, lag_us) / 1e6 + 0.5) / 0.1) - 1)
    )
    world = origin[:3, :3] @ path[index] + origin[:3, 3]
    dx, dy = world[0] - vehicle.x_m, world[1] - vehicle.y_m
    c, s = math.cos(vehicle.yaw_rad), math.sin(vehicle.yaw_rad)
    x, y = c * dx + s * dy, -s * dx + c * dy
    distance_sq = max(x * x + y * y, 1.0)
    steer = math.atan2(2 * config.wheel_base_m * y, distance_sq) / config.max_steer_rad
    target_speed = float(np.linalg.norm(path[index, :2] - path[index - 1, :2]) / 0.1)
    error = target_speed - vehicle.speed_mps
    return DriverCommand(
        throttle=float(np.clip(error / 3, 0, 1)),
        brake=float(np.clip(-error / 3, 0, 1)),
        steer=float(np.clip(steer, -1, 1)),
        steer_is_direct=True,
    )
