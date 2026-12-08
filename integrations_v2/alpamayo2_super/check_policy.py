# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only policy checks: run with python integrations_v2/alpamayo2_super/check_policy.py."""

import json
import sys
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

# Load the controller without the GPU-facing application dependencies.
module = ModuleType("interactive_drive.types")


@dataclass(frozen=True)
class DriverCommand:
    throttle: float = 0.0
    brake: float = 0.0
    steer: float = 0.0
    stop: bool = False
    reverse: bool = False
    steer_is_direct: bool = False
    manual_control: bool = False


module.DriverCommand = DriverCommand
sys.modules["interactive_drive.types"] = module
root = Path(__file__).resolve().parents[2]
spec = spec_from_file_location(
    "policy", root / "apps/interactive_drive/interactive_drive/policy.py"
)
policy = module_from_spec(spec)
spec.loader.exec_module(policy)

config = SimpleNamespace(wheel_base_m=2.8, max_steer_rad=0.5)
vehicle = SimpleNamespace(x_m=0.0, y_m=0.0, yaw_rad=0.0, speed_mps=0.0)
drive = policy.PolicyDrive(policy.DEFAULT_CAMERAS, config)
assert drive.command(vehicle, 0).brake == 1
images = tuple(np.full((2, 3, 3), index, dtype=np.uint8) for index in range(6))
for i in range(16):
    pose = np.eye(4, dtype=np.float32)
    pose[0, 3] = i * 0.1
    timestamp = i * 100_000
    trajectory = SimpleNamespace(timestamps_us=[timestamp], rig_poses_world=[pose])
    frame = SimpleNamespace(timestamp_us=timestamp, view_model_rgb_host_uint8=images)
    drive.observe(trajectory, SimpleNamespace(frames=[frame]))


class Input:
    def write(self, line):
        request = json.loads(line)
        with np.load(request["input"]) as data:
            assert data["images"].shape == (6, 4, 3, 2, 3)
            assert data["images"][:, 0, 0, 0, 0].tolist() == [4, 0, 1, 3, 2, 5]
            assert data["xyz"].shape == (1, 1, 16, 3)
            assert abs(data["xyz"][0, 0, 0, 0] + 1.5) < 1e-6
            assert np.allclose(data["rot"][0, 0], np.eye(3))
        path = np.zeros((64, 3), dtype=np.float32)
        path[:, 0] = np.arange(1, 65) * 0.2
        np.save(request["output"], path)

    def flush(self):
        pass


class Output:
    def readline(self):
        return '{"ok": true}\n'


drive._worker = lambda: SimpleNamespace(stdin=Input(), stdout=Output())
vehicle.x_m = 1.5
command = drive.command(vehicle, 1_500_000)
assert command.throttle > 0 and abs(command.steer) < 1e-6
path = np.zeros((64, 3))
path[:, 0] = np.arange(1, 65) * 0.2
path[:, 1] = 1
assert policy.follow_trajectory(path, np.eye(4), vehicle, 0, config).steer > 0
drive.reset()
assert drive.command(vehicle, 2_000_000).brake == 1
try:
    policy.follow_trajectory(np.full((64, 3), np.nan), np.eye(4), vehicle, 0, config)
    raise AssertionError("nonfinite trajectory accepted")
except ValueError:
    pass
print("policy CPU checks passed")
