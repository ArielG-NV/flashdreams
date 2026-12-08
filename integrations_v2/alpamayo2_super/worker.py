# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Alpamayo 2 Super in its own Python environment."""

import json
import os
import sys
import traceback

# Keep stdout reserved for the line-delimited protocol, including during imports.
protocol = sys.stdout
sys.stdout = sys.stderr


def main():
    import numpy as np
    import torch
    from alpamayo2_super import helper
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super

    device = "cuda:0"
    model = Alpamayo2Super.from_pretrained(
        os.environ.get("ALPAMAYO2_SUPER_MODEL_ID", "nvidia/Alpamayo2-Super"),
        dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with np.load(request["input"], allow_pickle=False) as arrays:
                data = {
                    "image_frames": torch.from_numpy(arrays["images"].copy()),
                    "camera_indices": torch.tensor([0, 1, 2, 3, 5, 6]),
                    "ego_history_xyz": torch.from_numpy(arrays["xyz"].copy()),
                    "ego_history_rot": torch.from_numpy(arrays["rot"].copy()),
                }
            inputs = helper.to_device(
                helper.prepare_model_inputs(data, model.config, model.tokenizer), device
            )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, _, _, _ = model.sample_trajectories_from_data(
                    data=inputs,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    diffusion_kwargs={"inference_step": 10},
                    return_extra=True,
                )
            trajectory = (
                xyz.detach().float().cpu().numpy().reshape(-1, xyz.shape[-2], 3)[0]
            )
            np.save(request["output"], trajectory, allow_pickle=False)
            print(json.dumps({"ok": True}), file=protocol, flush=True)
        except Exception as exc:  # noqa: BLE001 - report all inference failures to the parent
            traceback.print_exc(file=sys.stderr)
            print(
                json.dumps({"ok": False, "error": str(exc)}), file=protocol, flush=True
            )


if __name__ == "__main__":
    main()
