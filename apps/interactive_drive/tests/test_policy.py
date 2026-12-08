# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from flashdreams.infra.acceleration.frame_prefetch import LazyCudaFrame
from interactive_drive.policy import copy_frame

pytestmark = pytest.mark.ci_cpu


def test_copy_does_not_consume_frame_for_presenter():
    source = torch.arange(18, dtype=torch.uint8).reshape(1, 2, 3, 3)
    frame = LazyCudaFrame(source, 0)
    result = copy_frame(frame)
    assert np.array_equal(result, source[0].numpy())
    assert frame.to_cuda_tensor().data_ptr() == source[0].data_ptr()
    result[0, 0, 0] = 99
    assert source[0, 0, 0, 0] == 0
