"""Minimal runnable demonstration of `torch-aif-efe` on a shared-domain dependency graph.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import torch
from torch_aif_efe import TargetEFESelector, make_device_generator


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unit = torch.tensor(
        [[0, 0, 1, 2, 3, 4, 5, 5], [0, 1, 1, 2, 3, 4, 4, 5]],
        dtype=torch.long,
        device=device,
    )
    paths = torch.tensor(
        [[[0, 2, 3], [4, 6, -1]], [[0, 1, -1], [3, 4, 7]]],
        dtype=torch.long,
        device=device,
    )
    selector = TargetEFESelector(unit, paths, block=2, dtype=torch.float32, tau=0.6, beta=3.0)
    gen = make_device_generator(device, seed=42)

    for tick in range(5):
        selector.begin()
        picked = []
        for _ in range(2):
            idx = selector.pick()
            status = (torch.rand(idx.shape, generator=gen, device=device) > 0.2).long()
            selector.observe(idx, status)
            picked.append(idx)
        decision = selector.publish()
        probes_cat = torch.cat(picked, dim=1)
        print(f"tick={tick + 1} probes={probes_cat.tolist()} decision={decision.squeeze(1).tolist()}")


if __name__ == "__main__":
    main()
