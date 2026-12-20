"""Batched Bayesian evidence filtering and target-directed Expected Free Energy selection.

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from .engine import (
    BatchedEvidenceBeliefs,
    TargetEFESelector,
    compensated,
    make_device_generator,
    ordered_prod,
    safe_entr,
    unary,
)
from .parity import margin_guarded_pick_parity, teacher_forced_parity

__version__ = "0.1.0"

__all__ = [
    "BatchedEvidenceBeliefs",
    "TargetEFESelector",
    "__version__",
    "compensated",
    "make_device_generator",
    "margin_guarded_pick_parity",
    "ordered_prod",
    "safe_entr",
    "teacher_forced_parity",
    "unary",
]
