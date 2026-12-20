# `torch-aif-efe`

Batched binary Bayesian evidence filtering (`BatchedEvidenceBeliefs`) and greedy, target-directed Expected Free Energy probe selection (`TargetEFESelector`) in pure PyTorch.

Dual-licensed under **MIT OR Apache-2.0**. Requires only `torch>=2.0`.

## Highlights

- **Exact factorized AND-branch inference**: tracks two-component latent hazard mixtures (`slow` / `fast`) across shared latent domains (`unit[B, N]`) and disjunctive goals over conjunctive dependency branches (`paths[B, M, L]`, exact inclusion-exclusion over blocks of `1`, `2`, or `4` coupled branches).
- **Zero CPU ↔ GPU synchronization in hot loop**: `begin`, `predict`, `update_weak`, `scores`, `pick`, `observe`, and `publish` execute strictly on-device without `.item()`, `.cpu()`, `.tolist()`, or `nonzero()`.
- **FMA-safe entropy**: every `torch.special.entr` evaluation clamps probabilities to `[0.0, 1.0]` to prevent `-inf` / `NaN` from tiny negative CUDA FMA residuals (such as `-1e-17`).
- **Two-tier CPU ↔ CUDA Parity Gate**: built-in `teacher_forced_parity` (with TF32 disabled) enforces separate explicit bounds on posterior belief `q` (`<= tol`: `1e-13` `float64`, `1e-5` `float32`), pragmatic `risk` (`<= risk_tol`, defaulting to `tol`), epistemic `IG` (`<= tol`), and composite `EFE = E[risk] - beta * IG` (`<= efe_tol`, defaulting to `risk_tol + beta * tol`), plus strict two-condition margin-guarded `publish()` tie verification (`eps_tie = 1e-11` `float64`, `1e-4` `float32`) and `margin_guarded_pick_parity`.
  - When both selectors publish branches (`a != b`), the tie is guarded only if `|p_a[a] - p_a[b]| <= eps_tie` **and** `p_a[b] >= tau - eps_tie` (a strictly worse third branch fails the gate).
  - When one selector publishes branch `k` and the other abstains (`-1`), the tie is guarded only if `|p_a[k] - tau| <= eps_tie` **and** `max_j p_a[j] - p_a[k] <= eps_tie`.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import torch
from torch_aif_efe import TargetEFESelector

# B=2 batched graphs, N=8 observable sources mapped to 6 shared latent domains
unit = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 5], [0, 1, 1, 2, 3, 4, 4, 5]], dtype=torch.long)
# M=2 alternative AND-branches of length up to L=3 (-1 pads unused slots)
paths = torch.tensor([[[0, 2, 3], [4, 6, -1]], [[0, 1, -1], [3, 4, 7]]], dtype=torch.long)

selector = TargetEFESelector(unit, paths, block=2, dtype=torch.float32, tau=0.6, beta=3.0)

selector.begin()
for _ in range(2):  # K = 2 probes per tick
    probe_idx = selector.pick()  # [B, 1]
    observed_status = torch.ones_like(probe_idx)  # 1=healthy, 0=broken, -1=unavailable
    selector.observe(probe_idx, observed_status)

decision = selector.publish()  # [B, 1]: selected healthy branch index in [0..M-1], or -1 (abstain)
```

## Benchmarks

### Historical advisory replay

We used Git histories from [RustSec](https://github.com/rustsec/advisory-db) and the [PyPA advisory database](https://github.com/pypa/advisory-database) in OSV format.
We selected 960 packages in 627 domain clusters and calibrated policies using data before 1 January 2025.
The evaluation covered 91 weeks through 29 September 2026. Each of 30 disjoint cohorts had 32 sources and a budget of two probes per week.

An advisory starts at the first Git appearance of its assigned ID. Recovery is modeled.
An initial fix gives a 13-day window. Otherwise the window ends at the first later observed fix or after 84 days, whichever comes first.
Track A uses direct probes. Track B adds deterministic simulated mirror limits and weak cues derived from advisory activity through the current week.
Both use the same modeled availability history.

| Policy | A stale | A false abstentions | A wasted | B stale | B false abstentions | B wasted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EFE | 100 | 6 | 125 | 123 | 44 | 289 |
| DomainMask | 102 | 6 | 0 | 121 | 42 | 236 |
| Pragmatic | 129 | 4 | 151 | 79 | 68 | 285 |
| LRU-Impact | 111 | 34 | 0 | 134 | 33 | 326 |
| Bandit | 138 | 17 | 0 | 128 | 25 | 369 |

Stale counts publications of failed branches. False abstentions count missed opportunities to publish a healthy branch.
Both use 2,730 cohort-weeks. Wasted counts unavailable or off-target probes out of 5,460 attempts.

We used two-sided exact paired Wilcoxon signed-rank tests on integer differences across cohorts, with Holm correction within each track.
In A, EFE had fewer stale publications than Bandit (adjusted p = 0.03612) and Pragmatic (0.03617).
The comparison against LRU-Impact was inconclusive (0.94382). DomainMask eliminated 125 wasted probes relative to EFE (0.00977).
In B, none of six primary comparisons reached the 0.05 threshold. These results depend on the replay and recovery assumptions.

### CUDA timings

A single synthetic benchmark used NVIDIA L40S (AD102, CUDA 13.2, PyTorch 2.16.0+cu132) and an eight-thread CPU.
The table shows milliseconds per batch tick with 256 graphs, 16,384 sources per graph and four probes per tick.
Inputs were already on the measured device.

| Policy | FP32 CPU | FP32 GPU | FP64 CPU | FP64 GPU |
| --- | ---: | ---: | ---: | ---: |
| EFE | 140.133 | 6.241 | 232.217 | 8.834 |
| DomainMask | 150.204 | 6.577 | 231.781 | 8.891 |
| Vectorized Bandit | 595.604 | 33.583 | 1071.350 | 52.535 |

At this point EFE ran 22.46× faster on the GPU in FP32 and 26.29× faster in FP64 than its CPU implementation.
Compared with Bandit on the same GPU the factors were 5.38× and 5.95×, respectively.
The FP64/FP32 time ratio of 1.42× is consistent with launch and memory costs. No hardware counters were collected.
For a single graph EFE ran faster on CPU at every tested size from 64 to 16,384 sources.
For batches of 16 and 64, the first measured EFE GPU win was at 256 sources in both precisions.

The parity checks used a synthetic workload and the second replay track, with TF32 disabled and `beta=3`.
The separate limits for q, risk and IG were 1e-13 in FP64 and 1e-5 in FP32. EFE limits were 4e-13 and 4e-5.
Across 7,380 choices per precision, 136 FP64 and 175 FP32 choices differed within the tie margin.
There were zero unguarded mismatches, zero publication differences and no nonfinite values in the teacher-forced checks.
