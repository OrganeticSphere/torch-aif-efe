"""Batched binary evidence model and greedy target-directed Expected Free Energy (EFE).

SPDX-License-Identifier: MIT OR Apache-2.0

Inputs are tensors on a single device (`cpu` or `cuda`). Latent unit indices may alias
within or across conjunctive (`AND`) branches. Independent blocks of 1, 2, or 4 branches
factorize exactly via compensated inclusion-exclusion.

CUDA safety contracts:
  1. Every `torch.special.entr` input is strictly clamped to `[0.0, 1.0]` so tiny negative
     FMA residuals (e.g. `-1e-17`) never emit `-inf` or poison Information Gain into `NaN`.
  2. Hot-path methods (`begin`, `predict`, `update_weak`, `condition`, `terms`,
     `distribution`, `evaluate`, `scores`, `pick`, `observe`, `publish`) execute with zero
     CPU <-> GPU synchronization (`.item()`, `.cpu()`, `.tolist()`, `nonzero()` forbidden).
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch as t


def make_device_generator(device: Union[str, t.device], seed: int) -> t.Generator:
    """Create a deterministic `torch.Generator` bound directly to `device`."""
    dev = t.device(device)
    gen = t.Generator(device=dev)
    gen.manual_seed(int(seed))
    return gen


def unary(fn, x: t.Tensor) -> t.Tensor:
    """Keep CPU float64 vector stride fixed for deterministic SIMD rounding."""
    if x.dtype == t.float64 and x.device.type == "cpu":
        x = t.stack((x, x), dim=-1)[..., 0]
    return fn(x)


def safe_entr(p: t.Tensor) -> t.Tensor:
    """Elementwise `-p * ln(p)` protected by strict `[0.0, 1.0]` clamping before `entr`."""
    return t.special.entr(p.clamp(0.0, 1.0))


def ordered_prod(x: t.Tensor) -> t.Tensor:
    """Left-to-right product along the last axis."""
    return x.cumprod(dim=-1)[..., -1]


def compensated(x: t.Tensor) -> t.Tensor:
    """Vectorized compensated summation along the last axis."""
    sums = x.cumsum(dim=-1)
    prev = t.nn.functional.pad(sums[..., :-1], (1, 0))
    residual = t.where(prev.abs() >= x.abs(), (prev - sums) + x, (x - sums) + prev)
    return sums[..., -1] + residual[..., 2:].sum(dim=-1)


class BatchedEvidenceBeliefs:
    """Two-component latent Markov hazard filter over `[B, D]` latent units.

    `unit[B, N]` maps `N` observable sources to `D` latent units (`0 <= unit < D`).
    Each unit maintains a mixture weight `fast[B, D]` between slow and fast failure regimes,
    conditional survival probabilities `conditional[B, D, 2]`, and marginal `q[B, D]`.
    """

    def __init__(
        self,
        unit: t.Tensor,
        dtype: t.dtype = t.float64,
        p_recover: float = 0.04,
        decay: Tuple[float, float] = (0.955, 0.88),
        fast_prior: float = 0.4,
        cue_gain: float = 0.65,
        cue_offset: float = 0.325,
        num_units: Optional[int] = None,
    ) -> None:
        if dtype not in (t.float32, t.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        if not (0.0 <= p_recover <= 1.0 and 0.0 <= fast_prior <= 1.0):
            raise ValueError("p_recover and fast_prior must lie in [0, 1]")
        if len(decay) != 2 or any(d < 0.0 or p_recover + d > 1.0 + 1e-12 for d in decay):
            raise ValueError("decay must be a pair of non-negative survival persistence factors")

        self.unit = unit
        d_count = int(unit.max()) + 1 if num_units is None else int(num_units)
        self.p_recover = float(p_recover)
        self.cue_gain = float(cue_gain)
        self.cue_offset = float(cue_offset)

        self.q = t.ones((unit.size(0), d_count), dtype=dtype, device=unit.device)
        self.fast = t.full_like(self.q, float(fast_prior))
        self.conditional = self.q.unsqueeze(-1).repeat(1, 1, 2)
        self.decay = self.q.new_tensor([float(decay[0]), float(decay[1])])

    @property
    def source_components(self) -> t.Tensor:
        """Per-source `[B, N, 2]` view of latent conditional survival components."""
        return self.conditional.gather(1, self.unit[..., None].expand(-1, -1, 2))

    def predict(self, y: Optional[t.Tensor] = None) -> None:
        """Advance latent beliefs by one Markov tick and optionally assimilate weak cue `y`."""
        h = self.p_recover + self.conditional * self.decay
        self.conditional = h
        if y is not None:
            self.update_weak(y)
        else:
            f = self.fast
            self.q = (1.0 - f) * h[..., 0] + f * h[..., 1]

    def update_weak(self, y: t.Tensor) -> None:
        """Assimilate one weak anomaly cue `y[B, D]` via clipped log-likelihood ratio."""
        h = self.conditional
        f = self.fast
        lr = unary(t.exp, self.cue_gain * (y.clamp(-3.0, 3.0) - self.cue_offset))
        z = h + (1.0 - h) * lr.unsqueeze(-1)
        f = f * z[..., 1] / ((1.0 - f) * z[..., 0] + f * z[..., 1])
        self.fast = f
        h = h / z
        self.conditional = h
        self.q = (1.0 - f) * h[..., 0] + f * h[..., 1]

    def condition(self, source: t.Tensor, value: t.Tensor) -> None:
        """Condition on direct probe `source[B, 1]` with `value[B, 1]` (`1`, `0`, or `<0` unavailable)."""
        j = self.unit.gather(1, source)
        p = self.q.gather(1, j)
        fast = self.conditional[..., 1].gather(1, j)
        f = self.fast.gather(1, j)
        den = t.where(value == 1, p, 1.0 - p)
        num = t.where(value == 1, fast, 1.0 - fast)
        update = (f * num / t.where(den > 0.0, den, 1.0)).clamp(0.0, 1.0)
        valid_obs = value >= 0
        self.fast.scatter_(1, j, t.where(valid_obs & (den > 0.0), update, f))
        val_float = value.to(p.dtype)
        self.q.scatter_(1, j, t.where(valid_obs, val_float, p))
        idx = j.unsqueeze(-1).expand(-1, -1, 2)
        self.conditional.scatter_(
            1,
            idx,
            t.where(
                valid_obs.unsqueeze(-1),
                val_float.unsqueeze(-1),
                self.conditional.gather(1, idx),
            ),
        )


class TargetEFESelector:
    """Greedy target-directed Expected Free Energy selector over conjunctive proof branches.

    `paths[B, M, L]` holds source indices (`0..N-1`) padded with `-1`.
    Consecutive groups of `block` (`1`, `2`, or `4`) branches may share latent units inside
    a block and must have disjoint latent supports across blocks.
    Per tick protocol: `begin(y)` -> (`pick()`, `observe(idx, val)`) repeated `K` times -> `publish()`.
    `publish()` returns `[B, 1]` with selected branch in `0..M-1`, or `-1` (`ABSTAIN`).
    """

    def __init__(
        self,
        unit: t.Tensor,
        paths: t.Tensor,
        block: int = 1,
        dtype: t.dtype = t.float64,
        tau: float = 0.6,
        beta: float = 3.0,
        cool: int = 0,
        mask: bool = False,
        p_recover: float = 0.04,
        decay: Tuple[float, float] = (0.955, 0.88),
        fast_prior: float = 0.4,
        cue_gain: float = 0.65,
        cue_offset: float = 0.325,
    ) -> None:
        if unit.ndim != 2 or paths.ndim != 3 or paths.shape[0] != unit.shape[0]:
            raise ValueError("expected [B, N] unit and [B, M, L] paths")
        if unit.dtype != t.long or paths.dtype != t.long or bool((unit < 0).any()):
            raise ValueError("nonnegative int64 unit indices required")
        if (
            bool((paths < -1).any())
            or bool((paths >= unit.size(1)).any())
            or bool((paths < 0).all(dim=-1).any())
        ):
            raise ValueError("invalid branch or source index")
        if not (0.0 <= tau <= 1.0 and beta >= 0.0 and 0 <= cool <= 60) or dtype not in (
            t.float32,
            t.float64,
        ):
            raise ValueError("invalid policy configuration")

        self.model = BatchedEvidenceBeliefs(
            unit,
            dtype=dtype,
            p_recover=p_recover,
            decay=decay,
            fast_prior=fast_prior,
            cue_gain=cue_gain,
            cue_offset=cue_offset,
        )
        self.tau = float(tau)
        self.beta = float(beta)
        self.cool = int(cool)
        self.mask = bool(mask)
        self.m = int(paths.size(1))
        self.block = int(block)
        b, n = unit.shape
        d = int(self.model.q.size(1))
        if self.block not in (1, 2, 4) or not self.m or (self.m % self.block != 0):
            raise ValueError("invalid block size")

        self.active = unit.new_zeros((b, 1))
        self.miss = t.zeros_like(unit)
        self.until = t.zeros_like(unit)
        self.time = 0
        self.goal = (
            unit.new_zeros((b, n + 1))
            .scatter_(1, paths.flatten(1).remainder(n + 1), 1)[:, :n]
            .bool()
        )
        self.used = t.zeros_like(self.goal)

        ids = unit.gather(1, paths.flatten(1).clamp_min(0)).view_as(paths).masked_fill(paths < 0, d)
        # Deduplicate intra-branch domain aliases without altering factor order.
        ids = ids.masked_fill((ids.unsqueeze(-1) == ids.unsqueeze(-2)).tril(-1).any(dim=-1), d)
        member = unit.new_zeros((b, self.m, d + 1)).scatter_(2, ids, 1)[:, :, :d].bool()
        chunks = member.reshape(b, -1, self.block, d)
        if bool((chunks.any(dim=2).sum(dim=1) > 1).any()):
            raise ValueError("dependent paths must share a block")
        used = member.any(dim=1)
        count = int(used.sum(dim=1).max())
        self.candidates = (
            t.arange(d, device=unit.device)
            .expand(b, d)
            .masked_fill(~used, d)
            .sort(dim=1)
            .values[:, :count]
        )
        if self.block > 1:
            subsets = t.arange(2**self.block, device=unit.device)
            bits = ((subsets[:, None] >> t.arange(self.block, device=unit.device)) & 1).bool()
            self.sign = (1 - 2 * (bits.sum(dim=1) % 2)).to(dtype)
            union = (chunks.unsqueeze(2) & bits[None, None, :, :, None]).any(dim=3).flatten(1, 2)
            length = int(union.sum(dim=-1).max())
            terms = (
                t.arange(d, device=unit.device)
                .expand_as(union)
                .masked_fill(~union, d)
                .sort(dim=2)
                .values[:, :, :length]
            )
            width = max(length, ids.size(2))
            ids = t.cat(
                (
                    t.nn.functional.pad(ids, (0, width - ids.size(2)), value=d),
                    t.nn.functional.pad(terms, (0, width - length), value=d),
                ),
                dim=1,
            )
            member = t.cat((member, union), dim=1)
        self.ids = ids
        self.small = self.m <= 4
        if self.small:
            self.equal = ids[:, None, :, :] == self.candidates[:, :, None, None]
            self.member = self.equal.any(dim=-1)
        else:
            self.member = (
                t.nn.functional.pad(member, (0, 1))
                .gather(2, self.candidates[:, None, :].expand(-1, ids.size(1), -1))
                .transpose(1, 2)
            )

    def predict(self, y: Optional[t.Tensor] = None) -> None:
        """Advance underlying belief state by one Markov step."""
        self.model.predict(y)

    def update_weak(self, y: t.Tensor) -> None:
        """Assimilate weak signal `y[B, D]` into underlying belief state."""
        self.model.update_weak(y)

    def terms(self) -> Tuple[t.Tensor, t.Tensor, t.Tensor]:
        q = t.nn.functional.pad(self.model.q, (0, 1), value=1.0)
        factors = q.gather(1, self.ids.flatten(1)).view_as(self.ids)
        return q, factors, ordered_prod(factors)

    def distribution(self, terms: t.Tensor) -> Tuple[t.Tensor, t.Tensor]:
        paths = terms[..., : self.m]
        if self.block == 1:
            none = ordered_prod(1.0 - paths)
        else:
            groups = terms[..., self.m :].unflatten(-1, (-1, 2**self.block))
            none = ordered_prod(compensated(groups * self.sign).clamp(0.0, 1.0))
        return paths, none

    def evaluate(self, terms: t.Tensor) -> Tuple[t.Tensor, t.Tensor]:
        paths, none = self.distribution(terms)
        best = paths.amax(dim=-1)
        a = self.active[:, None, :].expand(-1, paths.size(1), -1)
        active = paths.gather(2, a.clamp_min(0)).squeeze(2).masked_fill(self.active < 0, 0.0)
        risk = t.where(best >= self.tau, 2.0 * (1.0 - best), 1.0 - none)
        target_entropy = safe_entr(active) + safe_entr(none) + safe_entr(1.0 - active - none)
        return risk, target_entropy

    def scores(self) -> Tuple[t.Tensor, t.Tensor]:
        """Return per-source Expected Free Energy `g[B, N]` and per-candidate `ig[B, C]`."""
        q, x, base = self.terms()
        prob = q.gather(1, self.candidates)
        base = base.unsqueeze(1)
        risk, h = self.evaluate(base)
        if self.small:
            success = ordered_prod(x.unsqueeze(1).masked_fill(self.equal, 1.0))
        else:
            success = t.where(
                self.member,
                base / prob.masked_fill(prob == 0.0, 1.0).unsqueeze(-1),
                base,
            ).clamp(0.0, 1.0)
        failure = t.where(self.member, 0.0, base)
        r1, h1 = self.evaluate(success)
        r0, h0 = self.evaluate(failure)
        ig = (h - (prob * h1 + (1.0 - prob) * h0)).clamp_min(0.0)
        change = prob * r1 + (1.0 - prob) * r0 - risk - self.beta * ig
        change = change.masked_fill((prob == 0.0) | (prob == 1.0), 0.0)
        by_unit = t.zeros_like(q).scatter_(1, self.candidates, change)
        g = risk + by_unit.gather(1, self.model.unit) / (1 + 5 * self.miss).to(q.dtype)
        return g, ig

    def begin(self, y: Optional[t.Tensor] = None) -> None:
        """Start a new decision tick (`t -> t + 1`), predict prior dynamics, and reset slot mask."""
        self.time += 1
        self.model.predict(y)
        self.used = t.zeros_like(self.goal)

    def pick(self) -> t.Tensor:
        """Select highest-priority probe index `[B, 1]` minimizing EFE `G = E[risk] - beta * IG`."""
        g, _ = self.scores()
        valid = ~self.used
        if self.mask:
            valid = valid & self.goal
        if self.cool:
            wet = valid & (self.until <= self.time)
            valid = t.where(wet.any(dim=1, keepdim=True), wet, valid)
        g = g.masked_fill(~valid, t.inf)
        p = self.model.q.gather(1, self.model.unit)
        secondary = safe_entr(p) + safe_entr(1.0 - p)
        return secondary.masked_fill(g != g.amin(dim=1, keepdim=True), -1.0).argmax(
            dim=1, keepdim=True
        )

    def observe(self, i: t.Tensor, v: t.Tensor) -> None:
        """Record outcome `v[B, 1]` (`1` alive, `0` failed, `-1` unavailable) for probe `i[B, 1]`."""
        self.used.scatter_(1, i, True)
        self.model.condition(i, v)
        misses = t.where(v < 0, self.miss.gather(1, i) + 1, 0)
        self.miss.scatter_(1, i, misses)
        if self.cool:
            self.until.scatter_(
                1,
                i,
                t.where(v < 0, self.time + (1 << misses.clamp_max(self.cool)), 0),
            )

    def publish(self) -> t.Tensor:
        """Publish best active branch `[B, 1]` if its survival probability `>= tau`, else `-1`."""
        best, index = self.terms()[2][:, : self.m].max(dim=1, keepdim=True)
        self.active = index.masked_fill(best < self.tau, -1)
        return self.active
