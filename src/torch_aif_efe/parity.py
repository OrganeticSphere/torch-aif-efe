"""Two-tier numerical Parity Gate (teacher-forced and margin-guarded) across devices/engines.

SPDX-License-Identifier: MIT OR Apache-2.0

Tier A (`teacher_forced_parity`):
  Evaluates two `TargetEFESelector` instances on identical belief trajectories by feeding
  teacher-forced probe indices `forced_indices[B, T, K]`. With TF32 disabled, enforces
  explicit separate bounds on:
    * belief posterior `q`: `max_q_err <= tol` (`1e-13` FP64, `1e-5` FP32)
    * pragmatic expected risk: `max_risk_err <= risk_tol` (defaults to `tol`)
    * epistemic information gain `IG`: `max_ig_err <= tol`
    * composite EFE `G = E[risk] - beta * IG`: `max_efe_err <= efe_tol`
      (defaults to `risk_tol + beta * tol`)
  plus exact two-condition margin-guarded `publish()` tie verification.

Tier B (`margin_guarded_pick_parity`):
  Verifies `idx_a == idx_b` everywhere the EFE gap between the best and runner-up source
  exceeds `eps_tie` (`1e-11` in `float64`, `1e-4` in `float32`), while counting near-tied
  boundary slots without false failures from 1-ULP symmetry breaking.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import torch as t

from .engine import TargetEFESelector


@contextmanager
def _strict_ieee_floating_point():
    prev_matmul = t.backends.cuda.matmul.allow_tf32
    prev_cudnn = t.backends.cudnn.allow_tf32 if t.backends.cudnn.is_available() else False
    t.backends.cuda.matmul.allow_tf32 = False
    if t.backends.cudnn.is_available():
        t.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        t.backends.cuda.matmul.allow_tf32 = prev_matmul
        if t.backends.cudnn.is_available():
            t.backends.cudnn.allow_tf32 = prev_cudnn


def _eligible_mask(sel: TargetEFESelector) -> t.Tensor:
    valid = ~sel.used
    if sel.mask:
        valid = valid & sel.goal
    if sel.cool:
        wet = valid & (sel.until <= sel.time)
        valid = t.where(wet.any(dim=1, keepdim=True), wet, valid)
    return valid


def _pragmatic_risk_scores(sel: TargetEFESelector, g: t.Tensor, ig: t.Tensor) -> t.Tensor:
    """Recover exact per-source pragmatic risk term `g + beta * ig_eff / (1 + 5 * miss)`."""
    q_pad = t.nn.functional.pad(sel.model.q, (0, 1), value=1.0)
    prob = q_pad.gather(1, sel.candidates)
    ig_eff = ig.masked_fill((prob == 0.0) | (prob == 1.0), 0.0)
    ig_by_unit = t.zeros_like(q_pad).scatter_(1, sel.candidates, ig_eff)
    return g + float(sel.beta) * ig_by_unit.gather(1, sel.model.unit) / (1 + 5 * sel.miss).to(q_pad.dtype)


def _guarded_publish_step(
    selector_a: TargetEFESelector,
    selector_b: TargetEFESelector,
    tick: int,
    eps_tie: float,
    dev_b: t.device,
    examples: List[Dict[str, Any]],
    max_examples: int = 8,
) -> Tuple[int, int]:
    """Run `publish()` on both selectors with strict two-condition tie guarding and state sync.

    For every batch item where `active_a != active_b`, using reference probabilities `p_a`
    from `selector_a` and threshold `tau`:
      * Both publish a branch (`active_a >= 0` and `active_b >= 0`):
        guarded ONLY if `|p_a[active_a] - p_a[active_b]| <= eps_tie` AND `p_a[active_b] >= tau - eps_tie`.
        Selecting a strictly worse 3rd branch when two leaders tie MUST fail as unguarded.
      * One publishes branch `k >= 0` and the other abstains (`-1`):
        guarded ONLY if `|p_a[k] - tau| <= eps_tie` AND `(max_j p_a[j] - p_a[k]) <= eps_tie`.
    """
    branch_probs_a = selector_a.terms()[2][:, : selector_a.m].detach().to("cpu")
    active_a = selector_a.publish()
    active_b = selector_b.publish()

    act_a_cpu = active_a.detach().to("cpu").squeeze(1)
    act_b_cpu = active_b.detach().to("cpu").squeeze(1)
    diff_mask = act_a_cpu != act_b_cpu
    if not bool(diff_mask.any()):
        return 0, 0

    bsz = branch_probs_a.size(0)
    tau = float(selector_a.tau)
    guarded_flags = t.zeros(bsz, dtype=t.bool)
    unguarded_flags = t.zeros(bsz, dtype=t.bool)

    for b_idx in range(bsz):
        if not bool(diff_mask[b_idx]):
            continue
        aa = int(act_a_cpu[b_idx].item())
        ab = int(act_b_cpu[b_idx].item())
        p_row = branch_probs_a[b_idx]
        max_p = float(p_row.max().item())

        if aa >= 0 and ab >= 0:
            pa = float(p_row[aa].item())
            pb = float(p_row[ab].item())
            b_margin = abs(pa - pb)
            t_margin = abs(pb - tau)
            is_guarded = (b_margin <= eps_tie) and (pb >= tau - eps_tie)
        else:
            k = aa if aa >= 0 else ab
            pk = float(p_row[k].item())
            b_margin = max_p - pk
            t_margin = abs(pk - tau)
            is_guarded = (t_margin <= eps_tie) and (b_margin <= eps_tie)

        if is_guarded:
            guarded_flags[b_idx] = True
            if len(examples) < max_examples:
                examples.append(
                    {
                        "tick": int(tick),
                        "batch": int(b_idx),
                        "active_a": aa,
                        "active_b": ab,
                        "branch_margin": float(b_margin),
                        "tau_margin": float(t_margin),
                    }
                )
        else:
            unguarded_flags[b_idx] = True

    unguarded_count = int(unguarded_flags.sum().item())
    guarded_count = int(guarded_flags.sum().item())

    if guarded_count > 0:
        sync_mask = guarded_flags.unsqueeze(1).to(device=dev_b)
        selector_b.active = t.where(
            sync_mask,
            active_a.detach().to(device=dev_b, dtype=active_b.dtype),
            selector_b.active,
        )
        if hasattr(selector_b, "last_branch") and hasattr(selector_a, "last_branch"):
            lb_a = getattr(selector_a, "last_branch")
            if isinstance(lb_a, t.Tensor):
                lb_b = getattr(selector_b, "last_branch")
                setattr(
                    selector_b,
                    "last_branch",
                    t.where(sync_mask, lb_a.detach().to(device=dev_b, dtype=lb_b.dtype), lb_b),
                )
            else:
                setattr(selector_b, "last_branch", lb_a)

    return guarded_count, unguarded_count


def teacher_forced_parity(
    selector_a: TargetEFESelector,
    selector_b: TargetEFESelector,
    forced_indices: t.Tensor,
    observations: t.Tensor,
    weak_cues: Optional[t.Tensor] = None,
    tol: Optional[float] = None,
    eps_tie: Optional[float] = None,
    risk_tol: Optional[float] = None,
    efe_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare posterior `q`, pragmatic `risk`, epistemic `IG`, and EFE `g` on a forced tape.

    Args:
        selector_a: Reference selector (e.g. on CPU).
        selector_b: Candidate selector (e.g. on CUDA).
        forced_indices: Long tensor `[B, T, K]` of distinct valid probe indices per tick.
        observations: Long tensor `[B, T, N]` of source outcomes (`1`, `0`, `-1`).
        weak_cues: Optional float tensor `[B, T, D]` of weak cues.
        tol: Max allowed absolute discrepancy for `q` and `ig` (`1e-13` FP64, `1e-5` FP32).
        eps_tie: Margin threshold for `publish()` tie-breaking (`1e-11` FP64, `1e-4` FP32).
        risk_tol: Max allowed absolute discrepancy for pragmatic `risk` (defaults to `tol`).
        efe_tol: Max allowed absolute discrepancy for composite EFE (defaults to `risk_tol + beta * tol`).
    """
    dtype = selector_a.model.q.dtype
    if tol is None:
        tol = 1e-13 if dtype == t.float64 else 1e-5
    if eps_tie is None:
        eps_tie = 1e-11 if dtype == t.float64 else 1e-4
    if risk_tol is None:
        risk_tol = float(tol)
    if efe_tol is None:
        efe_tol = float(risk_tol) + float(selector_a.beta) * float(tol)

    dev_a = selector_a.model.q.device
    dev_b = selector_b.model.q.device
    idx_a_all = forced_indices.to(device=dev_a, dtype=t.long)
    idx_b_all = forced_indices.to(device=dev_b, dtype=t.long)
    obs_a_all = observations.to(device=dev_a, dtype=t.long)
    obs_b_all = observations.to(device=dev_b, dtype=t.long)
    cues_a = weak_cues.to(device=dev_a, dtype=dtype) if weak_cues is not None else None
    cues_b = weak_cues.to(device=dev_b, dtype=dtype) if weak_cues is not None else None

    _, n_ticks, k_budget = forced_indices.shape
    max_q_err = 0.0
    max_risk_err = 0.0
    max_ig_err = 0.0
    max_efe_err = 0.0
    guarded_publish_ties = 0
    unguarded_publish_mismatches = 0
    publish_tie_examples: List[Dict[str, Any]] = []
    nan_inf_count = 0

    with t.no_grad(), _strict_ieee_floating_point():
        for tick in range(n_ticks):
            ya = None if cues_a is None else cues_a[:, tick]
            yb = None if cues_b is None else cues_b[:, tick]
            selector_a.begin(ya)
            selector_b.begin(yb)

            qa0 = selector_a.model.q.detach().to("cpu")
            qb0 = selector_b.model.q.detach().to("cpu")
            nan_inf_count += int((~t.isfinite(qa0)).sum().item() + (~t.isfinite(qb0)).sum().item())
            max_q_err = max(max_q_err, float((qa0 - qb0).abs().max().item()))

            for slot in range(k_budget):
                ga, iga = selector_a.scores()
                gb, igb = selector_b.scores()
                ra = _pragmatic_risk_scores(selector_a, ga, iga)
                rb = _pragmatic_risk_scores(selector_b, gb, igb)

                va = _eligible_mask(selector_a).to("cpu")
                ga_cpu = ga.detach().to("cpu").masked_fill(~va, 0.0)
                gb_cpu = gb.detach().to("cpu").masked_fill(~va, 0.0)
                ra_cpu = ra.detach().to("cpu").masked_fill(~va, 0.0)
                rb_cpu = rb.detach().to("cpu").masked_fill(~va, 0.0)
                iga_cpu = iga.detach().to("cpu")
                igb_cpu = igb.detach().to("cpu")

                nan_inf_count += int(
                    (~t.isfinite(ga_cpu)).sum().item()
                    + (~t.isfinite(gb_cpu)).sum().item()
                    + (~t.isfinite(ra_cpu)).sum().item()
                    + (~t.isfinite(rb_cpu)).sum().item()
                    + (~t.isfinite(iga_cpu)).sum().item()
                    + (~t.isfinite(igb_cpu)).sum().item()
                )
                max_efe_err = max(max_efe_err, float((ga_cpu - gb_cpu).abs().max().item()))
                max_risk_err = max(max_risk_err, float((ra_cpu - rb_cpu).abs().max().item()))
                max_ig_err = max(max_ig_err, float((iga_cpu - igb_cpu).abs().max().item()))

                ia = idx_a_all[:, tick, slot : slot + 1]
                ib = idx_b_all[:, tick, slot : slot + 1]
                selector_a.observe(ia, obs_a_all[:, tick].gather(1, ia))
                selector_b.observe(ib, obs_b_all[:, tick].gather(1, ib))

                qa = selector_a.model.q.detach().to("cpu")
                qb = selector_b.model.q.detach().to("cpu")
                nan_inf_count += int((~t.isfinite(qa)).sum().item() + (~t.isfinite(qb)).sum().item())
                max_q_err = max(max_q_err, float((qa - qb).abs().max().item()))

            g_ties, u_mism = _guarded_publish_step(
                selector_a,
                selector_b,
                tick=tick,
                eps_tie=float(eps_tie),
                dev_b=dev_b,
                examples=publish_tie_examples,
            )
            guarded_publish_ties += g_ties
            unguarded_publish_mismatches += u_mism

    passed = (
        (max_q_err <= tol)
        and (max_risk_err <= risk_tol)
        and (max_ig_err <= tol)
        and (max_efe_err <= efe_tol)
        and (unguarded_publish_mismatches == 0)
        and (nan_inf_count == 0)
    )
    return {
        "passed": bool(passed),
        "dtype": str(dtype),
        "tol": float(tol),
        "risk_tol": float(risk_tol),
        "efe_tol": float(efe_tol),
        "eps_tie": float(eps_tie),
        "max_q_err": float(max_q_err),
        "max_risk_err": float(max_risk_err),
        "max_ig_err": float(max_ig_err),
        "max_efe_err": float(max_efe_err),
        "guarded_publish_ties": int(guarded_publish_ties),
        "unguarded_publish_mismatches": int(unguarded_publish_mismatches),
        "guarded_publish_tie_examples": publish_tie_examples,
        "nan_inf_count": int(nan_inf_count),
        "ticks": int(n_ticks),
        "k_budget": int(k_budget),
    }


def margin_guarded_pick_parity(
    selector_a: TargetEFESelector,
    selector_b: TargetEFESelector,
    observations: t.Tensor,
    k_budget: int,
    weak_cues: Optional[t.Tensor] = None,
    eps_tie: Optional[float] = None,
) -> Dict[str, Any]:
    """Check greedy `pick()` parity everywhere leader-to-runner-up EFE gap exceeds `eps_tie`.

    To test per-step greedy argmin consistency without cascading trajectory drift after a
    legitimate near-zero tie-break (`margin <= eps_tie`), both selectors observe the
    reference `idx_a` after recording whether `idx_a == idx_b`. `publish()` is similarly
    margin-guarded and synchronized on boundary ties.
    """
    dtype = selector_a.model.q.dtype
    if eps_tie is None:
        eps_tie = 1e-11 if dtype == t.float64 else 1e-4

    dev_a = selector_a.model.q.device
    dev_b = selector_b.model.q.device
    obs_a_all = observations.to(device=dev_a, dtype=t.long)
    obs_b_all = observations.to(device=dev_b, dtype=t.long)
    cues_a = weak_cues.to(device=dev_a, dtype=dtype) if weak_cues is not None else None
    cues_b = weak_cues.to(device=dev_b, dtype=dtype) if weak_cues is not None else None

    bsz, n_ticks, n_sources = observations.shape
    total_slots = 0
    clear_margin_slots = 0
    boundary_tie_slots = 0
    boundary_tie_divergences = 0
    unguarded_mismatches = 0
    guarded_publish_ties = 0
    unguarded_publish_mismatches = 0
    publish_tie_examples: List[Dict[str, Any]] = []

    with t.no_grad(), _strict_ieee_floating_point():
        for tick in range(n_ticks):
            ya = None if cues_a is None else cues_a[:, tick]
            yb = None if cues_b is None else cues_b[:, tick]
            selector_a.begin(ya)
            selector_b.begin(yb)

            for _ in range(k_budget):
                ga, _ = selector_a.scores()
                va = _eligible_mask(selector_a)
                ga_masked = ga.masked_fill(~va, t.inf).detach().to("cpu")
                if n_sources >= 2:
                    top2 = t.topk(ga_masked, k=2, dim=1, largest=False).values
                    margins = top2[:, 1] - top2[:, 0]
                else:
                    margins = t.full((bsz,), float("inf"), dtype=ga_masked.dtype)

                ia = selector_a.pick()
                ib = selector_b.pick()
                ia_cpu = ia.detach().to("cpu").squeeze(1)
                ib_cpu = ib.detach().to("cpu").squeeze(1)

                clear = margins > eps_tie
                same = ia_cpu == ib_cpu
                total_slots += int(bsz)
                clear_margin_slots += int(clear.sum().item())
                boundary_tie_slots += int((~clear).sum().item())
                boundary_tie_divergences += int(((~clear) & (~same)).sum().item())
                unguarded_mismatches += int((clear & (~same)).sum().item())

                ib_locked = ia_cpu.unsqueeze(1).to(device=dev_b, dtype=t.long)
                selector_a.observe(ia, obs_a_all[:, tick].gather(1, ia))
                selector_b.observe(ib_locked, obs_b_all[:, tick].gather(1, ib_locked))

            g_ties, u_mism = _guarded_publish_step(
                selector_a,
                selector_b,
                tick=tick,
                eps_tie=float(eps_tie),
                dev_b=dev_b,
                examples=publish_tie_examples,
            )
            guarded_publish_ties += g_ties
            unguarded_publish_mismatches += u_mism

    return {
        "passed": (unguarded_mismatches == 0) and (unguarded_publish_mismatches == 0),
        "dtype": str(dtype),
        "eps_tie": float(eps_tie),
        "total_slots": total_slots,
        "clear_margin_slots": clear_margin_slots,
        "boundary_tie_slots": boundary_tie_slots,
        "boundary_tie_divergences": boundary_tie_divergences,
        "unguarded_mismatches": unguarded_mismatches,
        "guarded_publish_ties": int(guarded_publish_ties),
        "unguarded_publish_mismatches": int(unguarded_publish_mismatches),
        "guarded_publish_tie_examples": publish_tie_examples,
    }
