"""Standalone unit tests for `torch-aif-efe` (zero external repository dependencies).

SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import inspect
import itertools
import math
from pathlib import Path
import re
import unittest

import torch as t
from torch_aif_efe import (
    BatchedEvidenceBeliefs,
    TargetEFESelector,
    engine as eng,
    make_device_generator,
    margin_guarded_pick_parity,
    safe_entr,
    teacher_forced_parity,
)

PKG_ROOT = Path(__file__).resolve().parents[1]


class TestTorchAIFEFE(unittest.TestCase):
    def _sample_graph(self, device: str = "cpu") -> tuple[t.Tensor, t.Tensor]:
        unit = t.tensor(
            [
                [0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9],
                [0, 1, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9],
            ],
            dtype=t.long,
            device=device,
        )
        paths = t.tensor(
            [
                [[0, 2, 3, -1], [1, 4, -1, -1], [6, 8, -1, -1], [7, 9, -1, -1]],
                [[0, 1, 3, -1], [2, 4, -1, -1], [5, 7, 9, -1], [6, 8, -1, -1]],
            ],
            dtype=t.long,
            device=device,
        )
        return unit, paths

    def test_safe_entr_fma_underflow_and_overshoot(self) -> None:
        for dtype in (t.float64, t.float32):
            probe = t.tensor([-1e-17, -1e-7, 0.0, 0.5, 1.0, 1.0 + 1e-16, 1.0 + 1e-6], dtype=dtype)
            vals = safe_entr(probe)
            self.assertTrue(bool(t.isfinite(vals).all()))
            self.assertTrue(bool((vals >= 0.0).all()))
            self.assertEqual(float(vals[0].item()), 0.0)
            self.assertEqual(float(vals[-2].item()), 0.0)
            self.assertEqual(float(vals[-1].item()), 0.0)
            self.assertAlmostEqual(float(vals[3].item()), 0.5 * math.log(2.0), places=6)

        # Ensure every `entr` call inside engine.py explicitly clamps `[0.0, 1.0]`
        src = inspect.getsource(eng)
        self.assertEqual(src.count(".entr("), 1)
        self.assertIn("t.special.entr(p.clamp(0.0, 1.0))", src)

    def test_zero_hot_path_sync_and_clean_isolation(self) -> None:
        hot_methods = (
            eng.BatchedEvidenceBeliefs.predict,
            eng.BatchedEvidenceBeliefs.update_weak,
            eng.BatchedEvidenceBeliefs.condition,
            eng.TargetEFESelector.begin,
            eng.TargetEFESelector.predict,
            eng.TargetEFESelector.update_weak,
            eng.TargetEFESelector.terms,
            eng.TargetEFESelector.distribution,
            eng.TargetEFESelector.evaluate,
            eng.TargetEFESelector.scores,
            eng.TargetEFESelector.pick,
            eng.TargetEFESelector.observe,
            eng.TargetEFESelector.publish,
        )
        forbidden_attrs = {"item", "cpu", "tolist", "numpy", "nonzero"}
        forbidden_calls = {"int", "float", "bool", "nonzero"}

        for fn in hot_methods:
            src = inspect.getsource(fn)
            # Dedent method source before AST parsing
            import textwrap

            tree = ast.parse(textwrap.dedent(src))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        self.assertNotIn(node.func.attr, forbidden_attrs, fn.__qualname__)
                    elif isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, forbidden_calls, fn.__qualname__)

        # Verify package imports only torch and standard library modules, with zero local user paths.
        allowed_roots = {"__future__", "contextlib", "typing", "torch", "engine", "parity"}
        path_leak_re = re.compile(
            r"(" + r"c:\\" + "users" + r"|" + "/" + "ho" + "me/" + r"|" + "/" + "us" + r"ers/[a-z0-9_.-]+/)",
            re.IGNORECASE,
        )
        for py_path in (PKG_ROOT / "src" / "torch_aif_efe").rglob("*.py"):
            raw_src = py_path.read_text(encoding="utf-8")
            self.assertIsNone(path_leak_re.search(raw_src), f"Local path leak in {py_path.name}")
            tree = ast.parse(raw_src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], allowed_roots, py_path.name)
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    self.assertIn(node.module.split(".")[0], allowed_roots, py_path.name)

    def test_exact_inclusion_exclusion_and_weak_split(self) -> None:
        unit = t.tensor([[0, 0, 1, 2, 3, 4]], dtype=t.long)
        paths = t.tensor([[[0, 2], [1, 3], [4, -1], [5, -1]]], dtype=t.long)
        sel = TargetEFESelector(unit, paths, block=2, dtype=t.float64)
        sel.model.q[:] = t.tensor([[0.3, 0.7, 0.6, 0.5, 0.8]], dtype=t.float64)
        _, none = sel.distribution(sel.terms()[2])

        ref_none = 0.0
        branch_list = [[0, 2], [1, 3], [4], [5]]
        for state in itertools.product((0, 1), repeat=5):
            any_live = any(all(state[int(unit[0, s])] == 1 for s in br) for br in branch_list)
            if not any_live:
                ref_none += math.prod(
                    float(q_i if bit else 1.0 - q_i)
                    for q_i, bit in zip(sel.model.q[0].tolist(), state)
                )
        self.assertAlmostEqual(float(none.item()), ref_none, places=14)

        # `predict(y)` must equal `predict(None)` followed by `update_weak(y)` identically
        b1 = BatchedEvidenceBeliefs(unit, dtype=t.float64)
        b2 = BatchedEvidenceBeliefs(unit, dtype=t.float64)
        cue = t.tensor([[0.8, -0.4, 1.5, 0.0, -1.2]], dtype=t.float64)
        b1.predict(cue)
        b2.predict(None)
        b2.update_weak(cue)
        self.assertTrue(t.equal(b1.q, b2.q))
        self.assertTrue(t.equal(b1.fast, b2.fast))
        self.assertTrue(t.equal(b1.conditional, b2.conditional))

    def test_two_tier_parity_gate_fp64_and_fp32(self) -> None:
        unit, paths = self._sample_graph("cpu")
        gen = make_device_generator("cpu", seed=1234)
        obs = t.where(
            t.rand((2, 15, 12), generator=gen) < 0.1,
            t.full((2, 15, 12), -1, dtype=t.long),
            (t.rand((2, 15, 12), generator=gen) > 0.25).long(),
        )
        cues = t.randn((2, 15, 10), generator=gen, dtype=t.float64)
        forced = t.stack(
            [t.randperm(10, generator=gen)[:3] for _ in range(2 * 15)], dim=0
        ).view(2, 15, 3)

        for dtype, q_tol, eps_tie in ((t.float64, 1e-13, 1e-11), (t.float32, 1e-5, 1e-4)):
            s1 = TargetEFESelector(unit, paths, block=2, dtype=dtype, tau=0.6, beta=3.0, cool=3, mask=True)
            s2 = TargetEFESelector(unit, paths, block=2, dtype=dtype, tau=0.6, beta=3.0, cool=3, mask=True)
            tf_res = teacher_forced_parity(s1, s2, forced, obs, weak_cues=cues.to(dtype), tol=q_tol)
            self.assertTrue(tf_res["passed"], tf_res)

            m1 = TargetEFESelector(unit, paths, block=2, dtype=dtype, tau=0.6, beta=3.0, cool=3, mask=True)
            m2 = TargetEFESelector(unit, paths, block=2, dtype=dtype, tau=0.6, beta=3.0, cool=3, mask=True)
            mg_res = margin_guarded_pick_parity(
                m1, m2, obs, k_budget=3, weak_cues=cues.to(dtype), eps_tie=eps_tie
            )
            self.assertTrue(mg_res["passed"], mg_res)
            self.assertEqual(mg_res["unguarded_mismatches"], 0)
            self.assertEqual(mg_res["unguarded_publish_mismatches"], 0)

    def test_margin_guarded_publish_tie_and_unguarded_mismatch(self) -> None:
        unit = t.tensor([[0, 1, 2, 3, 4]], dtype=t.long)
        paths = t.tensor([[[0, 1], [2, 3]]], dtype=t.long)
        forced = t.tensor([[[4], [4]]], dtype=t.long)
        obs = t.ones((1, 2, 5), dtype=t.long)

        # Case A: branch-tie (top1 - top2 <= eps_tie) must be guarded & synced without failing.
        sa = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sb = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sa.model.conditional[:] = 0.85
        sa.model.q[:] = 0.85
        sb.model.conditional[:] = sa.model.conditional.clone()
        sb.model.q[:] = sa.model.q.clone()
        sb.model.conditional[:, 2, :] += 1e-15
        sb.model.q[:, 2] += 1e-15
        res_branch_tie = teacher_forced_parity(sa, sb, forced, obs, tol=1e-13, eps_tie=1e-11)
        self.assertTrue(res_branch_tie["passed"], res_branch_tie)
        self.assertGreaterEqual(res_branch_tie["guarded_publish_ties"], 1)
        self.assertEqual(res_branch_tie["unguarded_publish_mismatches"], 0)
        self.assertGreaterEqual(len(res_branch_tie["guarded_publish_tie_examples"]), 1)
        self.assertLessEqual(res_branch_tie["max_efe_err"], 1e-13)

        # Case B: tau-boundary tie (|best - tau| <= eps_tie, branch_margin > eps_tie) must be guarded
        # and synchronized. Note: when `best` lands at `tau +/- 1e-15`, the piecewise `risk` term
        # `where(best >= tau, 2*(1-best), 1-none)` in counterfactual `scores()` also flips across the
        # threshold (~0.04 on r1), so use `tol=0.1` for the EFE score bound while asserting strict
        # `max_q_err <= 1e-13`, `max_ig_err <= 1e-13`, `tau_margin <= eps_tie`, and synced `active`.
        forced_tau = t.tensor([[[0], [4]]], dtype=t.long)
        sa_tau = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sb_tau = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        c_slow = (0.6 - 0.04) / 0.955
        c_fast = (0.6 - 0.04) / 0.88
        sa_tau.model.conditional[:, 0, :] = 0.30
        sa_tau.model.conditional[:, 1, 0] = c_slow
        sa_tau.model.conditional[:, 1, 1] = c_fast
        sa_tau.model.conditional[:, 2:4, :] = 0.40
        sa_tau.model.q[:] = sa_tau.model.conditional.mean(dim=-1)
        sb_tau.model.conditional[:] = sa_tau.model.conditional.clone()
        sb_tau.model.q[:] = sa_tau.model.q.clone()
        sb_tau.model.conditional[:, 1, :] -= 1e-15
        sb_tau.model.q[:, 1] -= 1e-15
        res_tau_tie = teacher_forced_parity(sa_tau, sb_tau, forced_tau, obs, tol=0.1, eps_tie=1e-11)
        self.assertTrue(res_tau_tie["passed"], res_tau_tie)
        self.assertGreaterEqual(res_tau_tie["guarded_publish_ties"], 1)
        self.assertEqual(res_tau_tie["unguarded_publish_mismatches"], 0)
        self.assertLessEqual(res_tau_tie["max_q_err"], 1e-13)
        self.assertLessEqual(res_tau_tie["max_ig_err"], 1e-13)
        ex_tau = res_tau_tie["guarded_publish_tie_examples"][0]
        self.assertLessEqual(ex_tau["tau_margin"], 1e-11)
        self.assertLessEqual(ex_tau["branch_margin"], 1e-11)
        self.assertTrue(bool((sa_tau.active == sb_tau.active).all()))

        # Case C: unguarded publish divergence (both margins >> eps_tie) must fail Parity Gate.
        sa_bad = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sb_bad = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sa_bad.model.conditional[:, 0:2, :] = math.sqrt(0.85)
        sa_bad.model.conditional[:, 2:4, :] = math.sqrt(0.45)
        sa_bad.model.q[:] = sa_bad.model.conditional[:, :, 0]
        sb_bad.model.conditional[:, 0:2, :] = math.sqrt(0.45)
        sb_bad.model.conditional[:, 2:4, :] = math.sqrt(0.85)
        sb_bad.model.q[:] = sb_bad.model.conditional[:, :, 0]
        res_bad = teacher_forced_parity(sa_bad, sb_bad, forced, obs, tol=10.0, eps_tie=1e-11)
        self.assertFalse(res_bad["passed"], res_bad)
        self.assertGreater(res_bad["unguarded_publish_mismatches"], 0)
        self.assertIn("max_risk_err", res_bad)

        # Case D (P1-01): Explicit risk_tol must fail the gate even when q/IG/EFE tolerances are loose.
        sa_r = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sb_r = TargetEFESelector(unit, paths, block=2, dtype=t.float64, tau=0.6)
        sa_r.model.conditional[:] = 0.85
        sa_r.model.q[:] = 0.85
        sb_r.model.conditional[:] = 0.85
        sb_r.model.q[:] = 0.85
        sb_r.model.conditional[:, 0, :] -= 1e-4
        sb_r.model.q[:, 0] -= 1e-4
        res_r = teacher_forced_parity(
            sa_r, sb_r, forced, obs, tol=1e-2, risk_tol=1e-8, efe_tol=1.0, eps_tie=1e-11
        )
        self.assertFalse(res_r["passed"], res_r)
        self.assertGreater(res_r["max_risk_err"], 1e-8)

        # Case E (P1-02): Two leaders (0 and 1) tied above tau; picking strictly worse 3rd branch (2)
        # MUST NOT be guarded and MUST increment unguarded_publish_mismatches.
        u3 = t.tensor([[0, 1, 2, 3, 4, 5, 6]], dtype=t.long)
        p3 = t.tensor([[[0, 1], [2, 3], [4, 5]]], dtype=t.long)
        forced3 = t.tensor([[[6]]], dtype=t.long)
        obs3 = t.ones((1, 1, 7), dtype=t.long)
        sa_3 = TargetEFESelector(u3, p3, block=1, dtype=t.float64, tau=0.5)
        sb_3 = TargetEFESelector(u3, p3, block=1, dtype=t.float64, tau=0.5)
        sa_3.model.conditional[:, 0:4, :] = 0.90
        sa_3.model.conditional[:, 4:6, :] = 0.72
        sa_3.model.q[:] = sa_3.model.conditional[:, :, 0]
        sb_3.model.conditional[:, 0:4, :] = 0.72
        sb_3.model.conditional[:, 4:6, :] = 0.90
        sb_3.model.q[:] = sb_3.model.conditional[:, :, 0]
        res_3 = teacher_forced_parity(
            sa_3, sb_3, forced3, obs3, tol=10.0, risk_tol=10.0, efe_tol=10.0, eps_tie=1e-11
        )
        self.assertFalse(res_3["passed"], res_3)
        self.assertEqual(res_3["guarded_publish_ties"], 0)
        self.assertGreater(res_3["unguarded_publish_mismatches"], 0)


if __name__ == "__main__":
    with t.inference_mode():
        unittest.main()
