from __future__ import annotations

import math
import unittest
from decimal import Decimal, getcontext

from tbm_cutter_index.ring_life_scorer import (
    LifeScoreInput,
    RingLifeScorerService,
    shifted_logsumexp,
    shifted_softmax,
)


def _make_item(sample_id: str = "S1", target_ucs: float = 180.0, wear_ratio: float = 0.12) -> LifeScoreInput:
    return LifeScoreInput(
        sample_id=sample_id,
        cutter_id="0042-F04",
        target_ucs_mpa=target_ucs,
        target_quartz_pct=0.44,
        target_cai=3.6,
        wear_ratio=wear_ratio,
        track_radius_mm=1800.0,
        blade_width_mm=22.0,
        cutter_ucs_mpa=185.0,
        rrf_score=0.032,
    )


class TestRingLifeScorer(unittest.TestCase):
    def test_extreme_logits_logsumexp_stability(self) -> None:
        extreme_pos = [500.0, 499.0, 480.0, -500.0]
        extreme_neg = [-500.0, -502.0, -510.0, -520.0]
        lse_pos = shifted_logsumexp(extreme_pos)
        lse_neg = shifted_logsumexp(extreme_neg)
        self.assertTrue(math.isfinite(lse_pos))
        self.assertTrue(math.isfinite(lse_neg))

        getcontext().prec = 80
        ref_pos = float((sum((Decimal(str(x))).exp() for x in extreme_pos)).ln())
        self.assertLess(abs(lse_pos - ref_pos), 1e-9)

        probs = shifted_softmax(extreme_pos, temperature=1.5)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_batch_invariance_single_vs_padded_batch(self) -> None:
        svc = RingLifeScorerService()
        target = _make_item("S-TARGET", target_ucs=190.0, wear_ratio=0.1)
        distractor = _make_item("S-DIST", target_ucs=310.0, wear_ratio=0.85)
        pad_slot = _make_item("S-PAD", target_ucs=0.0, wear_ratio=0.0)

        single_out = svc.score_single(target)
        batch_out = svc.score_batch([target, distractor, pad_slot, pad_slot], valid_mask=[1, 1, 0, 0])
        self.assertEqual(batch_out.valid_count, 2)
        self.assertEqual(batch_out.masked_count, 2)
        self.assertEqual(batch_out.outputs[2].decision, "SKIPPED_PAD")

        batched_target = batch_out.outputs[0]
        self.assertEqual(batched_target.decision, single_out.decision)
        self.assertAlmostEqual(batched_target.confidence, single_out.confidence, places=12)
        self.assertAlmostEqual(batched_target.free_energy, single_out.free_energy, places=12)
        for p1, p2 in zip(single_out.calibrated_probs, batched_target.calibrated_probs):
            self.assertLess(abs(p1 - p2), 1e-12)

    def test_ood_work_order_rejected_and_ece_improves(self) -> None:
        svc = RingLifeScorerService()
        ood_item = LifeScoreInput(
            sample_id="S-OOD",
            cutter_id="0042-F04",
            target_ucs_mpa=460.0,
            target_quartz_pct=0.98,
            target_cai=8.5,
            wear_ratio=0.1,
            track_radius_mm=5900.0,
            blade_width_mm=44.0,
            cutter_ucs_mpa=215.0,
        )
        out = svc.score_single(ood_item)
        self.assertTrue(out.is_ood)
        self.assertEqual(out.decision, "REJECT_OOD")
        self.assertEqual(out.reason_code, "OOD_STRATA_OR_GEOMETRY")

        overconfident_logits = [
            [4.2, 1.0, -1.0, -2.0] for _ in range(10)
        ]
        labels = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]
        cal_summary = svc.evaluate_temperature_calibration(overconfident_logits, labels)
        self.assertLess(cal_summary.calibrated_ece, cal_summary.raw_ece)

    def test_invalid_domain_geometry_triggers_ood(self) -> None:
        svc = RingLifeScorerService()
        bad_geom = _make_item("S-NEG")
        bad_geom = LifeScoreInput(
            sample_id="S-NEG",
            cutter_id="0042-F04",
            target_ucs_mpa=-10.0,
            target_quartz_pct=0.4,
            target_cai=2.5,
            wear_ratio=0.1,
            track_radius_mm=1500.0,
            blade_width_mm=19.0,
            cutter_ucs_mpa=100.0,
        )
        out = svc.score_single(bad_geom)
        self.assertTrue(out.is_ood)
        self.assertEqual(out.decision, "REJECT_OOD")

    def test_high_wear_triggers_hold_for_inspection(self) -> None:
        svc = RingLifeScorerService()
        worn = _make_item("S-WORN", target_ucs=185.0, wear_ratio=0.88)
        out = svc.score_single(worn)
        self.assertFalse(out.is_ood)
        self.assertEqual(out.decision, "HOLD_FOR_INSPECTION")

    def test_mismatched_mask_length_raises_value_error(self) -> None:
        svc = RingLifeScorerService()
        with self.assertRaises(ValueError):
            svc.score_batch([_make_item("S1")], valid_mask=[1, 0])
