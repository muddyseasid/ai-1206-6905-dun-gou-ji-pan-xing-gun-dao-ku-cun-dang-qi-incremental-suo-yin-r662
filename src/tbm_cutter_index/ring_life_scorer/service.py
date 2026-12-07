from __future__ import annotations

import math
from typing import Any, Sequence

from tbm_cutter_index.ring_life_scorer.contracts import (
    DEFAULT_CALIBRATION_CONFIG,
    SUITABILITY_CLASSES,
    BatchScoreResult,
    CalibrationSummary,
    LifeScoreInput,
    LifeScoreOutput,
)


def shifted_logsumexp(logits: Sequence[float]) -> float:
    if not logits:
        raise ValueError("Logits sequence must not be empty")
    max_val = max(logits)
    if not math.isfinite(max_val):
        raise ValueError("Logits contain non-finite value")
    total = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(total)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    if not logits:
        return ()
    scaled = [float(x) / temperature for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / denom for val in exps)


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[int],
    num_bins: int = 10,
) -> float:
    if not confidences or len(confidences) != len(correctness):
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        in_bin = [
            (conf, corr)
            for conf, corr in zip(confidences, correctness)
            if (low <= conf <= high if b == num_bins - 1 else low <= conf < high)
        ]
        if not in_bin:
            continue
        avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
        avg_acc = sum(k for _, k in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_acc - avg_conf)
    return round(ece, 8)


class RingLifeScorerService:
    """Calibrated, batch-invariant disc cutter life scorer with free-energy OOD rejection."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(DEFAULT_CALIBRATION_CONFIG)
        if config:
            cfg.update(config)
        self.temperature = float(cfg["temperature"])
        self.ood_energy_threshold = float(cfg["ood_energy_threshold"])
        self.ood_z_threshold = float(cfg["ood_z_threshold"])
        self.feature_means = tuple(float(v) for v in cfg["feature_means"])
        self.feature_stds = tuple(float(v) for v in cfg["feature_stds"])
        self.var_eps = float(cfg.get("var_eps", 1e-6))

    def _standardize_single(self, features: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
        z_vals: list[float] = []
        max_abs_z = 0.0
        for x, mu, sigma in zip(features, self.feature_means, self.feature_stds):
            denom = math.sqrt((sigma * sigma) + self.var_eps)
            z = (x - mu) / denom
            z_vals.append(z)
            if abs(z) > max_abs_z:
                max_abs_z = abs(z)
        return tuple(z_vals), max_abs_z

    def _compute_raw_logits(self, item: LifeScoreInput, z_vec: tuple[float, ...]) -> tuple[float, ...]:
        if item.override_logits is not None:
            if len(item.override_logits) != len(SUITABILITY_CLASSES):
                raise ValueError("override_logits length must match SUITABILITY_CLASSES")
            return tuple(float(x) for x in item.override_logits)

        ucs_gap = abs(item.target_ucs_mpa - item.cutter_ucs_mpa) / 100.0
        z_ucs, z_qtz, z_cai, z_wear, z_trk, z_bld = z_vec
        wear_penalty = max(0.0, item.wear_ratio) * 4.5
        rrf_bonus = item.rrf_score * 30.0

        optimal = 2.6 - 2.2 * ucs_gap - wear_penalty + 0.65 * rrf_bonus - 0.18 * (z_qtz * z_qtz)
        marginal = 1.4 - 0.75 * ucs_gap - 0.45 * wear_penalty + 0.25 * rrf_bonus - 0.1 * abs(z_cai)
        high_wear = -0.3 + 1.9 * item.wear_ratio + 0.85 * max(0.0, z_cai) + 0.4 * max(0.0, z_ucs)
        incompatible = -1.1 + 2.4 * ucs_gap + 0.35 * abs(z_trk) + 0.35 * abs(z_bld)
        return (
            round(optimal, 8),
            round(marginal, 8),
            round(high_wear, 8),
            round(incompatible, 8),
        )

    def _check_domain_invalid(self, item: LifeScoreInput) -> bool:
        if item.target_ucs_mpa <= 0.0 or item.blade_width_mm <= 0.0 or item.track_radius_mm <= 0.0:
            return True
        if not (0.0 <= item.target_quartz_pct <= 1.0):
            return True
        if item.wear_ratio < 0.0 or item.wear_ratio > 1.0:
            return True
        return False

    def score_single(self, item: LifeScoreInput) -> LifeScoreOutput:
        features = item.to_features()
        z_vec, max_z = self._standardize_single(features)
        raw_logits = self._compute_raw_logits(item, z_vec)
        probs = shifted_softmax(raw_logits, temperature=self.temperature)
        scaled_logits = [x / self.temperature for x in raw_logits]
        free_energy = -self.temperature * shifted_logsumexp(scaled_logits)

        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        confidence = probs[best_idx]
        predicted_cls = SUITABILITY_CLASSES[best_idx]

        domain_invalid = self._check_domain_invalid(item)
        is_ood = domain_invalid or (max_z > self.ood_z_threshold) or (free_energy > self.ood_energy_threshold)
        if is_ood:
            decision = "REJECT_OOD"
            reason = "OOD_STRATA_OR_GEOMETRY"
        elif predicted_cls == "INCOMPATIBLE" or (predicted_cls == "HIGH_WEAR_RISK" and confidence >= 0.5):
            decision = "HOLD_FOR_INSPECTION"
            reason = f"RISK_CLASS_{predicted_cls}"
        else:
            decision = "ACCEPT_FIT"
            reason = f"CALIBRATED_{predicted_cls}"

        return LifeScoreOutput(
            sample_id=item.sample_id,
            cutter_id=item.cutter_id,
            valid=True,
            raw_logits=raw_logits,
            calibrated_probs=probs,
            predicted_class=predicted_cls,
            confidence=round(confidence, 8),
            free_energy=round(free_energy, 8),
            max_z_distance=round(max_z, 8),
            is_ood=is_ood,
            decision=decision,
            reason_code=reason,
        )

    def score_batch(
        self,
        items: Sequence[LifeScoreInput],
        valid_mask: Sequence[int] | None = None,
    ) -> BatchScoreResult:
        """Scores a padded batch while preserving exact single-sample invariance."""
        if valid_mask is not None and len(valid_mask) != len(items):
            raise ValueError("valid_mask length must match items length")

        outputs: list[LifeScoreOutput] = []
        valid_count = 0
        masked_count = 0
        ood_count = 0

        for idx, item in enumerate(items):
            is_valid = True if valid_mask is None else bool(valid_mask[idx])
            if not is_valid:
                masked_count += 1
                outputs.append(
                    LifeScoreOutput(
                        sample_id=item.sample_id,
                        cutter_id=item.cutter_id,
                        valid=False,
                        raw_logits=(0.0, 0.0, 0.0, 0.0),
                        calibrated_probs=(0.0, 0.0, 0.0, 0.0),
                        predicted_class="MASKED_PAD",
                        confidence=0.0,
                        free_energy=0.0,
                        max_z_distance=0.0,
                        is_ood=False,
                        decision="SKIPPED_PAD",
                        reason_code="MASKED_PADDING_SLOT",
                    )
                )
                continue
            scored = self.score_single(item)
            valid_count += 1
            if scored.is_ood:
                ood_count += 1
            outputs.append(scored)

        return BatchScoreResult(
            outputs=outputs,
            valid_count=valid_count,
            masked_count=masked_count,
            ood_rejected_count=ood_count,
        )

    def evaluate_temperature_calibration(
        self,
        logits_list: Sequence[Sequence[float]],
        true_labels: Sequence[int],
    ) -> CalibrationSummary:
        raw_confs: list[float] = []
        raw_corr: list[int] = []
        cal_confs: list[float] = []
        cal_corr: list[int] = []
        for logits, label in zip(logits_list, true_labels):
            p_raw = shifted_softmax(logits, temperature=1.0)
            p_cal = shifted_softmax(logits, temperature=self.temperature)
            pred_raw = max(range(len(p_raw)), key=lambda i: p_raw[i])
            pred_cal = max(range(len(p_cal)), key=lambda i: p_cal[i])
            raw_confs.append(p_raw[pred_raw])
            raw_corr.append(1 if pred_raw == label else 0)
            cal_confs.append(p_cal[pred_cal])
            cal_corr.append(1 if pred_cal == label else 0)
        return CalibrationSummary(
            raw_ece=compute_ece(raw_confs, raw_corr),
            calibrated_ece=compute_ece(cal_confs, cal_corr),
            temperature=self.temperature,
            sample_count=len(logits_list),
        )
