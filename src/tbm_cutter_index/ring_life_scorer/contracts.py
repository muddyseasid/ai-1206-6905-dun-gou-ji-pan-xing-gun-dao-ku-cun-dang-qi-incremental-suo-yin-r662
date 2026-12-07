from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

SUITABILITY_CLASSES: tuple[str, ...] = (
    "OPTIMAL",
    "MARGINAL",
    "HIGH_WEAR_RISK",
    "INCOMPATIBLE",
)

DEFAULT_CALIBRATION_CONFIG: dict[str, Any] = {
    "temperature": 1.85,
    "ood_energy_threshold": -1.15,
    "ood_z_threshold": 4.2,
    "feature_means": [125.0, 0.38, 2.4, 0.32, 1850.0, 19.0],
    "feature_stds": [58.0, 0.22, 1.35, 0.24, 980.0, 3.6],
    "var_eps": 1e-6,
}


@dataclass(frozen=True)
class LifeScoreInput:
    sample_id: str
    cutter_id: str
    target_ucs_mpa: float
    target_quartz_pct: float
    target_cai: float
    wear_ratio: float
    track_radius_mm: float
    blade_width_mm: float
    cutter_ucs_mpa: float
    rrf_score: float = 0.03
    override_logits: tuple[float, ...] | None = None

    def to_features(self) -> tuple[float, ...]:
        return (
            float(self.target_ucs_mpa),
            float(self.target_quartz_pct),
            float(self.target_cai),
            float(self.wear_ratio),
            float(self.track_radius_mm),
            float(self.blade_width_mm),
        )


@dataclass(frozen=True)
class LifeScoreOutput:
    sample_id: str
    cutter_id: str
    valid: bool
    raw_logits: tuple[float, ...]
    calibrated_probs: tuple[float, ...]
    predicted_class: str
    confidence: float
    free_energy: float
    max_z_distance: float
    is_ood: bool
    decision: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["raw_logits"] = list(self.raw_logits)
        d["calibrated_probs"] = [round(p, 8) for p in self.calibrated_probs]
        return d


@dataclass(frozen=True)
class BatchScoreResult:
    outputs: list[LifeScoreOutput]
    valid_count: int
    masked_count: int
    ood_rejected_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_count": self.valid_count,
            "masked_count": self.masked_count,
            "ood_rejected_count": self.ood_rejected_count,
            "outputs": [o.to_dict() for o in self.outputs],
        }


@dataclass(frozen=True)
class CalibrationSummary:
    raw_ece: float
    calibrated_ece: float
    temperature: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
