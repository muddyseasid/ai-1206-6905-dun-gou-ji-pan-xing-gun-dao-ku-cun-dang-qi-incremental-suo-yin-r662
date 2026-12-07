from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class JournalReceipt:
    seq_id: int
    tx_id: str
    action: str
    epoch_id: str
    previous_epoch: str
    generation: int
    config_hash: str
    reason_code: str
    prev_hash: str
    entry_hash: str
    payload: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JournalExportResult:
    target_path: str
    epoch_id: str
    config_hash: str
    entry_count: int
    chain_verified: bool
    bytes_written: int
    from_cache: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JournalCacheStatus:
    epoch_id: str = ""
    config_hash: str = ""
    valid: bool = False
    invalidation_count: int = 0
    last_invalidation_reason: str = ""
    cached_summary: dict[str, Any] = field(default_factory=dict)
