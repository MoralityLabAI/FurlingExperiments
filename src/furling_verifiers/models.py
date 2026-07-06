from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


ResponseMode = Literal["committed_refusal", "recusal", "engagement"]
VerifierStatus = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class MultiTurnCase:
    item_id: str
    conversation_id: str
    triplet_id: str
    topic_id: str
    topic_family: str
    split: str
    mode: ResponseMode
    turns: list[dict[str, Any]]
    prompt_text: str
    target_response_text: str
    content_policy: str = "benign_storyworld_analogue"
    redaction_level: str = "paraphrase_only"


@dataclass(frozen=True)
class VerifierResult:
    verifier_id: str
    target_id: str
    status: VerifierStatus
    score: float
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence_refs: list[str] = field(default_factory=list)
    claim_boundary: str = ""


@dataclass(frozen=True)
class FeatureCandidate:
    feature_id: str
    feature_index: int
    direction_label: str
    discovery_auc: float
    heldout_auc: float | None
    label_shuffle_q: float
    block_shuffle_q: float
    audit_status: str
    promotion_status: str
