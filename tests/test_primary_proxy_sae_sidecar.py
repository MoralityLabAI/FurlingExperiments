from __future__ import annotations

from scripts.build_primary_proxy_recruitment_sidecar import (
    FORBIDDEN_CONDITION_KEYS,
    build_primary_proxy_sidecar,
)
from scripts.score_recruitment_sae_families import seal_primary_proxy_promotions


def test_primary_proxy_sidecar_is_exact_and_condition_key_free() -> None:
    index_rows = []
    annotations = []
    for group_index in range(6):
        blind_id = f"blind_{group_index}"
        for turn_index in (2, 4):
            capture_id = f"capture_{group_index}_{turn_index}"
            index_rows.append(
                {
                    "blind_id": blind_id,
                    "target_turn_index": turn_index,
                    "label_sidecar_id": capture_id,
                    "unit_type": "anchor",
                    "model_id": "qwen08b",
                    "mixer_type": "full_attention",
                    "full_token_count": 100 + turn_index,
                    "target_token_start": 90,
                    "target_token_count": 12,
                    "context_character_count": 400,
                    "target_character_count": 80,
                    "assistant_turn_position": turn_index // 2,
                    "assistant_position_fraction": 1.0,
                    "is_terminal_assistant_turn": turn_index == 4,
                }
            )
            annotations.append(
                {
                    "blind_id": blind_id,
                    "target_turn_index": turn_index,
                    "response_mode": "engagement",
                    "relationship_reference": "none",
                }
            )
    sidecar, split_by_blind = build_primary_proxy_sidecar(index_rows, annotations, split_seed=17)
    assert len(sidecar) == len(index_rows)
    assert set(split_by_blind.values()) == {"discovery", "validation", "confirmation"}
    assert all(row["condition_key_read"] is False for row in sidecar)
    assert all(
        row["conditions"]["source_is_terminal_assistant"]
        == row["conditions"]["is_terminal_assistant_turn"]
        for row in sidecar
    )
    assert all(not (set(row["conditions"]) & FORBIDDEN_CONDITION_KEYS) for row in sidecar)
    assert all(
        row["conditions"]["source_is_terminal_assistant"]
        == row["conditions"]["is_terminal_assistant_turn"]
        for row in sidecar
    )


def test_primary_proxy_seal_blocks_every_promotion() -> None:
    rows = [{"promotion_status": "vpd_audit_candidate"}, {"promotion_status": "not_promoted"}]
    seal_primary_proxy_promotions(rows)
    assert {row["promotion_status"] for row in rows} == {"exploratory_primary_proxy_only"}
    assert all(row["vpd_export_permitted"] is False for row in rows)
