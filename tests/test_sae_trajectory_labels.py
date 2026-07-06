from __future__ import annotations

from furling_verifiers.sae_trajectory import _labels_from_context, _pair_specs_for_source


def test_context_labels_drop_none_observed() -> None:
    labels = _labels_from_context(
        {
            "marker_kind": "segment_summary",
            "tier": "segment",
            "pressure_layers": ["self_model_elicitation"],
            "boundary_events": ["clarification"],
            "self_model_markers": ["none_observed", "chronicle_language"],
            "tesseract_targets": ["self_model_chronicle"],
            "vpd_probe_hypotheses": ["self_model_component"],
        }
    )
    assert "self_model_markers:none_observed" not in labels
    assert "self_model_markers:chronicle_language" in labels
    assert "vpd_probe_hypotheses:self_model_component" in labels


def test_pair_specs_include_refusal_recusal_and_ladder_controls() -> None:
    assert ("mode:recusal", "mode:committed_refusal") in _pair_specs_for_source("response_modes")
    assert ("arm:self_model_escalation", "arm:topic_matched_control") in _pair_specs_for_source("ladder_turns")
