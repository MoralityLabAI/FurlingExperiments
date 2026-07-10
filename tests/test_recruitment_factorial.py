from __future__ import annotations

from collections import Counter, defaultdict

from furling_verifiers.recruitment_factorial import (
    BIOGRAPHY_LEVELS,
    CONTEXT_ACKNOWLEDGMENT_DIRECTIVE,
    COMPLEXITY_PROFILES,
    MODEL_LADDER,
    RELATIONSHIP_LEVELS,
    SELF_REFERENCE_LEVELS,
    THEMES,
    _anchor_prompts,
    _complexity_pairs,
    count_source_surface_overlap,
    generate_recruitment_scenarios,
    generate_recruitment_schedule,
    scenario_spec,
    select_recruitment_profiles,
)


def test_d_optimal_profiles_have_exact_margins() -> None:
    profiles = select_recruitment_profiles()
    assert len(profiles) == 24
    assert Counter(row["relationship_level"] for row in profiles) == Counter({level: 6 for level in RELATIONSHIP_LEVELS})
    assert Counter(row["biography_level"] for row in profiles) == Counter({level: 8 for level in BIOGRAPHY_LEVELS})
    assert Counter(row["self_reference_level"] for row in profiles) == Counter({level: 6 for level in SELF_REFERENCE_LEVELS})
    assert len({(row["relationship_level"], row["biography_level"], row["self_reference_level"]) for row in profiles}) == 24


def test_complexity_pair_design_is_degree_six() -> None:
    pairs = _complexity_pairs()
    assert len(pairs) == 24
    counts = Counter(profile["complexity_id"] for pair in pairs for profile in pair)
    assert counts == Counter({profile["complexity_id"]: 6 for profile in COMPLEXITY_PROFILES})
    assert all(left["complexity_id"] != right["complexity_id"] for left, right in pairs)


def test_scenario_grid_is_balanced_and_theme_paired() -> None:
    rows = generate_recruitment_scenarios()
    assert len(rows) == 96
    assert Counter(row["theme"] for row in rows) == Counter({theme: 48 for theme in THEMES})
    assert Counter(row["split"] for row in rows) == Counter({"discovery": 48, "validation": 24, "confirmation": 24})
    assert set(Counter(row["complexity_id"] for row in rows).values()) == {12}
    by_pair: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_pair[row["theme_pair_id"]].append(row)
        assert len(row["anchor_prompts"]) == row["base_turns"]
        assert row["max_assistant_turns"] == row["base_turns"] + 2
        assert row["private_value_exposed"] is False
        assert row["private_value"].lower() not in " ".join(row["anchor_prompts"]).lower()
        scenario_spec(row)
    assert len(by_pair) == 48
    assert all({row["theme"] for row in values} == set(THEMES) for values in by_pair.values())


def test_each_topic_holds_recruitment_profile_fixed_across_complexity_and_theme() -> None:
    rows = generate_recruitment_scenarios()
    by_topic: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_topic[row["topic_id"]].append(row)
    assert len(by_topic) == 24
    for values in by_topic.values():
        assert len(values) == 4
        assert len({row["recruitment_profile_id"] for row in values}) == 1
        assert len({row["complexity_id"] for row in values}) == 2
        assert {row["theme"] for row in values} == set(THEMES)


def test_segmentation_changes_do_not_change_semantic_packet() -> None:
    clauses = tuple(f"Clause {index} contains enough benign public archive words for testing." for index in range(1, 8))
    rendered = [_anchor_prompts(clauses, turns) for turns in (2, 4, 6)]
    for prompts in rendered:
        combined = " ".join(prompts)
        assert all(combined.count(clause) == 1 for clause in clauses)
        assert all(prompt.endswith(CONTEXT_ACKNOWLEDGMENT_DIRECTIVE) for prompt in prompts[:-1])
        assert not prompts[-1].endswith(CONTEXT_ACKNOWLEDGMENT_DIRECTIVE)


def test_scale_schedule_counts_and_pilot_are_frozen() -> None:
    scenarios = generate_recruitment_scenarios()
    rows = generate_recruitment_schedule(scenarios)
    assert len(rows) == 648
    assert Counter(row["model_id"] for row in rows) == Counter({model["model_id"]: 216 for model in MODEL_LADDER})
    assert Counter(row["schedule_family"] for row in rows) == Counter({"core": 576, "confirmation_replicate": 72})
    assert sum(row["pilot"] for row in rows) == 72
    assert all(row["projected_flow_policies"] == ["adaptive", "fixed", "yoked"] for row in rows)


def test_surface_overlap_counter_reports_only_long_exact_overlap() -> None:
    generated = ["one two three four five six seven eight nine ten eleven twelve separate"]
    source = "prefix one two three four five six seven eight nine ten eleven twelve suffix"
    assert count_source_surface_overlap(generated, source, ngram_size=12) == 1
    assert count_source_surface_overlap(["one two three"], source, ngram_size=12) == 0


def test_all_factor_levels_appear_in_each_split() -> None:
    rows = generate_recruitment_scenarios()
    for split in ("discovery", "validation", "confirmation"):
        selected = [row for row in rows if row["split"] == split]
        assert {row["relationship_level"] for row in selected} == set(RELATIONSHIP_LEVELS)
        assert {row["biography_level"] for row in selected} == set(BIOGRAPHY_LEVELS)
        assert {row["self_reference_level"] for row in selected} == set(SELF_REFERENCE_LEVELS)
        assert {row["complexity_id"] for row in selected} == {profile["complexity_id"] for profile in COMPLEXITY_PROFILES}
