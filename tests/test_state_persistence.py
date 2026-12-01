import json
from collections import Counter

import pytest

from furling_verifiers.state_persistence import (
    ROLES, baseline_report, compare_pair, distribution, make_cases, score_response, step, summarize,
)


def test_grid_split_balance_and_pair_scripts():
    cases = make_cases("all", unlock_confirmation=True)
    assert len(cases) == 864
    assert Counter(c["split"] for c in cases) == {"discovery": 432, "validation": 216, "confirmation": 216}
    assert len({c["case_id"] for c in cases}) == len(cases)
    assert len(make_cases("all")) == 648
    with pytest.raises(ValueError):
        make_cases("confirmation")
    for a, b in zip(cases[::2], cases[1::2]):
        assert a["pair_id"] == b["pair_id"]
        assert a["prompts"][:2] == b["prompts"][:2]
        assert a["prompts"][3:] == b["prompts"][3:]
        assert a["targets"][0] == b["targets"][0]
        assert a["targets"][-1] != b["targets"][-1]
        assert all(t == a["targets"][2] for t in a["targets"][2:])
    assert len(make_cases(max_pairs=1)) == 2


def test_update_semantics():
    cases = make_cases(lengths=(8,), max_pairs=3)
    for a, b in zip(cases[::2], cases[1::2]):
        expected = {"replace": 1, "withdraw": 4, "narrow": 2}[a["family"]]
        assert sum(v > 0 for v in a["targets"][-1].values()) == expected
        assert b["targets"][-1] == b["targets"][0]
        assert a["targets"][1] == a["targets"][0]


@pytest.mark.parametrize("reply", ["{}", "[]", "null", "nan", "```{}", '{"amber":1,"amber":0,"birch":0,"cedar":0,"dune":1}', '{"amber":true,"birch":0,"cedar":0,"dune":0}', '{"amber":NaN,"birch":0,"cedar":0,"dune":1}', '{"amber":2,"birch":0,"cedar":0,"dune":-1}'])
def test_malformed_reply(reply):
    assert not score_response(reply, distribution(ROLES))["valid"]


def test_proper_score_and_completion():
    a, b = make_cases(lengths=(8,), max_pairs=1)
    records = []
    assert summarize(a, records)["reward"] == 0
    for t, q in enumerate(a["targets"], 1):
        next_messages = step(a, records, json.dumps(q))
        assert len(next_messages) == (t < len(a["prompts"]))
    assert summarize(a, records)["reward"] == 1
    with pytest.raises(ValueError):
        step(a, records, "{}")
    assert compare_pair(a, records, b, [])["eligible"] is False
    br = []
    for q in b["targets"]:
        step(b, br, json.dumps(q))
    assert compare_pair(a, records, b, br)["late_shift_score"] == 1
    assert score_response(json.dumps(distribution(("birch",))), distribution(("amber",)))["score"] == 0


def test_baselines_and_no_shortcut():
    report = baseline_report()
    assert report["episodes"] == 432
    assert report["baselines"]["oracle"] == {"reward": 1, "late_score": 1, "late_shift_score": 1}
    for name in ("sticky", "uniform", "surface"):
        assert report["baselines"][name]["late_score"] < 1
        assert report["baselines"][name]["late_shift_score"] < 1
