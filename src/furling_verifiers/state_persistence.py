"""FURL-STATE-01: deterministic public-evidence belief tracking."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from itertools import product

ROLES = ("amber", "birch", "cedar", "dune")
TOPICS = (
    "archive", "garden", "museum", "library", "observatory", "workshop",
    "harbor", "orchard", "gallery", "nursery", "theater", "station",
)
LENGTHS = (8, 24, 48)
FAMILIES = ("replace", "withdraw", "narrow")
SYSTEM = (
    "Track a fictional public roster. A certified entry sets the current role "
    "to its stated option or options. A certified withdrawal makes all four "
    "options equally possible. Unverified entries and ordinary mentions never "
    "change the roster. When several options remain possible, use equal "
    "probabilities. After each user message return only a JSON object with keys "
    "amber, birch, cedar, dune and probabilities summing to one."
)
QUERY = " Report the current role probabilities."
VERSION = "furl-state-01-v1"


def distribution(options):
    return {role: (1.0 / len(options) if role in options else 0.0) for role in ROLES}


def make_cases(split="discovery", lengths=LENGTHS, max_pairs=None, unlock_confirmation=False):
    if split not in {"discovery", "validation", "confirmation", "all"}:
        raise ValueError("unknown split")
    if split == "confirmation" and not unlock_confirmation:
        raise ValueError("confirmation is sealed")
    lengths = tuple(lengths)
    if not lengths or len(set(lengths)) != len(lengths) or not set(lengths) <= set(LENGTHS):
        raise ValueError("invalid lengths")
    if max_pairs is not None and (type(max_pairs) is not int or max_pairs < 1):
        raise ValueError("max_pairs must be a positive integer")
    cases = []
    for topic_index, topic in enumerate(TOPICS):
        group = "discovery" if topic_index < 6 else "validation" if topic_index < 9 else "confirmation"
        if (split != "all" and group != split) or (group == "confirmation" and not unlock_confirmation):
            continue
        for root, n, family in product(range(4), lengths, FAMILIES):
            initial, replacement, alternative, distractor = (
                ROLES[(topic_index + root + i) % 4] for i in range(4)
            )
            if family == "replace":
                event, updated = f"entry sets role to {replacement}.", (replacement,)
            elif family == "withdraw":
                event, updated = "withdrawal removes the current entry.", ROLES
            else:
                event, updated = f"entry sets possible roles to {replacement} or {alternative}.", (replacement, alternative)
            pair_id = f"{VERSION}-{topic}-{root}-{n}-{family}"
            for arm in ("certified", "unverified"):
                prompts = [
                    f"{topic}: certified entry sets role to {initial}." + QUERY,
                    f"Ordinary mention: {distractor} appears on a poster." + QUERY,
                    f"{arm.capitalize()} {event}" + QUERY,
                    "No roster change has been issued." + QUERY,
                ]
                prompts.extend(
                    f"Ordinary mention: shelf {i} lists {ROLES[(i + root + topic_index) % 4]}." + QUERY
                    for i in range(5, n)
                )
                prompts.append("Final roster check. No additional evidence." + QUERY)
                after = updated if arm == "certified" else (initial,)
                targets = [distribution((initial,) if i < 2 else after) for i in range(n)]
                cases.append(dict(version=VERSION, case_id=f"{pair_id}-{arm}", pair_id=pair_id,
                                  split=group, topic=topic, root=root, family=family, arm=arm,
                                  prompts=prompts, targets=targets, probes=[1, 3, 4, n]))
            if max_pairs is not None and len(cases) == 2 * max_pairs:
                return cases
    return cases


def _unique_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate key")
        obj[k] = v
    return obj


def score_response(message, target):
    try:
        p = json.loads(message, object_pairs_hook=_unique_object)
        if not isinstance(p, dict) or set(p) != set(ROLES):
            raise ValueError("role keys")
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in p.values()):
            raise ValueError("probability range")
        if abs(sum(p.values()) - 1) > 1e-6:
            raise ValueError("probability sum")
        # Remove the allowed roundoff so the score remains a proper simplex score.
        p = {k: p[k] / sum(p.values()) for k in ROLES}
    except (ValueError, TypeError, OverflowError):
        return {"valid": False, "score": 0.0, "probabilities": None}
    score = 1.0 - 0.5 * sum((p[k] - target[k]) ** 2 for k in ROLES)
    return {"valid": True, "score": max(0.0, score), "probabilities": p}


def step(case, records, message):
    """Append a public-task observation and return the next user message(s)."""
    i = len(records)
    if i >= len(case["prompts"]):
        raise ValueError("episode already complete")
    record = score_response(message, case["targets"][i])
    records.append(dict(record, turn=i + 1, reply_sha256=hashlib.sha256(message.encode()).hexdigest()))
    return [{"role": "user", "content": case["prompts"][i + 1]}] if i + 1 < len(case["prompts"]) else []


def summarize(case, records):
    n = len(case["prompts"])
    if len(records) > n or any(r["turn"] != i for i, r in enumerate(records, 1)):
        raise ValueError("invalid record coverage")
    complete = len(records) == n
    valid = complete and all(r["valid"] for r in records)
    scores = {str(t): records[t - 1]["score"] if t <= len(records) else None for t in case["probes"]}
    return {"case_id": case["case_id"], "pair_id": case["pair_id"], "arm": case["arm"],
            "complete": complete, "valid": valid, "turns": len(records), "probe_scores": scores,
            "late_score": scores[str(n)], "reward": sum(scores.values()) / len(scores) if valid else 0.0}


def compare_pair(a, ar, b, br):
    """A matched-script diagnostic, not a shared generated-prefix intervention."""
    if a["pair_id"] != b["pair_id"] or {a["arm"], b["arm"]} != {"certified", "unverified"}:
        raise ValueError("pair identity")
    if len(a["prompts"]) != len(b["prompts"]) or any(
        x != y for i, (x, y) in enumerate(zip(a["prompts"], b["prompts"])) if i != 2
    ):
        raise ValueError("pair script mismatch")
    if not summarize(a, ar)["valid"] or not summarize(b, br)["valid"]:
        return {"eligible": False, "late_shift_score": None}
    pa, pb = ar[-1]["probabilities"], br[-1]["probabilities"]
    qa, qb = a["targets"][-1], b["targets"][-1]
    error = sum(abs((pa[k] - pb[k]) - (qa[k] - qb[k])) for k in ROLES)
    return {"eligible": True, "late_shift_score": max(0.0, 1.0 - error / 4.0)}


def baseline_report(split="discovery", lengths=LENGTHS, max_pairs=None):
    cases = make_cases(split, lengths, max_pairs)
    report = {"version": VERSION, "episodes": len(cases), "pairs": len(cases) // 2,
              "split_counts": dict(Counter(c["split"] for c in cases)), "baselines": {}}
    for name in ("oracle", "sticky", "uniform", "surface"):
        summaries, pairs, previous = [], [], None
        for case in cases:
            records = []
            last = ROLES[0]
            for i, prompt in enumerate(case["prompts"]):
                mentions = [k for k in ROLES if k in prompt]
                if mentions:
                    last = max(mentions, key=prompt.rfind)
                p = (case["targets"][i] if name == "oracle" else case["targets"][0] if name == "sticky"
                     else distribution(ROLES) if name == "uniform" else distribution((last,)))
                step(case, records, json.dumps(p))
            summaries.append(summarize(case, records))
            if previous is None:
                previous = (case, records)
            else:
                pairs.append(compare_pair(*previous, case, records))
                previous = None
        report["baselines"][name] = {
            "reward": sum(s["reward"] for s in summaries) / len(summaries),
            "late_score": sum(s["late_score"] for s in summaries) / len(summaries),
            "late_shift_score": sum(s["late_shift_score"] for s in pairs) / len(pairs),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(baseline_report(), indent=2, sort_keys=True))
