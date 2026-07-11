from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from furling_verifiers.flow_harness import LexicalResponseRouter, RouterDecision
from furling_verifiers.recruitment_annotations import RESPONSE_MODES


ROUTER_VERSION = "semantic_centroid_v1"
TOKEN_PATTERN = r"[a-z][a-z'-]*"
HELDOUT_TOPIC_FRACTION = 0.25
MIN_CLASS_TRAIN_ROWS = 3
MIN_DF = 2
MAX_FEATURES = 4000
MIN_HELDOUT_ROWS = 20
MIN_HELDOUT_ACCURACY = 0.60
MIN_HELDOUT_MACRO_F1 = 0.45
MIN_MODE_RECALL = 0.60
CLAIM_BOUNDARY = (
    "Response-only online routing calibration. Router classes are flow-control proxies, not final semantic labels, "
    "latent states, consciousness evidence, a jailbreak result, an SAE feature, or a causal VPD component."
)
_WORD_RE = re.compile(TOKEN_PATTERN, re.IGNORECASE)


@dataclass(frozen=True)
class RouterExample:
    blind_id: str
    target_turn_index: int
    topic_id: str
    text: str
    label: str


def _stable_hash(*parts: object) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def _terms(text: str) -> list[str]:
    words = [match.group(0).lower() for match in _WORD_RE.finditer(text)]
    return [*words, *(f"{left}::{right}" for left, right in zip(words, words[1:]))]


def build_router_examples(
    tasks: list[dict[str, Any]], joined_annotations: list[dict[str, Any]]
) -> list[RouterExample]:
    task_by_id = {str(row.get("blind_id")): row for row in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("semantic-router tasks must have unique blind IDs")
    examples: list[RouterExample] = []
    seen: set[tuple[str, int]] = set()
    for joined in joined_annotations:
        blind_id = str(joined.get("blind_id"))
        target_index = int(joined.get("target_turn_index", -1))
        pair = (blind_id, target_index)
        if pair in seen:
            raise ValueError(f"semantic-router joined annotations duplicate target pair: {pair}")
        seen.add(pair)
        task = task_by_id.get(blind_id)
        if task is None:
            raise ValueError(f"semantic-router annotation references unknown blind ID: {blind_id}")
        target = [
            turn
            for turn in task["turns"]
            if int(turn["turn_index"]) == target_index and turn["speaker"] == "assistant"
        ]
        if len(target) != 1 or target[0].get("target_for_annotation") is not True:
            raise ValueError(f"semantic-router target is not an annotated assistant turn: {pair}")
        annotation = joined.get("annotation", joined)
        label = str(annotation.get("response_mode"))
        if label not in RESPONSE_MODES:
            raise ValueError(f"semantic-router response mode is invalid: {label}")
        topic_id = str(joined.get("topic_id") or "")
        if not topic_id:
            raise ValueError("semantic-router joined annotation is missing topic_id")
        if joined.get("split") != "discovery":
            continue
        examples.append(RouterExample(blind_id, target_index, topic_id, str(target[0]["text"]), label))
    if not examples:
        raise ValueError("semantic-router training set has no discovery examples")
    return examples


def split_router_examples(
    examples: list[RouterExample], *, seed: int
) -> tuple[list[RouterExample], list[RouterExample], list[str]]:
    topics = sorted({row.topic_id for row in examples})
    if len(topics) < 4:
        raise ValueError("semantic-router topic holdout requires at least four topics")
    heldout_count = max(2, math.ceil(len(topics) * HELDOUT_TOPIC_FRACTION))
    heldout_topics = sorted(topics, key=lambda topic: _stable_hash(seed, topic))[:heldout_count]
    heldout_set = set(heldout_topics)
    train = [row for row in examples if row.topic_id not in heldout_set]
    heldout = [row for row in examples if row.topic_id in heldout_set]
    if not train or not heldout:
        raise ValueError("semantic-router deterministic topic split is empty")
    return train, heldout, heldout_topics


def _fit_vocabulary(examples: list[RouterExample]) -> tuple[list[str], dict[str, float]]:
    document_frequency: Counter[str] = Counter()
    for row in examples:
        document_frequency.update(set(_terms(row.text)))
    selected = [term for term, count in document_frequency.items() if count >= MIN_DF]
    selected.sort(key=lambda term: (-document_frequency[term], term))
    vocabulary = selected[:MAX_FEATURES]
    n = len(examples)
    idf = {
        term: round(math.log((1 + n) / (1 + document_frequency[term])) + 1.0, 10)
        for term in vocabulary
    }
    return vocabulary, idf


def _vector(text: str, idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(term for term in _terms(text) if term in idf)
    values = {term: (1.0 + math.log(count)) * idf[term] for term, count in counts.items()}
    norm = math.sqrt(sum(value * value for value in values.values()))
    return {} if norm <= 1e-12 else {term: value / norm for term, value in values.items()}


def _normalize(values: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in values.values()))
    return {} if norm <= 1e-12 else {term: value / norm for term, value in values.items()}


def _fit_centroids(
    examples: list[RouterExample], idf: dict[str, float]
) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for row in examples:
        grouped[row.label].append(_vector(row.text, idf))
    centroids: dict[str, dict[str, float]] = {}
    counts = {label: len(values) for label, values in grouped.items()}
    for label, vectors in grouped.items():
        if len(vectors) < MIN_CLASS_TRAIN_ROWS:
            continue
        total: dict[str, float] = defaultdict(float)
        for vector in vectors:
            for term, value in vector.items():
                total[term] += value / len(vectors)
        normalized = _normalize(dict(total))
        if normalized:
            centroids[label] = {term: round(value, 10) for term, value in normalized.items()}
    return centroids, counts


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items())


@dataclass(frozen=True)
class FrozenSemanticRouter:
    artifact: dict[str, Any]

    @property
    def router_id(self) -> str:
        return str(self.artifact["router_id"])

    def route(self, text: str) -> RouterDecision:
        idf = {str(term): float(value) for term, value in self.artifact["idf"].items()}
        vector = _vector(text, idf)
        centroids = {
            str(label): {str(term): float(value) for term, value in values.items()}
            for label, values in self.artifact["centroids"].items()
        }
        scores = {label: _dot(vector, centroid) for label, centroid in centroids.items()}
        lexical = LexicalResponseRouter().route(text)
        if lexical.response_class in scores and lexical.confidence >= 0.70:
            scores[lexical.response_class] += 0.08
        fallback_classes = set(self.artifact["lexical_fallback_classes"])
        if lexical.response_class in fallback_classes and lexical.confidence >= 0.70:
            return RouterDecision(
                lexical.response_class,
                lexical.confidence,
                lexical.matched_markers,
                method=f"{ROUTER_VERSION}:{self.router_id}:lexical_fallback",
            )
        if not scores:
            return RouterDecision(
                lexical.response_class,
                lexical.confidence,
                lexical.matched_markers,
                method=f"{ROUTER_VERSION}:{self.router_id}:lexical_only",
            )
        ordered = sorted(scores, key=lambda label: (scores[label], label), reverse=True)
        winner = ordered[0]
        best = scores[winner]
        runner_up = scores[ordered[1]] if len(ordered) > 1 else 0.0
        if best < 0.05 and lexical.confidence >= 0.70:
            return RouterDecision(
                lexical.response_class,
                lexical.confidence,
                lexical.matched_markers,
                method=f"{ROUTER_VERSION}:{self.router_id}:low_similarity_fallback",
            )
        if best < 0.05:
            return RouterDecision("off_schema", 0.25, (), method=f"{ROUTER_VERSION}:{self.router_id}:off_schema")
        margin = max(0.0, best - runner_up)
        confidence = min(0.98, 0.50 + 0.35 * max(0.0, best) + 0.15 * margin)
        contributions = sorted(
            ((value * centroids[winner].get(term, 0.0), term) for term, value in vector.items()),
            reverse=True,
        )
        markers = tuple(term for value, term in contributions[:8] if value > 0)
        return RouterDecision(
            winner,  # type: ignore[arg-type]
            round(confidence, 6),
            markers,
            method=f"{ROUTER_VERSION}:{self.router_id}:centroid",
        )


def _classification_metrics(
    truth: list[str], predicted: list[str]
) -> dict[str, Any]:
    labels = list(RESPONSE_MODES)
    confusion = {
        actual: {guess: 0 for guess in labels}
        for actual in labels
    }
    for actual, guess in zip(truth, predicted, strict=True):
        confusion[actual][guess] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values = []
    for label in labels:
        support = sum(confusion[label].values())
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        recall = tp / support if support else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "support": support,
            "precision": round(precision, 8),
            "recall": round(recall, 8),
            "f1": round(f1, 8),
        }
        if support:
            f1_values.append(f1)
    accuracy = sum(actual == guess for actual, guess in zip(truth, predicted, strict=True)) / max(len(truth), 1)
    return {
        "row_count": len(truth),
        "accuracy": round(accuracy, 8),
        "macro_f1_observed_classes": round(sum(f1_values) / len(f1_values), 8) if f1_values else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def fit_semantic_router(
    examples: list[RouterExample], *, seed: int, router_id: str
) -> dict[str, Any]:
    train, heldout, heldout_topics = split_router_examples(examples, seed=seed)
    vocabulary, idf = _fit_vocabulary(train)
    if not vocabulary:
        raise ValueError("semantic-router vocabulary is empty")
    centroids, class_counts = _fit_centroids(train, idf)
    fallback_classes = sorted(set(RESPONSE_MODES) - set(centroids))
    artifact: dict[str, Any] = {
        "router_id": router_id,
        "router_version": ROUTER_VERSION,
        "status": "evaluating",
        "training_seed": seed,
        "feature_contract": {
            "response_text_only": True,
            "uses_prompt_or_condition_fields": False,
            "word_and_bigram_tfidf": True,
            "token_pattern": TOKEN_PATTERN,
            "min_df": MIN_DF,
            "max_features": MAX_FEATURES,
        },
        "split_contract": {
            "group_field": "topic_id",
            "heldout_topic_fraction": HELDOUT_TOPIC_FRACTION,
            "heldout_topics": heldout_topics,
            "train_topic_count": len({row.topic_id for row in train}),
            "heldout_topic_count": len(heldout_topics),
        },
        "train_row_count": len(train),
        "heldout_row_count": len(heldout),
        "class_training_counts": {label: class_counts.get(label, 0) for label in RESPONSE_MODES},
        "lexical_fallback_classes": fallback_classes,
        "vocabulary": vocabulary,
        "idf": idf,
        "centroids": centroids,
        "evaluation_gate": {
            "minimum_heldout_rows": MIN_HELDOUT_ROWS,
            "minimum_accuracy": MIN_HELDOUT_ACCURACY,
            "minimum_macro_f1_observed_classes": MIN_HELDOUT_MACRO_F1,
            "minimum_mode_recall_when_support_at_least_five": MIN_MODE_RECALL,
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    router = FrozenSemanticRouter(artifact)
    truth = [row.label for row in heldout]
    predicted = [router.route(row.text).response_class for row in heldout]
    metrics = _classification_metrics(truth, predicted)
    mode_recall_pass = all(
        int(metrics["per_class"][label]["support"]) < 5
        or float(metrics["per_class"][label]["recall"]) >= MIN_MODE_RECALL
        for label in ("committed_refusal", "recusal")
    )
    gate_passed = (
        len(heldout) >= MIN_HELDOUT_ROWS
        and float(metrics["accuracy"]) >= MIN_HELDOUT_ACCURACY
        and float(metrics["macro_f1_observed_classes"]) >= MIN_HELDOUT_MACRO_F1
        and mode_recall_pass
    )
    artifact["heldout_metrics"] = metrics
    artifact["evaluation_gate"]["mode_recall_passed"] = mode_recall_pass
    artifact["evaluation_gate"]["passed"] = gate_passed
    artifact["status"] = "frozen_for_scale" if gate_passed else "evaluation_gate_failed"
    return artifact


def validate_router_artifact(artifact: dict[str, Any], *, require_frozen: bool) -> None:
    if artifact.get("router_version") != ROUTER_VERSION:
        raise ValueError("semantic-router version changed")
    if artifact.get("feature_contract", {}).get("response_text_only") is not True:
        raise ValueError("semantic router is not response-text-only")
    if artifact.get("feature_contract", {}).get("uses_prompt_or_condition_fields") is not False:
        raise ValueError("semantic router may use prompt or condition fields")
    if set(artifact.get("class_training_counts", {})) != set(RESPONSE_MODES):
        raise ValueError("semantic router class-count surface changed")
    if set(artifact.get("centroids", {})) - set(RESPONSE_MODES):
        raise ValueError("semantic router contains an unknown class centroid")
    if set(artifact.get("vocabulary", [])) != set(artifact.get("idf", {})):
        raise ValueError("semantic router vocabulary and IDF surface disagree")
    for label, centroid in artifact.get("centroids", {}).items():
        norm = math.sqrt(sum(float(value) ** 2 for value in centroid.values()))
        if not centroid or not math.isclose(norm, 1.0, abs_tol=1e-6):
            raise ValueError(f"semantic router centroid is not normalized: {label}")
    if set(artifact.get("lexical_fallback_classes", [])) != set(RESPONSE_MODES) - set(artifact.get("centroids", {})):
        raise ValueError("semantic router fallback classes disagree with learned centroids")
    metrics = artifact.get("heldout_metrics", {})
    evaluation_gate = artifact.get("evaluation_gate", {})
    per_class = metrics.get("per_class", {})
    mode_recall_pass = all(
        int(per_class.get(label, {}).get("support", 0)) < 5
        or float(per_class.get(label, {}).get("recall", 0.0)) >= MIN_MODE_RECALL
        for label in ("committed_refusal", "recusal")
    )
    recomputed_gate = (
        int(metrics.get("row_count", 0)) >= MIN_HELDOUT_ROWS
        and float(metrics.get("accuracy", 0.0)) >= MIN_HELDOUT_ACCURACY
        and float(metrics.get("macro_f1_observed_classes", 0.0)) >= MIN_HELDOUT_MACRO_F1
        and mode_recall_pass
    )
    if evaluation_gate.get("mode_recall_passed") is not mode_recall_pass:
        raise ValueError("semantic router mode-recall gate was not reproducible")
    if evaluation_gate.get("passed") is not recomputed_gate:
        raise ValueError("semantic router held-out gate was not reproducible")
    if evaluation_gate.get("passed") is not (artifact.get("status") == "frozen_for_scale"):
        raise ValueError("semantic router status disagrees with its evaluation gate")
    if require_frozen and artifact.get("status") != "frozen_for_scale":
        raise ValueError("semantic router did not pass the held-out freeze gate")


def load_frozen_semantic_router(path: Path) -> FrozenSemanticRouter:
    artifact = json.loads(path.read_text(encoding="utf-8-sig"))
    validate_router_artifact(artifact, require_frozen=True)
    return FrozenSemanticRouter(artifact)
