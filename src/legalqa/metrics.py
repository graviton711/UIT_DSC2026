from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np

from legalir.text import tokenize

from .models import QAExample


def _align_exact(reference: list[str], prediction: list[str]) -> list[tuple[int, int]]:
    """Align exact tokens, preferring continuation of the previous chunk."""

    positions: dict[str, list[int]] = defaultdict(list)
    for reference_index, token in enumerate(reference):
        positions[token].append(reference_index)
    used: set[int] = set()
    matches: list[tuple[int, int]] = []
    previous_reference = -2
    for prediction_index, token in enumerate(prediction):
        available = [index for index in positions.get(token, []) if index not in used]
        if not available:
            continue
        continued = previous_reference + 1
        reference_index = continued if continued in available else available[0]
        used.add(reference_index)
        matches.append((prediction_index, reference_index))
        previous_reference = reference_index
    return matches


def meteor_score(reference: str, prediction: str) -> float:
    """Offline exact-token METEOR approximation for Vietnamese.

    It follows the standard METEOR precision/recall harmonic mean and chunk
    penalty.  The organizer has not published its tokenizer/stemmer, so this
    intentionally avoids English WordNet and uses deterministic Vietnamese-
    aware tokenization.
    """

    reference_tokens = tokenize(reference)
    prediction_tokens = tokenize(prediction)
    if not reference_tokens or not prediction_tokens:
        return 0.0
    matches = _align_exact(reference_tokens, prediction_tokens)
    matched = len(matches)
    if not matched:
        return 0.0
    precision = matched / len(prediction_tokens)
    recall = matched / len(reference_tokens)
    f_mean = (10.0 * precision * recall) / (recall + 9.0 * precision)
    chunks = 1
    for previous, current in pairwise(matches):
        if current[0] != previous[0] + 1 or current[1] != previous[1] + 1:
            chunks += 1
    penalty = 0.5 * (chunks / matched) ** 3
    return float(f_mean * (1.0 - penalty))


def _lcs_length(left: list[str], right: list[str]) -> int:
    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def rouge_l_score(reference: str, prediction: str) -> float:
    reference_tokens = tokenize(reference)
    prediction_tokens = tokenize(prediction)
    if not reference_tokens or not prediction_tokens:
        return 0.0
    lcs = _lcs_length(reference_tokens, prediction_tokens)
    precision = lcs / len(prediction_tokens)
    recall = lcs / len(reference_tokens)
    return float(2.0 * precision * recall / (precision + recall)) if lcs else 0.0


def evaluate_answers(
    examples: Sequence[QAExample], predictions: Mapping[str, str]
) -> dict[str, float]:
    expected_ids = {example.question_id for example in examples}
    if set(predictions) != expected_ids:
        missing = expected_ids - set(predictions)
        extra = set(predictions) - expected_ids
        raise ValueError(f"Sai tập question_id; thiếu={sorted(missing)}, thừa={sorted(extra)}")
    meteor: list[float] = []
    rouge_l: list[float] = []
    for example in examples:
        if example.answer is None:
            raise ValueError(f"Question {example.question_id} không có answer tham chiếu")
        prediction = predictions[example.question_id]
        meteor.append(meteor_score(example.answer, prediction))
        rouge_l.append(rouge_l_score(example.answer, prediction))
    return {
        "meteor": float(np.mean(meteor)) if meteor else 0.0,
        "rouge_l": float(np.mean(rouge_l)) if rouge_l else 0.0,
        "questions": float(len(examples)),
    }
