from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from legal.chunking.passage import best_passage
from legal.retrieval.ranking import HybridRanker
from legal.retrieval.rerank import build_reranker
from legal.utils.config import project_path
from legal.utils.data import flatten_text, read_records
from legal.utils.models import Document, RankedDocument
from legal.utils.text import tokenize

from .answer import ExtractiveAnswerGenerator, NearestAnswerMemory, TransformersAnswerGenerator


@dataclass(frozen=True)
class QAExample:
    question_id: str
    question: str
    answer: str | None = None


@dataclass(frozen=True)
class Evidence:
    document_id: str
    title: str
    passage: str
    score: float


QUESTION_ID_KEYS = ("id", "question_id", "query_id", "qid")
QUESTION_TEXT_KEYS = ("question", "query", "text", "content", "cau_hoi")
ANSWER_KEYS = ("answer", "reference_answer", "target", "response", "tra_loi")


def _first(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


def load_qa_examples(path: str | Path, require_answers: bool = False) -> list[QAExample]:
    records = read_records(path)
    examples: list[QAExample] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Question thứ {index} không phải object JSON")
        question_id = _first(record, QUESTION_ID_KEYS)
        question = _first(record, QUESTION_TEXT_KEYS)
        if question_id is None or question is None:
            raise ValueError(f"Thiếu id/question ở phần tử {index}; keys={list(record)}")
        question_id = str(question_id)
        if question_id in seen:
            raise ValueError(f"Trùng question_id: {question_id}")
        seen.add(question_id)
        answer = _first(record, ANSWER_KEYS)
        if answer is not None and not isinstance(answer, str):
            raise TypeError(f"Answer của {question_id} phải là string")
        if require_answers and (answer is None or not answer.strip()):
            raise ValueError(f"Question {question_id} không có answer tham chiếu")
        examples.append(
            QAExample(
                question_id=question_id,
                question=flatten_text(question),
                answer=answer.strip() if isinstance(answer, str) else None,
            )
        )
    if not examples:
        raise ValueError(f"Không có câu hỏi trong dữ liệu: {path}")
    return examples


class EvidenceRetriever:
    """Rank documents with the shared HybridRanker, then select the best passage."""

    def __init__(self, config: dict[str, Any], documents: list[Document]):
        self.documents = documents
        self.by_id = {document.document_id: document for document in documents}
        self.ranker = HybridRanker(
            config,
            documents,
            cache_dir=project_path(config, "artifacts/dense_cache"),
            reranker=build_reranker(config.get("reranker"), project_path(config, ".")),
        )

    def rank(self, query: str) -> list[RankedDocument]:
        return self.ranker.rank(query)

    def retrieve(
        self,
        query: str,
        top_documents: int = 3,
        max_passage_chars: int = 3500,
    ) -> list[Evidence]:
        ranked = self.rank(query)[: max(1, top_documents)]
        return [
            Evidence(
                document_id=row.document_id,
                title=self.by_id[row.document_id].title,
                passage=best_passage(
                    query, self.by_id[row.document_id], max_chars=max_passage_chars
                ),
                score=row.score,
            )
            for row in ranked
        ]


class QAPipeline:
    def __init__(
        self,
        config: dict[str, Any],
        documents: list[Document],
        memory_examples: list[QAExample] | None = None,
    ):
        self.config = config
        self.retriever = EvidenceRetriever(config, documents)
        generation = dict(config.get("generation", {}))
        if generation.get("model_path"):
            local_model = Path(config["project_root"]) / generation["model_path"]
            if local_model.exists():
                generation["model_path"] = str(local_model)
        self.top_documents = int(generation.get("top_documents", 3))
        self.max_passage_chars = int(generation.get("max_passage_chars", 3500))
        memory_config = config.get("memory", {})
        self.memory = None
        if memory_config.get("enabled", False):
            self.memory = NearestAnswerMemory(
                memory_examples or [], threshold=float(memory_config.get("threshold", 0.94))
            )
        generator_type = generation.get("type", "extractive")
        if generator_type == "extractive":
            self.generator = ExtractiveAnswerGenerator(generation)
        elif generator_type == "transformer":
            self.generator = TransformersAnswerGenerator(generation)
        else:
            raise ValueError(f"generation.type không hỗ trợ: {generator_type}")

    def answer(self, question: str) -> str:
        if self.memory is not None:
            memorized, _ = self.memory.lookup(question)
            if memorized:
                return memorized
        evidence = self.retriever.retrieve(
            question,
            top_documents=self.top_documents,
            max_passage_chars=self.max_passage_chars,
        )
        answer = self.generator.generate(question, evidence).strip()
        if not answer:
            raise RuntimeError("Generator trả về câu trả lời rỗng")
        return answer

    def predict(self, examples: list[QAExample]) -> dict[str, str]:
        return {example.question_id: self.answer(example.question) for example in examples}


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
