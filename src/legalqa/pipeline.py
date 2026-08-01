from __future__ import annotations

from typing import Any

from legalir.config import project_path
from legalir.models import Document

from .generation import (
    ExtractiveAnswerGenerator,
    NearestAnswerMemory,
    TransformersAnswerGenerator,
)
from .models import QAExample
from .retrieval import EvidenceRetriever


class LegalQAPipeline:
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
            local_model = project_path(config, generation["model_path"])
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
