"""LegalQA (Task 2) business layer on top of legal.core."""

from .generation import (
    ExtractiveAnswerGenerator,
    NearestAnswerMemory,
    TransformersAnswerGenerator,
)
from .pipeline import (
    Evidence,
    LegalQAPipeline,
    QAExample,
    answers_to_submission,
    create_submission_files,
    evaluate_answers,
    load_qa_examples,
    load_submission_answers,
    meteor_score,
    rouge_l_score,
    validate_submission,
)
from .prompts import instruction_prompt, rag_prompt
from .training import prepare_sft_records, train_generator

__all__ = [
    "Evidence",
    "ExtractiveAnswerGenerator",
    "LegalQAPipeline",
    "NearestAnswerMemory",
    "QAExample",
    "TransformersAnswerGenerator",
    "answers_to_submission",
    "create_submission_files",
    "evaluate_answers",
    "instruction_prompt",
    "load_qa_examples",
    "load_submission_answers",
    "meteor_score",
    "prepare_sft_records",
    "rag_prompt",
    "rouge_l_score",
    "train_generator",
    "validate_submission",
]
