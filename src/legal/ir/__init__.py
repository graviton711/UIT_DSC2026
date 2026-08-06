"""LegalIR (Task 1) business layer on top of legal.core."""

from .pipeline import (
    LegalIRPipeline,
    create_submission_files,
    evaluate_rankings,
    rankings_to_submission,
    validate_submission,
)

__all__ = [
    "LegalIRPipeline",
    "create_submission_files",
    "evaluate_rankings",
    "rankings_to_submission",
    "validate_submission",
]
