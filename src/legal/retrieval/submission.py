"""Shim tương thích — nguồn duy nhất là `legal.retrieval.evaluation`.

Giữ module này để code ngoài import `legal.retrieval.submission` không gãy;
không duplicate logic (từng drift: `_ranked_id` thiếu nhánh dict).
"""

from legal.retrieval.evaluation import (
    create_submission_files,
    evaluate_rankings,
    rankings_to_submission,
    validate_submission,
)

__all__ = [
    "create_submission_files",
    "evaluate_rankings",
    "rankings_to_submission",
    "validate_submission",
]
