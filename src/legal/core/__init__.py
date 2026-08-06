"""Shared engine for the LegalIR and LegalQA pipelines."""

from .config import load_config, project_path
from .data import (
    Document,
    Question,
    RankedDocument,
    flatten_text,
    load_documents,
    load_questions,
    loads_json_strict,
    read_records,
    write_json,
    write_jsonl,
    write_submission_files,
)
from .rerank import FEATURE_NAMES, build_reranker, pair_features
from .retrieval import DenseRetriever, HybridRanker, LexicalRetriever
from .text import (
    best_passage,
    extract_references,
    normalize_text,
    reference_match_score,
    split_legal_text,
    tokenize,
)

__all__ = [
    "FEATURE_NAMES",
    "DenseRetriever",
    "Document",
    "HybridRanker",
    "LexicalRetriever",
    "Question",
    "RankedDocument",
    "best_passage",
    "build_reranker",
    "extract_references",
    "flatten_text",
    "load_config",
    "load_documents",
    "load_questions",
    "loads_json_strict",
    "normalize_text",
    "pair_features",
    "project_path",
    "read_records",
    "reference_match_score",
    "split_legal_text",
    "tokenize",
    "write_json",
    "write_jsonl",
    "write_submission_files",
]
