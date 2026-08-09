import numpy as np

from legal.indexing.dense import resolve_dense_config
from legal.retrieval.rerank import qwen_reranker_prompt
from legal.utils.io import write_atomic


def test_resolve_dense_config_empty():
    assert resolve_dense_config({}) == {}


def test_resolve_dense_config_inherits_chunking():
    config = {
        "retrieval": {
            "chunking": {"max_chars": 3500, "overlap_chars": 250},
            "dense": {"enabled": True, "model": "Qwen/Qwen3-Embedding-0.6B"},
        }
    }
    dense = resolve_dense_config(config)
    assert dense["chunking"] == {"max_chars": 3500, "overlap_chars": 250}
    assert dense["enabled"] is True
    assert dense["model"] == "Qwen/Qwen3-Embedding-0.6B"


def test_resolve_dense_config_keeps_own_chunking():
    config = {
        "retrieval": {
            "chunking": {"max_chars": 3500},
            "dense": {"enabled": True, "chunking": {"max_chars": 1000}},
        }
    }
    dense = resolve_dense_config(config)
    assert dense["chunking"] == {"max_chars": 1000}


def test_resolve_dense_config_does_not_mutate_input():
    config = {
        "retrieval": {
            "chunking": {"max_chars": 3500},
            "dense": {"enabled": True},
        }
    }
    resolve_dense_config(config)
    assert config["retrieval"]["dense"] == {"enabled": True}


def test_write_atomic_npz_roundtrip(tmp_path):
    target = tmp_path / "cache.npz"
    payload = np.zeros((5, 768), dtype=np.float32)

    def _save(path):
        with open(path, "wb") as handle:
            np.savez_compressed(handle, embeddings=payload)

    write_atomic(target, _save)
    loaded = np.load(target)
    assert loaded["embeddings"].shape == (5, 768)
    assert loaded["embeddings"].dtype == np.float32
    assert not list(tmp_path.glob("*.tmp*"))


def test_qwen_reranker_prompt_contains_the_three_relevance_fields():
    prompt = qwen_reranker_prompt("instruction", "question", "passage")
    assert prompt == "<Instruct>: instruction\n<Query>: question\n<Document>: passage"
