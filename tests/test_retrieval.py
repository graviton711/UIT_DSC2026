import numpy as np

from legal.indexing.dense import resolve_dense_config
from legal.indexing.sparse import LexicalRetriever
from legal.utils.io import write_atomic
from legal.utils.models import Document


def _tiny_lexical(cache_dir=None):
    documents = [
        Document(
            document_id="d1",
            title="T1",
            content=(
                "Điều 1. Mức lương tối thiểu vùng được quy định theo tháng.\n"
                "Điều 2. Mức phụ cấp độc hại tính theo phần trăm."
            ),
        ),
        Document(
            document_id="d2",
            title="T2",
            content=(
                "Điều 1. Quy định về thuế thu nhập cá nhân.\n"
                "Điều 2. Miễn thuế cho người thu nhập thấp."
            ),
        ),
    ]
    config = {
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "max_word_features": 100000,
        "max_char_features": 100000,
        "chunking": {"max_chars": 3500, "overlap_chars": 250},
    }
    return LexicalRetriever(config, cache_dir=cache_dir).fit(documents), documents


def test_score_chunks_returns_one_score_per_chunk(tmp_path):
    lexical, _ = _tiny_lexical(tmp_path)
    scores = lexical.score_chunks("mức lương tối thiểu")
    assert len(scores) == len(lexical.chunks)
    assert scores[lexical.chunk_document_indices == 0].max() > 0


def test_best_chunk_texts_picks_most_relevant_chunk(tmp_path):
    lexical, documents = _tiny_lexical(tmp_path)
    groups = lexical.best_chunk_texts("phụ cấp độc hại", documents, k=1)
    assert len(groups) == 2
    assert len(groups[0]) == 1
    assert "phụ cấp" in groups[0][0]


def test_best_chunk_texts_k_larger_than_chunk_count(tmp_path):
    lexical, documents = _tiny_lexical(tmp_path)
    groups = lexical.best_chunk_texts("thuế", documents[:1], k=5)
    assert len(groups[0]) == 2


def test_best_chunk_texts_rejects_non_positive_k(tmp_path):
    lexical, documents = _tiny_lexical(tmp_path)
    try:
        lexical.best_chunk_texts("thuế", documents[:1], k=0)
        assert False, "k=0 phải bị từ chối"
    except ValueError:
        pass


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


def test_score_all_tai_dung_chunk_scores(tmp_path):
    """Mine gọi score_chunk_channels 1 lần rồi truyền vào score_all —
    kết quả phải bit-identical với tính 2 lần (giữ SHA pairs)."""
    lexical, _ = _tiny_lexical(tmp_path)
    query = "mức lương tối thiểu vùng"
    chunk_word, chunk_char = lexical.score_chunk_channels(query)
    word, char, refs = lexical.score_all(query, chunk_scores=(chunk_word, chunk_char))
    word0, char0, refs0 = lexical.score_all(query)
    np.testing.assert_array_equal(word, word0)
    np.testing.assert_array_equal(char, char0)
    np.testing.assert_array_equal(refs, refs0)


def test_score_title_all_retrieves_exact_title_match(tmp_path):
    lexical, documents = _tiny_lexical(tmp_path)
    # Query exact title of doc 0
    title_0 = documents[0].title
    scores = lexical.score_title_all(title_0)
    assert len(scores) == len(documents)
    assert scores[0] == float(np.max(scores))
    assert scores[0] > 0.0

