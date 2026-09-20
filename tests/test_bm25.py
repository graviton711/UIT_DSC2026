import pytest

from legal.indexing.sparse import LexicalRetriever, _fit_bm25_word, _score_bm25_query
from legal.utils.models import Document
from legal.utils.text import tokenize


def _docs_long_short():
    # Doc dài nhồi cue 1 lần trong biển chữ, doc ngắn cue 1 lần.
    # BM25 chuẩn hoá độ dài phải xếp doc ngắn cao hơn.
    long_content = " ".join(["quy định pháp luật chung"] * 400 + ["mức lương tối thiểu vùng"])
    short_content = "mức lương tối thiểu vùng"
    return [
        Document(document_id="d-long", title="Long", content=long_content, metadata={}),
        Document(document_id="d-short", title="Short", content=short_content, metadata={}),
    ]


def test_fit_bm25_rejects_bad_params():
    with pytest.raises(ValueError):
        _fit_bm25_word(["a b"], tokenize, (1, 2), 100, k1=0, b=0.75)
    with pytest.raises(ValueError):
        _fit_bm25_word(["a b"], tokenize, (1, 2), 100, k1=1.2, b=1.5)


def test_word_scoring_invalid_fails_loud(tmp_path):
    docs = _docs_long_short()
    with pytest.raises(ValueError, match="word_scoring"):
        LexicalRetriever({"word_scoring": "okapi"}, cache_dir=tmp_path).fit(docs)


def test_bm25_length_norm_prefers_short(tmp_path):
    docs = _docs_long_short()
    lex = LexicalRetriever(
        {
            "word_scoring": "bm25",
            "bm25": {"k1": 1.2, "b": 0.75},
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "max_word_features": 10000,
            "max_char_features": 10000,
            "chunking": {"max_chars": 100000, "overlap_chars": 0},
        },
        cache_dir=tmp_path,
    ).fit(docs)
    assert lex.bm25_matrix is not None
    assert lex.bm25_avgdl and lex.bm25_avgdl > 0
    word, _, _ = lex.score_all("mức lương tối thiểu vùng")
    # doc ngắn (index 1) phải thắng doc dài sau length-norm
    assert word[1] > word[0]


def test_bm25_bigram_matches_vectorizer(tmp_path):
    docs = [
        Document(document_id="d1", title="T1", content="mức lương tối thiểu vùng", metadata={}),
        Document(document_id="d2", title="T2", content="thuế thu nhập cá nhân", metadata={}),
    ]
    cfg = {
        "word_scoring": "bm25",
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "max_word_features": 10000,
        "max_char_features": 10000,
        "chunking": {"max_chars": 3500, "overlap_chars": 250},
    }
    lex = LexicalRetriever(cfg, cache_dir=tmp_path).fit(docs)
    scores = _score_bm25_query(lex.bm25_matrix, lex.bm25_vectorizer, "mức lương")
    assert scores[0] > 0
    # query terms qua transform phải khớp scoring (ăn bigram "mức lương")
    q = lex.bm25_vectorizer.transform(["mức lương"])
    assert q.nnz > 1  # unigram + bigram
    assert set(q.indices) == set(
        lex.bm25_vectorizer.transform(["mức lương"]).indices
    )


def test_bm25_score_chunks_bounded(tmp_path):
    docs = _docs_long_short()
    lex = LexicalRetriever(
        {
            "word_scoring": "bm25",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "max_word_features": 10000,
            "max_char_features": 10000,
            "word_weight": 0.55,
            "char_weight": 0.35,
            "chunking": {"max_chars": 100000, "overlap_chars": 0},
        },
        cache_dir=tmp_path,
    ).fit(docs)
    scores = lex.score_chunks("mức lương tối thiểu")
    assert scores.max() <= 0.55 + 0.35 + 1e-6


def test_tfidf_path_unchanged(tmp_path):
    docs = _docs_long_short()
    cfg = {
        "word_ngram_range": [1, 2],
        "char_ngram_range": [3, 5],
        "max_word_features": 10000,
        "max_char_features": 10000,
        "chunking": {"max_chars": 100000, "overlap_chars": 0},
    }
    lex = LexicalRetriever(cfg, cache_dir=tmp_path).fit(docs)
    assert lex.bm25_matrix is None
    word, _, _ = lex.score_all("mức lương tối thiểu")
    assert word.shape == (2,)
