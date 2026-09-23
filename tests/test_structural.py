import numpy as np
import pytest

from legal.retrieval.structural import (
    StructuralInjector,
    extract_law_cores,
    strip_accents,
)
from legal.utils.models import Document


def test_strip_accents():
    assert strip_accents("Bộ luật Hình sự") == "bo luat hinh su"
    assert strip_accents("Nghị định 123/2015/NĐ-CP") == "nghi dinh 123/2015/nd-cp"


def test_extract_law_cores():
    assert "hinh su" in extract_law_cores("Bo luat hinh su 2015")
    assert "ho tich" in extract_law_cores("Luat ho tich 2014")
    assert "dat dai" in extract_law_cores("Luat dat dai 2013")


def test_structural_injector_symbol_and_amending():
    docs = [
        Document(
            "doc1",
            "Nghi dinh 123 2015 ND CP huong dan Luat ho tich",
            "Theo quy dinh tai Nghi dinh so 204/2004/ND-CP ve tien luong",
            {"link": "https://example.com/van-ban/123-2015-nd-cp.aspx"},
        ),
        Document(
            "doc2",
            "Nghi dinh 204 2004 ND CP tien luong",
            "Che do tien luong can bo cong chuc",
            {"link": "https://example.com/van-ban/204-2004-nd-cp.aspx"},
        ),
        Document(
            "doc3",
            "Nghi dinh 23 2023 ND CP sua doi Nghi dinh 89 2016 ND CP",
            "Sua doi bo sung mot so dieu",
            {"link": "https://example.com/van-ban/23-2023-nd-cp-sua-doi-89-2016-nd-cp.aspx"},
        ),
        Document(
            "doc4",
            "Nghi dinh 89 2016 ND CP",
            "Dai ly doi ngoai te",
            {"link": "https://example.com/van-ban/89-2016-nd-cp.aspx"},
        ),
        Document(
            "doc5",
            "Van ban khac 5",
            "Noi dung khong lien quan",
            {"link": "https://example.com/van-ban/55-2020-tt-btc.aspx"},
        ),
        Document(
            "doc6",
            "Van ban khac 6",
            "Noi dung khong lien quan 6",
            {"link": "https://example.com/van-ban/66-2020-tt-btc.aspx"},
        ),
    ]

    injector = StructuralInjector(docs)
    assert "204/2004/nd-cp" in injector.doc_map
    assert injector.doc_map["204/2004/nd-cp"] == "doc2"
    assert "doc3" in injector.amending_map
    assert injector.amending_map["doc3"] == "doc4"

    # Test candidate injection: doc1 cites doc2, doc3 amends doc4
    # Initial candidates: doc1, doc3, doc5, doc6 (length = 4)
    # Target: replace tail items (doc6, doc5) with doc4 and doc2
    cands = ["doc1", "doc3", "doc5", "doc6"]
    injected = injector.inject_candidates(cands, max_inject=2)

    assert len(injected) == len(cands)
    # doc4 (amending twin of doc3) and doc2 (cited in doc1) should be injected
    assert "doc4" in injected
    assert "doc2" in injected


def test_find_best_affinity_candidate():
    docs = [
        Document("doc1", "Bo luat hinh su 2015", "Toi pham", {"link": "link1"}),
        Document("doc2", "Luat hon nhan va gia dinh 2014", "Hon nhan", {"link": "link2"}),
        Document(
            "doc3",
            "Nghi quyet 03 2020 NQ HDTP ap dung quy dinh cua Bo luat Hinh su",
            "Huong dan bo luat hinh su",
            {"link": "link3"},
        ),
    ]
    injector = StructuralInjector(docs)

    candidate_indices = [0, 1, 2]
    document_ids = ["doc1", "doc2", "doc3"]
    scored = [0.98, 0.05, 0.008]
    top_resolved = [0, 1, 2]

    best_idx = injector.find_best_affinity_candidate(
        top_resolved,
        candidate_indices,
        scored,
        document_ids,
        max_score=0.98,
    )
    # doc3 shares 'hinh su' with doc1 (Top 1) and has 'ap dung' -> selected
    assert best_idx == 2
