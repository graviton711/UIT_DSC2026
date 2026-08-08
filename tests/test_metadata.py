from legal.chunking.metadata import (
    metadata_match_score,
    parse_link_metadata,
    strip_diacritics,
)
from legal.utils.data import load_documents
from legal.utils.io import write_json


def test_strip_diacritics():
    assert strip_diacritics("nghị định") == "nghi dinh"
    assert strip_diacritics("NĐ-CP") == "ND-CP"
    assert strip_diacritics("Lao động - Tiền lương") == "Lao dong - Tien luong"


def test_parse_link_metadata_number_formats():
    first = parse_link_metadata(
        "https://thuvienphapluat.vn/van-ban/Lao-dong-Tien-luong/"
        "Nghi-dinh-55-2015-ND-CP-dieu-chinh-muc-luong-...-12345.aspx"
    )
    assert first["doc_type"] == "nghi-dinh"
    assert first["doc_number"] == "55/2015/ND-CP"
    assert first["year"] == 2015
    assert first["category"] == "Lao-dong-Tien-luong"

    second = parse_link_metadata(
        "https://thuvienphapluat.vn/van-ban/Bo-may-hanh-chinh/"
        "Quyet-dinh-569-QD-TTg-2022-Chien-luoc-phat-trien-...-54321.aspx"
    )
    assert second["doc_type"] == "quyet-dinh"
    assert second["doc_number"] == "569/QD-TTg/2022"
    assert second["year"] == 2022


def test_parse_link_metadata_no_number_is_valid():
    meta = parse_link_metadata(
        "https://thuvienphapluat.vn/van-ban/Giao-thong/"
        "Luat-Giao-thong-duong-thuy-noi-dia-sua-doi-2014-...-98765.aspx"
    )
    assert meta["doc_type"] == "luat-giao"
    assert meta["doc_number"] == ""
    assert meta["year"] is None
    assert meta["title"].startswith("Luat Giao thong duong thuy")


def test_parse_link_metadata_case_insensitive_kind():
    meta = parse_link_metadata(
        "https://thuvienphapluat.vn/TCVN/Cong-nghe-Thuc-pham/"
        "QCVN-12-2-2011-BYT-ve-sinh-an-toan-...-901445.aspx"
    )
    assert meta["category"] == "Cong-nghe-Thuc-pham"
    assert meta["doc_number"] == "12-2/2011/BYT"


def test_metadata_match_score_diacritic_insensitive():
    metadata = {
        "doc_type": "nghi-dinh",
        "doc_number": "55/2015/ND-CP",
        "year": 2015,
        "category": "Lao-dong-Tien-luong",
    }
    assert metadata_match_score("Nghị định 55/2015/NĐ-CP quy định mức lương", metadata) >= 0.8
    assert metadata_match_score("Mức lương tối thiểu vùng lao động", metadata) > 0.0
    assert metadata_match_score("Các điều kiện kinh doanh", metadata) == 0.0


def test_load_documents_enriches_metadata(tmp_path):
    path = tmp_path / "contexts.json"
    write_json(
        path,
        [
            {
                "id": "doc_001",
                "link": "https://thuvienphapluat.vn/van-ban/Lao-dong-Tien-luong/"
                "Nghi-dinh-55-2015-ND-CP-dieu-chinh-muc-luong-...-12345.aspx",
                "passage": "Điều 1. Mức lương tối thiểu.\nĐiều 2. Đối tượng áp dụng.",
            },
            {
                "id": "doc_002",
                "link": "https://thuvienphapluat.vn/van-ban/Bo-may-hanh-chinh/"
                "Thong-tu-17-2022-TT-BGTVT-sua-doi-...-522401.aspx",
                "passage": "Điều 1. Phạm vi điều chỉnh.",
            },
            {
                "id": "doc_003",
                "link": "https://thuvienphapluat.vn/van-ban/Giao-duc/"
                "Luat-Giao-duc-2019-...-424242.aspx",
                "passage": "Điều 1. Phạm vi điều chỉnh.",
            },
        ],
    )
    documents = load_documents(path)
    document = next(item for item in documents if item.document_id == "doc_001")
    assert document.title.startswith("Nghi dinh 55 2015")
    assert document.metadata["doc_number"] == "55/2015/ND-CP"
    assert document.metadata["category"] == "Lao-dong-Tien-luong"
    assert "55/2015/ND-CP" in document.searchable_text
