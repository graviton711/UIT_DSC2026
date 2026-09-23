from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from legal.utils.models import Document


def strip_accents(s: str) -> str:
    """Loại bỏ dấu tiếng Việt và chuẩn hóa chữ thường."""
    s_nfd = unicodedata.normalize("NFD", str(s))
    stripped = "".join(c for c in s_nfd if unicodedata.category(c) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


BODY_CITE_REGEX = re.compile(
    r"(?:quy\s+dinh\s+tai|huong\s+dan\s+tai|sua\s+doi\s+tai|ap\s+dung\s+theo).{0,50}?(\d{1,4})/(\d{4})/([a-z0-9-]+)",
    re.IGNORECASE,
)

NAMED_CITE_REGEX = re.compile(
    r"(?:quy\s+dinh\s+tai|dieu\s+\d+\s+cua|theo\s+quy\s+dinh\s+cua).{0,30}?(luat|bo\s+luat)\s+([a-z\s]+?)\s+(?:nam\s+)?(19\d\d|20\d\d)",
    re.IGNORECASE,
)

STOP_PHRASES = {"so", "su", "moi", "nay", "hien hanh", "viet nam"}


def extract_law_cores(title: str) -> set[str]:
    """Trích xuất tên cốt lõi của luật (ví dụ: 'hinh su', 'ho tich', 'dat dai')."""
    text = strip_accents(title).replace("-", " ").replace("_", " ")
    matches = re.findall(
        r"\b(?:bo luat|luat)\s+([a-z\s]+?)(?=\s+\d{4}|\s+\d+$|\s+so\b|\s+sua doi|\s+huong dan|\s+quy dinh|\s+thi hanh|$)",
        text,
    )
    cleaned = set()
    for m in matches:
        p = m.strip()
        words = p.split()
        if 1 <= len(words) <= 5 and p not in STOP_PHRASES:
            cleaned.add(p)
    return cleaned


class StructuralInjector:
    """Tầng liên kết cấu trúc pháp lý:

    1. Tiêm văn bản viện dẫn tác nghiệp (Operative Body Citations), văn bản sửa đổi (Amending Twin),
       và Luật định danh vào thay thế vị trí đuôi (ranks 39-40).
    2. Cung cấp thông tin họ hàng pháp lý cho Controlled Statutory Affinity.
    """

    def __init__(self, documents: Sequence[Document]):
        self.doc_map: dict[str, str] = {}
        self.amending_map: dict[str, str] = {}
        self.named_law_map: dict[str, str] = {}
        self.doc_law_cores: dict[str, set[str]] = {}
        self.doc_titles: dict[str, str] = {}
        self.doc_passages: dict[str, str] = {}

        self._build_index(documents)

    def _build_index(self, documents: Sequence[Document]) -> None:
        slug_by_doc: dict[str, str] = {}
        for doc in documents:
            did = str(doc.document_id)
            link = str(doc.metadata.get("link", ""))
            raw_slug = link.split("/")[-1].replace(".aspx", "").lower() if link else ""
            slug = strip_accents(raw_slug)
            slug_by_doc[did] = slug
            title = doc.title or slug.replace("-", " ")
            self.doc_titles[did] = title.lower()
            self.doc_passages[did] = doc.content or ""
            self.doc_law_cores[did] = extract_law_cores(title)

            # 1. Index Symbol
            own_slug = slug.split("sua-doi-")[0] if "sua-doi-" in slug else slug
            if not own_slug:
                own_slug = strip_accents(doc.title).replace("/", "-").replace(" ", "-")

            m_sym = re.search(r"(\d+)-(19\d\d|20\d\d)-([a-z0-9-]+)", own_slug)
            if m_sym:
                num = str(int(m_sym.group(1)))
                yr = m_sym.group(2)
                rest = m_sym.group(3)
                tokens = rest.split("-")
                for length in range(1, min(5, len(tokens) + 1)):
                    org = "-".join(tokens[:length])
                    if any(
                        k in org
                        for k in ("nd", "tt", "qd", "nq", "qh", "ubtvqh", "cd", "tcvn", "qcvn")
                    ):
                        self.doc_map[f"{num}/{yr}/{org}"] = did

            # 2. Index Named Law
            m_law = re.search(r"(luat|bo luat)\s+(.+?)\s+(19\d\d|20\d\d)", slug.replace("-", " "))
            if m_law:
                law_type = m_law.group(1)
                name = m_law.group(2).strip()
                yr = m_law.group(3)
                self.named_law_map[f"{law_type} {name} {yr}"] = did

        # Pass 2: Index Amending Links khi doc_map đã đầy đủ toàn bộ corpus
        for doc in documents:
            did = str(doc.document_id)
            slug = slug_by_doc[did]
            title = self.doc_titles[did]

            m_am = re.search(
                r"sua-doi-(?:bo-sung-)?(?:mot-so-dieu-)?(?:cua-)?(?:[a-z-]+?-)?(\d+)-(19\d\d|20\d\d)-([a-z0-9-]+)",
                slug,
            )
            if m_am:
                num = str(int(m_am.group(1)))
                yr = m_am.group(2)
                tokens = m_am.group(3).split("-")
                for length in range(1, min(4, len(tokens) + 1)):
                    org = "-".join(tokens[:length])
                    sym = f"{num}/{yr}/{org}"
                    if sym in self.doc_map:
                        self.amending_map[did] = self.doc_map[sym]
                        break

            if did not in self.amending_map:
                t_norm = strip_accents(title)
                if "sua doi" in t_norm or "bo sung" in t_norm:
                    pos = t_norm.find("sua doi")
                    if pos == -1:
                        pos = t_norm.find("bo sung")
                    after = t_norm[pos:]
                    m_nums = re.findall(r"\b(\d{1,4})/(\d{4})/([a-z0-9-]+)\b", after)
                    for num_s, yr_s, org_s in m_nums:
                        sym = f"{int(num_s)}/{yr_s}/{org_s}"
                        if sym in self.doc_map:
                            self.amending_map[did] = self.doc_map[sym]
                            break

    def inject_candidates(
        self, candidate_doc_ids: list[str], max_inject: int = 2
    ) -> list[str]:
        """Tiêm các văn bản được viện dẫn từ Top 5 vào thay thế các vị trí đuôi của candidate_k."""
        if not candidate_doc_ids or max_inject <= 0:
            return candidate_doc_ids

        candidates_to_inject: list[str] = []
        cands_set = set(candidate_doc_ids)

        # 1. Amending Twin từ Top 3
        for did in candidate_doc_ids[:3]:
            if did in self.amending_map:
                parent_id = self.amending_map[did]
                if parent_id not in cands_set and parent_id not in candidates_to_inject:
                    candidates_to_inject.append(parent_id)

        # 2. Operative Body Citations từ Top 5
        for did in candidate_doc_ids[:5]:
            p_text = strip_accents(self.doc_passages.get(did, ""))

            # Symbol citations
            for m in BODY_CITE_REGEX.finditer(p_text):
                num = str(int(m.group(1)))
                yr = m.group(2)
                org = m.group(3)
                key = f"{num}/{yr}/{org}"
                if key in self.doc_map:
                    target_id = self.doc_map[key]
                    if target_id not in cands_set and target_id not in candidates_to_inject:
                        candidates_to_inject.append(target_id)

            # Named law citations
            for m in NAMED_CITE_REGEX.finditer(p_text):
                l_typ = m.group(1).replace("bo luat", "bo luat")
                l_name = m.group(2).strip()
                l_yr = m.group(3)
                key = f"{l_typ} {l_name} {l_yr}"
                if key in self.named_law_map:
                    target_id = self.named_law_map[key]
                    if target_id not in cands_set and target_id not in candidates_to_inject:
                        candidates_to_inject.append(target_id)

        # Thay thế tối đa max_inject ở đuôi danh sách
        to_add = candidates_to_inject[:max_inject]
        if not to_add:
            return candidate_doc_ids

        injected = list(candidate_doc_ids)
        injected = injected[:-len(to_add)] + to_add
        return injected

    def find_best_affinity_candidate(
        self,
        top_resolved_indices: list[int],
        candidate_indices: Sequence[int],
        scored: Sequence[float],
        document_ids: Sequence[str],
        max_score: float,
    ) -> int | None:
        """Tìm duy nhất 1 ứng viên (Cap=1) có họ hàng pháp lý chặt chẽ với Top 2."""
        if max_score < 0.85 or len(top_resolved_indices) == 0:
            return None

        top_laws: set[str] = set()
        for idx in top_resolved_indices[:2]:
            did = document_ids[candidate_indices[idx]]
            top_laws.update(self.doc_law_cores.get(did, set()))

        if not top_laws:
            return None

        candidates_with_aff: list[tuple[int, float]] = []
        for i in range(len(candidate_indices)):
            if i in top_resolved_indices[:2]:
                continue
            did = document_ids[candidate_indices[i]]
            cand_laws = self.doc_law_cores.get(did, set())
            d_title = self.doc_titles.get(did, "")
            sc = float(scored[i])
            if (cand_laws & top_laws) and sc >= 0.001 and i < 20:
                has_rel = any(
                    k in d_title
                    for k in (
                        "huong-dan",
                        "chi-tiet",
                        "sua-doi",
                        "bo-sung",
                        "giai-dap",
                        "ap-dung",
                        "bo-luat",
                        "luat",
                        "nghi-dinh",
                    )
                )
                if has_rel:
                    candidates_with_aff.append((i, sc))

        if not candidates_with_aff:
            return None

        # Chọn ứng viên có điểm Cross-Encoder cao nhất
        candidates_with_aff.sort(key=lambda x: x[1], reverse=True)
        return candidates_with_aff[0][0]
