from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline import Evidence


def rag_prompt(question: str, evidence: list[Evidence]) -> str:
    contexts = "\n\n".join(
        f"[Văn bản {index}: {item.document_id} - {item.title}]\n{item.passage}"
        for index, item in enumerate(evidence, start=1)
    )
    return (
        "Bạn là trợ lý pháp luật Việt Nam. Chỉ trả lời bằng tiếng Việt, dựa trên ngữ cảnh "
        "được cung cấp. Giữ nguyên căn cứ, điều, khoản, con số và điều kiện quan trọng; không "
        "bịa thông tin. Viết câu trả lời trực tiếp bằng văn xuôi, không nhắc đến hướng dẫn này.\n\n"
        f"Câu hỏi: {question}\n\nNgữ cảnh pháp lý:\n{contexts}\n\nCâu trả lời:"
    )


def instruction_prompt(question: str) -> str:
    return (
        "Bạn là trợ lý pháp luật Việt Nam. Hãy trả lời trực tiếp bằng tiếng Việt, giữ nguyên "
        "căn cứ pháp lý, điều, khoản, mốc thời gian và điều kiện quan trọng.\n\n"
        f"Câu hỏi: {question}\n\nCâu trả lời:"
    )
