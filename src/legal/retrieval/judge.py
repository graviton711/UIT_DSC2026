"""LLM judge — tầng 3 xếp hạng: Qwen3-1.7B chấm p_yes cho top-N đầu LTR.

Tái dùng pattern `QwenReranker` (retrieval/rerank.py): chat template
prefix/suffix + xác suất token yes/no ở vị trí cuối (logits[:, -1] → softmax
2 token). Tín hiệu text-only — KHÔNG nhận scores retrieval để độc lập với
tầng 2 (ensemble mạnh hơn). Thiết kế đầy đủ: docs/llm_judge_gate.md.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from legal.utils.logging import get_logger

JUDGE_INSTRUCTION = (
    'Bạn là chuyên gia pháp luật Việt Nam. Xác định "Trích đoạn" (kèm tiêu đề '
    "văn bản) có trả lời trực tiếp Câu hỏi pháp lý hay không: đúng chủ đề, đúng "
    "văn bản áp dụng (năm hiệu lực, loại văn bản, số hiệu điều khoản mà câu hỏi "
    'nhắc tới) và chứa đủ thông tin để trả lời. Chỉ trả lời "yes" hoặc "no".'
)

JUDGE_PREFIX = f"<|im_start|>system\n{JUDGE_INSTRUCTION}<|im_end|>\n<|im_start|>user\n"
JUDGE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def judge_prompt(query: str, passage: str) -> str:
    return f"<Query>: {query}\n<Trích đoạn>: {passage}"


class LLMJudge:
    """Qwen3 causal-LM judge — p_yes từng (query, passage), chỉ chạy GPU."""

    def __init__(
        self,
        model_path: str | Path,
        batch_size: int = 8,
        max_length: int = 2048,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("LLMJudge cần torch + transformers (extra ml)") from exc
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise RuntimeError("LLMJudge chỉ chạy GPU — CPU quá chậm cho gate")
        load_started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), padding_side="left", trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        get_logger("retrieval").info(
            "Judge tokenizer nạp xong sau %.1fs", time.perf_counter() - load_started
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path), torch_dtype=torch.float16, trust_remote_code=True
        )
        self.model.to(self.device)
        self.model.eval()
        get_logger("retrieval").info(
            "Judge model nạp xong sau %.1fs", time.perf_counter() - load_started
        )
        self.prefix_tokens = self.tokenizer.encode(JUDGE_PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(JUDGE_SUFFIX, add_special_tokens=False)
        self.yes_token_id = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        self.no_token_id = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        self.content_max_length = max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        if self.content_max_length < 1:
            raise ValueError("max_length quá nhỏ cho LLMJudge prompt")

    def _encode(self, prompts: list[str]):
        tokenized = self.tokenizer(
            prompts,
            padding=False,
            truncation=True,
            max_length=self.content_max_length,
            return_attention_mask=False,
        )
        input_ids = [
            self.prefix_tokens + ids + self.suffix_tokens for ids in tokenized["input_ids"]
        ]
        return self.tokenizer.pad(
            {"input_ids": input_ids}, padding=True, return_tensors="pt"
        ).to(self.device)

    def score_passages(self, query: str, passages: list[str]) -> np.ndarray:
        """p_yes cho từng passage của MỘT query (thứ tự kết quả giữ nguyên)."""
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            prompts = [judge_prompt(query, passage) for passage in batch]
            started = time.perf_counter()
            encoded = self._encode(prompts)
            with self.torch.inference_mode():
                final_logits = self.model(**encoded).logits[:, -1, :].float()
                yes_no_logits = self.torch.stack(
                    [
                        final_logits[:, self.no_token_id],
                        final_logits[:, self.yes_token_id],
                    ],
                    dim=1,
                )
                probabilities = self.torch.nn.functional.softmax(yes_no_logits, dim=1)[:, 1]
            self.torch.cuda.synchronize()
            if start == 0:
                get_logger("retrieval").info(
                    "Judge batch đầu: %.2fs cho %d passage (seq %d token)",
                    time.perf_counter() - started,
                    len(prompts),
                    encoded["input_ids"].shape[1],
                )
            scores.extend(probabilities.cpu().tolist())
        return np.asarray(scores, dtype=np.float32)
