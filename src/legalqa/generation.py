from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from legalir.text import normalize_text, reference_match_score, tokenize

from .models import Evidence, QAExample

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class NearestAnswerMemory:
    """Return a reference answer only for a genuinely near-duplicate question."""

    def __init__(self, examples: list[QAExample], threshold: float = 0.94):
        self.examples = [example for example in examples if example.answer]
        self.threshold = threshold
        self.vectorizer = None
        self.matrix = None
        if self.examples:
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1
            )
            self.matrix = self.vectorizer.fit_transform(
                [normalize_text(example.question) for example in self.examples]
            )

    def lookup(self, question: str) -> tuple[str | None, float]:
        if self.vectorizer is None or self.matrix is None:
            return None, 0.0
        query = self.vectorizer.transform([normalize_text(question)])
        scores = np.asarray((self.matrix @ query.T).toarray()).reshape(-1)
        index = int(np.argmax(scores))
        score = float(scores[index])
        if score < self.threshold:
            return None, score
        return self.examples[index].answer, score


def _candidate_spans(evidence: list[Evidence]) -> list[tuple[float, int, int, str]]:
    candidates: list[tuple[float, int, int, str]] = []
    for evidence_index, item in enumerate(evidence):
        raw_parts = SENTENCE_SPLIT_RE.split(item.passage)
        for span_index, part in enumerate(raw_parts):
            span = part.strip(" \t-•")
            if normalize_text(span) == normalize_text(item.title):
                continue
            if len(span) < 20:
                continue
            candidates.append((item.score, evidence_index, span_index, span))
    return candidates


class ExtractiveAnswerGenerator:
    """Deterministic no-download baseline that quotes the most relevant clauses."""

    def __init__(self, config: dict[str, Any]):
        self.max_sentences = int(config.get("max_sentences", 6))
        self.max_answer_chars = int(config.get("max_answer_chars", 1800))
        self.include_source_prefix = bool(config.get("include_source_prefix", False))

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        query_tokens = set(tokenize(question))
        scored: list[tuple[float, int, int, str]] = []
        for retrieval_score, evidence_index, span_index, span in _candidate_spans(evidence):
            span_tokens = set(tokenize(span))
            overlap = len(query_tokens & span_tokens) / max(1, len(query_tokens))
            references = reference_match_score(question, span)
            density = len(query_tokens & span_tokens) / max(1, len(span_tokens))
            score = 0.58 * overlap + 0.27 * references + 0.10 * density + 0.05 * retrieval_score
            scored.append((score, evidence_index, span_index, span))
        if not scored:
            return evidence[0].passage[: self.max_answer_chars].strip() if evidence else ""

        selected: list[tuple[int, int, str]] = []
        seen_normalized: set[str] = set()
        used_chars = 0
        ranked_spans = sorted(scored, reverse=True)
        best_score = ranked_spans[0][0]
        for score, evidence_index, span_index, span in ranked_spans:
            if selected and score < max(0.05, best_score * 0.45):
                continue
            normalized = normalize_text(span)
            if normalized in seen_normalized:
                continue
            projected = used_chars + len(span) + (1 if selected else 0)
            if selected and projected > self.max_answer_chars:
                continue
            selected.append((evidence_index, span_index, span))
            seen_normalized.add(normalized)
            used_chars = projected
            if len(selected) >= self.max_sentences or used_chars >= self.max_answer_chars:
                break
        selected.sort(key=lambda item: (item[0], item[1]))
        answer = "\n".join(span for _, _, span in selected).strip()
        if self.include_source_prefix and evidence and answer:
            answer = f"Theo {evidence[0].title}, {answer[0].lower() + answer[1:]}"
        return answer[: self.max_answer_chars].strip()


class TransformersAnswerGenerator:
    """Local Hugging Face generator for retrieval-augmented Vietnamese answers."""

    def __init__(self, config: dict[str, Any]):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Cài extra ML bằng: pip install -e .[ml]") from exc

        self.torch = torch
        self.config = config
        self.architecture = config.get("architecture", "causal")
        model_path = str(config["model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = "auto"
            model_kwargs["device_map"] = "auto"
        if self.architecture == "seq2seq":
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **model_kwargs)
        else:
            try:
                from pathlib import Path

                is_adapter = (Path(model_path) / "adapter_config.json").exists()
            except OSError:
                is_adapter = False
            if is_adapter:
                try:
                    from peft import AutoPeftModelForCausalLM
                except ImportError as exc:
                    raise RuntimeError("Model là PEFT adapter; cần cài package peft") from exc
                self.model = AutoPeftModelForCausalLM.from_pretrained(model_path, **model_kwargs)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if not torch.cuda.is_available():
            self.model.to(torch.device("cpu"))
        self.model.eval()

    @staticmethod
    def _prompt(question: str, evidence: list[Evidence]) -> str:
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

    def generate(self, question: str, evidence: list[Evidence]) -> str:
        prompt = self._prompt(question, evidence)
        if hasattr(self.tokenizer, "apply_chat_template") and self.config.get("chat_template", True):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=int(self.config.get("max_input_tokens", 4096)),
        )
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        generation_kwargs = {
            "max_new_tokens": int(self.config.get("max_new_tokens", 700)),
            "do_sample": bool(self.config.get("do_sample", False)),
            "repetition_penalty": float(self.config.get("repetition_penalty", 1.05)),
        }
        if generation_kwargs["do_sample"]:
            generation_kwargs.update(
                temperature=float(self.config.get("temperature", 0.2)),
                top_p=float(self.config.get("top_p", 0.9)),
            )
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, **generation_kwargs)
        if self.architecture == "causal":
            output = output[:, encoded["input_ids"].shape[1] :]
        answer = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        return re.sub(r"^Câu trả lời\s*:\s*", "", answer, flags=re.IGNORECASE).strip()
