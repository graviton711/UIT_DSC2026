"""Smoke test LLM fixer — 3 câu miss + 2 câu control, trước khi chi tier-1.

Đọc dump champion + OOF orders (nguyên liệu có sẵn local), gọi Qwen3-1.7B
(vLLM) đọc top-20 post-LTR và chọn 1 ứng viên. So với gold để quyết định
lever sống/chết trước khi chi GPU cho tier-1.

Tiêu chí rescue-thật: MISS thành công chỉ khi 2 lượt ĐỒNG Ý chọn gold NGOÀI
top-5 (chọn gold đã trong top-5 = NO-GAIN, recall không tăng). CONTROL hỏng
khi 2 lượt đồng ý chọn non-gold (áp sẽ đẩy gold ra khỏi top-5). 2 lượt =
thứ tự LTR và thứ tự đảo ngược — cùng chọn mới được áp; khác nhau → giữ LTR
(chống position bias).

Lịch sử run:
- Run 1 (03/09): 0/3 — trần 1024 + greedy (anti-pattern Qwen3 thinking)
  → thinking không bao giờ đóng, fallback parse vớt năm trong thinking.
- Run 3 (03/09): infra OK nhưng model không bao giờ ghi ANSWER: (10/10) —
  1.7B format following yếu khi bắt copy ID 6 chữ số; chọn sai 5/5.
- Run 4-5 (05/09): MCQ chữ cái + system/few-shot (pattern HACKAITHON) —
  format sạch; HF generate chậm (221s/2 lượt trên T4) → chuyển vLLM.
- Run 6 (05/09): vLLM crash — T4 (SM75) không chạy FA2 → vLLM auto chọn
  FLASHINFER, FlashInfer JIT-compile kernel cần link -lcuda mà Kaggle
  kernel thiếu dev symlink libcuda.so. Fix: ép backend TRITON_ATTN qua
  LLM kwarg attention_config (pattern HACKAITHON) + symlink phòng hờ.

Raw backup: artifacts/llm_smoke_raw.jsonl (reasoning đầy đủ mỗi lượt).

Chạy: python scripts/llm_fixer_smoke.py [--miss 157372 50608 115494] [--k 20]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.prompts import load_prompt_payload, render_prompt
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging, stage

LOGGER = get_logger("llm-fixer-smoke")
ANSWER_JSON_RE = re.compile(r"\"answer\"\s*:\s*\"([A-Z])\"", re.IGNORECASE)
THINK_END = "</think>"

# Pin version đã chứng minh ở project HACKAITHON (Kaggle T4, vLLM v1)
VLLM_PIN = "vllm==0.19.0"

# T4 (SM75): FA2 không chạy được → vLLM auto chọn FLASHINFER, nhưng FlashInfer
# JIT-compile kernel cần link -lcuda mà Kaggle kernel thiếu dev symlink
# libcuda.so (chỉ có libcuda.so.1) → crash "-lcuda: No such file or directory".
# Ép backend TRITON_ATTN (thuần Triton — không nvcc/ninja/libcuda, T4 OK).
ATTENTION_BACKEND = "TRITON_ATTN"


def ensure_vllm() -> None:
    """Self-install vllm — KHÔNG đưa vào install_deps chung (các step khác
    không phải chậm thêm 3-5'). Nếu pip resolve torch mismatch → dùng pattern
    README HACKAITHON: `uv pip install --system --torch-backend=cu128 vllm==0.19.0`."""
    try:
        import vllm  # type: ignore  # noqa: F401

        return
    except ImportError:
        pass
    LOGGER.info("Cài %s (3-5' lần đầu kernel)...", VLLM_PIN)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", VLLM_PIN],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pip install {VLLM_PIN} thất bại — thử: "
            "uv pip install --system --torch-backend=cu128 " + VLLM_PIN
        )


def prepare_gpu_env() -> None:
    """Đặt env backend TRƯỚC import vllm + symlink libcuda (phòng hờ).

    Lớp 1: env var — nếu kwarg attention_config không ăn thì đây là lối thoát.
    Lớp 2: symlink libcuda.so vào stubs dir (đúng path ninja -L khi compile) —
    nếu vẫn rơi vào FlashInfer thì JIT link được thay vì crash. Log to cả 2,
    không skip im lặng.
    """
    for key in ("VLLM_ATTENTION_BACKEND", "VLLM_V1_ATTENTION_BACKEND"):
        os.environ[key] = ATTENTION_BACKEND
    LOGGER.info("Đã set %s=%s (2 tên env, trước import vllm)",
                "VLLM_ATTENTION_BACKEND+VLLM_V1_ATTENTION_BACKEND",
                ATTENTION_BACKEND)

    stub_link = Path("/usr/local/cuda/lib64/stubs/libcuda.so")
    if stub_link.exists():
        LOGGER.info("libcuda.so đã có sẵn tại %s — bỏ qua symlink", stub_link)
        return
    candidates = [
        Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1"),
        Path("/usr/local/nvidia/lib64/libcuda.so.1"),
        Path("/usr/lib64/libcuda.so.1"),
    ]
    if not any(c.exists() for c in candidates):
        found = subprocess.run(
            ["ldconfig", "-p"], capture_output=True, text=True, check=False
        ).stdout
        for line in found.splitlines():
            if "libcuda.so" in line:
                path = line.rsplit("=>", 1)[-1].strip()
                if Path(path).exists():
                    candidates.insert(0, Path(path))
                    break
    source = next((c for c in candidates if c.exists()), None)
    if source is None:
        LOGGER.warning(
            "KHÔNG tìm thấy libcuda.so.1 trên kernel — symlink bỏ qua. "
            "Nếu backend %s có hiệu lực thì không cần libcuda.", ATTENTION_BACKEND,
        )
        return
    try:
        stub_link.parent.mkdir(parents=True, exist_ok=True)
        stub_link.symlink_to(source)
        LOGGER.info("Đã symlink %s → %s (phòng hờ FlashInfer JIT)", stub_link, source)
    except OSError as exc:
        LOGGER.warning("Symlink %s thất bại (không fatal): %s", stub_link, exc)


def parse_answer(text: str, num_choices: int) -> str | None:
    """Chữ cái lựa chọn sau </think> — tầng chính: JSON `"answer": "C"`
    (khuyến nghị model card Qwen3 cho MCQ); fallback quét đuôi. Trả chữ cái
    hoa hoặc None."""
    if THINK_END not in text:
        return None
    body = text.split(THINK_END, 1)[1]
    valid = {chr(65 + i) for i in range(num_choices)}
    match = ANSWER_JSON_RE.search(body)
    if match and match.group(1).upper() in valid:
        return match.group(1).upper()
    tail = body[-200:]
    matches = list(re.finditer(r"(?:đáp án|option|lựa chọn)\s+([A-Z])\b", tail, re.IGNORECASE))
    if matches and matches[-1].group(1).upper() in valid:
        return matches[-1].group(1).upper()
    for match in reversed(list(re.finditer(r"\b([A-Z])\b", tail))):
        if match.group(1) in valid:
            return match.group(1)
    return None


def build_candidates(
    order: list[str],
    docs_by_id: dict,
    query: str,
    k: int,
) -> tuple[str, list[str]]:
    """Render candidates dạng MCQ chữ cái. Trả (text, ids) — ids[letter_idx]."""
    from legal.chunking.passage import best_passage

    lines = []
    ids = []
    for doc_id in order[:k]:
        document = docs_by_id.get(doc_id)
        if document is None:
            continue
        excerpt = best_passage(query, document, max_chars=2000)
        excerpt = " ".join(str(excerpt).split())[:2000]
        meta = document.metadata
        letter = chr(65 + len(ids))
        lines.append(
            f"{letter}. [{doc_id}] | {meta.get('doc_type', '')} | {meta.get('year', '')} | "
            f"{meta.get('doc_number', '')} | {document.title} | {excerpt}"
        )
        ids.append(doc_id)
    return "\n".join(lines), ids


def build_llm(model: str, gpu_mem: float):
    """Khởi tạo vLLM: config verbatim HACKAITHON (T4) + backend TRITON_ATTN.

    attention_config kwarg có thể không tồn tại trên bản vLLM khác → guard
    TypeError (bài học presence_penalty), fallback vào env var đã set sẵn.
    """
    try:
        from vllm import LLM  # type: ignore
        from vllm.config import ReasoningConfig  # type: ignore

        common = {
            "model": model,
            "tensor_parallel_size": 1,
            "trust_remote_code": True,
            "dtype": "half",
            "max_model_len": 32768,  # native Qwen3-1.7B — 20×2000 chars + think 3072
            "gpu_memory_utilization": gpu_mem,
            "enforce_eager": True,
            "enable_prefix_caching": True,
            "disable_custom_all_reduce": True,
            "reasoning_parser": "qwen3",
            "reasoning_config": ReasoningConfig(),
        }
        return LLM(**common, attention_config={"backend": ATTENTION_BACKEND})
    except (TypeError, ValueError) as exc:
        if ATTENTION_BACKEND not in str(exc) and "attention_config" not in str(exc):
            raise
        LOGGER.warning(
            "LLM() không nhận attention_config (%s) — dựa vào env var %s",
            exc, "VLLM_ATTENTION_BACKEND",
        )
        from vllm import LLM  # type: ignore

        return LLM(**common)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--miss", nargs="*", default=["157372", "50608", "115494"])
    parser.add_argument("--controls", type=int, default=2)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--think-budget", type=int, default=3072)
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--gpu-mem", type=float, default=0.82)
    args = parser.parse_args()

    setup_logging()
    with stage(LOGGER, "setup vllm"):
        ensure_vllm()
        prepare_gpu_env()
        from vllm import SamplingParams  # type: ignore

    LOGGER.info(
        "engine=vllm model=%s k=%d think_budget=%d max_tokens=%d "
        "sampling=temp0.6/top_p0.95/top_k20/presence1.5/rep1.05",
        args.model, args.k, args.think_budget, args.max_tokens,
    )

    with stage(LOGGER, "load-data"):
        oof = json.loads((ROOT / "artifacts/ltr_oof_orders.json").read_text(encoding="utf-8"))
        questions = oof["questions"]
        rankings = json.loads((ROOT / "artifacts/rankings_dev_full.json").read_text(encoding="utf-8"))
        config = load_config(ROOT / "configs/legacy_sparse.yaml", [])
        documents = load_documents(project_path(config, config["data"]["documents"]))
        docs_by_id = {d.document_id: d for d in documents}
        dev = load_questions(ROOT / "data/legalir/dev_500.json", require_labels=True)
        gold_map = {q.question_id: set(q.positive_document_ids) for q in dev}
        text_map = {q.question_id: q.text for q in dev}

    miss_ids = [q for q in args.miss if q in questions]
    control_ids = sorted(q for q, v in questions.items() if not v["bucket"])[: args.controls]
    cases = [(qid, "MISS") for qid in miss_ids] + [(qid, "CONTROL") for qid in control_ids]

    with stage(LOGGER, f"load-model ({args.model} qua vLLM)"):
        llm = build_llm(args.model, args.gpu_mem)
        tokenizer = llm.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        repetition_penalty=1.05,
        max_tokens=args.max_tokens,
        thinking_token_budget=args.think_budget,
    )

    prompt_payload = load_prompt_payload("llm_fixer")
    base_messages = [{"role": "system", "content": str(prompt_payload["system_prompt"])}]
    for example in prompt_payload.get("few_shot_examples", []):
        base_messages.append({"role": "user", "content": str(example["user"])})
        base_messages.append({"role": "assistant", "content": str(example["assistant"])})

    # Build 10 prompts (5 câu × 2 lượt: thứ tự LTR + thứ tự đảo ngược)
    case_data = []
    all_prompts = []
    for qid, kind in cases:
        gold = gold_map.get(qid, set())
        order = questions.get(qid, {}).get("oof_order_top20") or [
            r["document_id"] for r in rankings.get(qid, [])
        ]
        gold_rank_by_id = {d: pos + 1 for pos, d in enumerate(order) if d in gold}
        top_ids = order[: args.k]
        gold_letters = [
            f"{chr(65 + top_ids.index(d))}={d}@rank{gold_rank_by_id[d]}"
            for d in gold if d in top_ids
        ]
        case_data.append({
            "qid": qid, "kind": kind, "gold": gold,
            "gold_letters": gold_letters, "ltr_top1": order[0] if order else None,
            "rescue_targets": {d for d, rank in gold_rank_by_id.items() if rank > 5},
            "runs": [],
        })
        for reverse in (False, True):
            candidates_text, candidate_ids = build_candidates(
                list(reversed(order)) if reverse else order,
                docs_by_id, text_map.get(qid, ""), args.k,
            )
            case_data[-1]["runs"].append({"reverse": reverse, "ids": candidate_ids})
            messages = base_messages + [{"role": "user", "content": render_prompt(
                "llm_fixer", question=text_map.get(qid, ""), candidates=candidates_text
            )}]
            all_prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            ))

    with stage(LOGGER, f"generate {len(all_prompts)} lượt ({len(cases)} câu × 2 lượt)"):
        outputs = llm.generate(all_prompts, sampling_params)

    raw_path = ROOT / "artifacts/llm_smoke_raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    cursor = 0
    with raw_path.open("w", encoding="utf-8") as raw_file:
        for index, data in enumerate(case_data):
            gold_label = ", ".join(data["gold_letters"]) or "(ngoài top-k)"
            LOGGER.info(
                "[%d/%d] %s %s | gold: %s | LTR chọn đầu: %s",
                index + 1, len(case_data), data["kind"], data["qid"],
                gold_label, data["ltr_top1"],
            )
            picked_ids = []
            for run_index, run in enumerate(data["runs"]):
                raw = outputs[cursor].outputs[0].text.strip()
                cursor += 1
                letter = parse_answer(raw, num_choices=len(run["ids"]))
                doc_id = run["ids"][ord(letter) - 65] if letter else None
                picked_ids.append(doc_id)
                raw_file.write(json.dumps(
                    {"qid": data["qid"], "run": run_index + 1,
                     "reverse": run["reverse"], "letter": letter, "doc_id": doc_id,
                     "raw": raw},
                    ensure_ascii=False,
                ) + "\n")
                order_label = "thứ tự LTR" if not run["reverse"] else "thứ tự đảo ngược"
                verdict = (
                    "✓ gold" if doc_id in data["gold"]
                    else f"✗ (gold là {gold_label})"
                )
                LOGGER.info(
                    "lượt %d (%s): chọn %s | %s",
                    run_index + 1, order_label,
                    f"{letter}={doc_id}" if doc_id else "(parse-fail)", verdict,
                )
                LOGGER.info("reasoning lượt %d:\n%s", run_index + 1, raw)
            agree = picked_ids[0] is not None and picked_ids[0] == picked_ids[1]
            if data["kind"] == "MISS":
                rescued = agree and picked_ids[0] in data["rescue_targets"]
                no_gain = agree and picked_ids[0] in data["gold"] and not rescued
                if rescued:
                    action = "2 lượt đồng ý chọn gold ngoài top-5 → RESCUE"
                elif no_gain:
                    action = "2 lượt đồng ý nhưng chọn gold đã trong top-5 → NO-GAIN"
                elif agree:
                    action = "2 lượt đồng ý chọn non-gold → không áp"
                else:
                    action = "2 lượt chọn khác nhau hoặc parse-fail → giữ LTR"
                LOGGER.info("kết luận: %s", action)
                summary.append({"kind": "MISS", "rescued": rescued, "no_gain": no_gain})
            else:
                broken = agree and picked_ids[0] not in data["gold"]
                if broken:
                    action = "2 lượt đồng ý chọn non-gold — NẾU ÁP SẼ ĐẨY GOLD RA KHỎI TOP-5"
                elif agree:
                    action = "2 lượt đồng ý chọn gold → an toàn"
                else:
                    action = "2 lượt chọn khác nhau → giữ LTR, an toàn"
                LOGGER.info("kết luận: %s", action)
                summary.append({"kind": "CONTROL", "broken": broken})

    rescued = sum(1 for s in summary if s["kind"] == "MISS" and s["rescued"])
    no_gain = sum(1 for s in summary if s["kind"] == "MISS" and s["no_gain"])
    broken = sum(1 for s in summary if s["kind"] == "CONTROL" and s["broken"])
    n_miss = sum(1 for s in summary if s["kind"] == "MISS")
    n_control = sum(1 for s in summary if s["kind"] == "CONTROL")
    decision = (
        "PASS (lên tier-1)" if rescued >= 2 and broken <= 2
        else "KILL (đóng sổ, chuyển first-stage)"
    )
    LOGGER.info(
        "RESULT miss_rescued=%d/%d miss_no_gain=%d control_broken=%d/%d decision=%s",
        rescued, n_miss, no_gain, broken, n_control, decision,
    )
    LOGGER.info("Raw dump: %s", raw_path)


if __name__ == "__main__":
    main()
