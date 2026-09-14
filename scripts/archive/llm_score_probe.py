"""Bước 0 lever LLM — pointwise score probe (falsification test).

Test DUY NHẤT: Qwen3-1.7B chấm điểm pointwise từng (query, doc) độc lập có
TÁCH gold khỏi non-gold không — trước khi đầu tư xây fusion llm_score vào
LTR-v3. Khác MCQ fixer đã KILL: 1 call = 1 doc (không position bias/anchor),
điểm liên tục [0,1] cho LTR fuse thay vì chọn 1 chữ cái.

Quần thể (tự tính từ dump champion — không truyền tay):
- MISS  = dev câu có gold NGOÀI top-5 champion; gate-eligible = có gold trong
  top-20 (gold ngoài top-20 ngoài tầm LLM) trừ 50608 (excerpt che Điều 14
  gold — đã verify, fail do evidence không phải model).
- CONTROL = dev câu có gold TRONG top-5 (champion đúng) — kiểm LLM score
  không phá những gì LTR đang làm đúng.

Gate pre-registered (chốt TRƯỚC run, không sửa sau — docs/benchmark.md §8):
- ALIVE  : >=60% gate-miss có outside-gold rank <=3 theo LLM score VÀ >=95%
  control có gold rank <=3.
- INVALID: parse_fail_rate > 10% (lỗi format, không phải năng lực).
- Còn lại: KILL — đóng sổ lever.

Candidates xáo trộn seed-fixed per query (chống attention-decay bias: miss
đặt gold ở cuối list LTR). Sampling verbatim model card thinking mode.

Chạy: python scripts/kaggle_cli.py run llm-score-probe
      (trên kernel: python scripts/llm_score_probe.py --controls 20)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_fixer_smoke import build_llm, ensure_vllm, prepare_gpu_env

from legal.prompts import load_prompt_payload, render_prompt
from legal.utils.config import load_config, project_path
from legal.utils.data import load_documents, load_questions
from legal.utils.logging import get_logger, setup_logging, stage

LOGGER = get_logger("llm-score-probe")

SCORE_JSON_RE = re.compile(r"\"score\"\s*:\s*([0-9]*\.?[0-9]+)")
THINK_END = "</think>"
TAIL_FLOAT_RE = re.compile(r"(?<![0-9.])(0\.\d+|1\.0|0|1)(?![0-9])")

# Case 50608: best_passage chọn Điều 4, Điều 14 "Quyền, nghĩa vụ của Chủ tịch
# HĐQL" (nội dung quyết định của gold) KHÔNG nằm trong excerpt 2000 chars —
# đã verify 06/09. Fail của case này do evidence, loại khỏi gate.
KNOWN_CONFOUND = {"50608"}

GATE_MISS_RATIO = 0.6
GATE_CONTROL_RATIO = 0.95
INVALID_PARSE_RATE = 0.10


def parse_score(text: str) -> tuple[float | None, bool]:
    """Score sau </think> — tầng chính JSON `"score": x`, fallback float cuối
    trong [0,1] ở đuôi body. Clamp [0,1]. Trả (score, parse_ok)."""
    if THINK_END not in text:
        return None, False
    body = text.split(THINK_END, 1)[1]
    match = SCORE_JSON_RE.search(body)
    if match:
        value = float(match.group(1))
        return max(0.0, min(1.0, value)), 0.0 <= value <= 1.0
    floats = [float(x) for x in TAIL_FLOAT_RE.findall(body[-200:])]
    if floats:
        return floats[-1], True
    return None, False


def shuffle_window(doc_ids: list[str], seed: int) -> list[str]:
    """Xáo trộn seed-fixed (tái lập được) — chống attention-decay khi gold
    nằm cuối list LTR."""
    rng = random.Random(seed)
    shuffled = list(doc_ids)
    rng.shuffle(shuffled)
    return shuffled


def llm_rank_of_gold(scores: list[tuple[str, float]], doc_ranks: dict[str, int],
                     targets: set[str]) -> int | None:
    """Rank (1=best) của gold có LLM-score cao nhất trong 20 candidates.
    Ties break theo champion rank (thấp hơn thắng)."""
    if not targets:
        return None
    order = sorted(scores, key=lambda item: (-item[1], doc_ranks.get(item[0], 99)))
    for position, (doc_id, _) in enumerate(order, start=1):
        if doc_id in targets:
            return position
    return None


def compute_gate(miss_ranks: list[int | None], control_ranks: list[int | None],
                 parse_fail_rate: float) -> str:
    """Gate pre-registered — hàm thuần để unit test. ALIVE/KILL/INVALID."""
    if parse_fail_rate > INVALID_PARSE_RATE:
        return "INVALID (parse_fail_rate quá cao — lỗi format, kết quả vô hiệu)"
    eligible = [r for r in miss_ranks if r is not None]
    n_alive = sum(1 for r in eligible if r <= 3)
    n_ctrl_ok = sum(1 for r in control_ranks if r is not None and r <= 3)
    miss_ok = len(eligible) > 0 and n_alive >= math.ceil(GATE_MISS_RATIO * len(eligible))
    ctrl_ok = len(control_ranks) > 0 and n_ctrl_ok >= math.ceil(
        GATE_CONTROL_RATIO * len(control_ranks))
    if miss_ok and ctrl_ok:
        return "ALIVE (xây fusion llm_score -> LTR-v3)"
    return "KILL (đóng sổ lever LLM)"


def select_population(
    rankings: dict[str, list],
    gold_map: dict[str, set[str]],
    k: int,
    n_controls: int,
) -> tuple[list[tuple[str, str]], list[str], list[str], int]:
    """Chia quần thể probe. Trả (miss_cases, gate_misses, control_cases,
    control_pool_size).

    - MISS: gold NGOÀI top-5 champion nhưng còn trong top-k (tầm LLM);
      case trong KNOWN_CONFOUND giữ để chấm (diagnostic) nhưng loại khỏi gate.
    - CONTROL: gold TRONG top-5 (champion đúng) — sample n_controls seeded.
    - gold ngoài top-k: bỏ (ngoài tầm), log đếm.

    Raises RuntimeError nếu quần thể rỗng — gate rỗng phải fail-loud,
    KHÔNG emit KILL từ run hỏng.
    """
    miss_cases: list[tuple[str, str]] = []
    control_pool: list[str] = []
    n_outside = 0
    for qid in sorted(rankings):
        gold = gold_map.get(qid, set())
        if not gold:
            continue
        window = [d["document_id"] for d in rankings[qid][:k]]
        if gold & set(window[:5]):
            control_pool.append(qid)
        elif gold & set(window):
            note = "known-confound (excerpt che Điều 14)" if qid in KNOWN_CONFOUND else ""
            miss_cases.append((qid, note))
        else:
            n_outside += 1
    control_cases = sorted(random.Random(2026).sample(
        control_pool, min(n_controls, len(control_pool))))
    if not miss_cases and not control_cases:
        raise RuntimeError(
            "Quần thể probe rỗng — check rankings_dev_full.json / gold_map "
            f"({n_outside} câu gold ngoài top-{k}).")
    gate_misses = [(q, n) for q, n in miss_cases if q not in KNOWN_CONFOUND]
    if n_outside:
        LOGGER.info("Bỏ %d câu — gold ngoài top-%d (ngoài tầm LLM)", n_outside, k)
    return miss_cases, gate_misses, control_cases, len(control_pool)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--controls", type=int, default=20)
    parser.add_argument("--think-budget", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--gpu-mem", type=float, default=0.82)
    args = parser.parse_args()

    setup_logging()
    with stage(LOGGER, "setup vllm"):
        ensure_vllm()
        prepare_gpu_env()
        from vllm import SamplingParams  # type: ignore

    with stage(LOGGER, "load-data"):
        rankings = json.loads(
            (ROOT / "artifacts/rankings_dev_full.json").read_text(encoding="utf-8"))
        config = load_config(ROOT / "configs/production.yaml", [])
        documents = load_documents(project_path(config, config["data"]["documents"]))
        docs_by_id = {d.document_id: d for d in documents}
        questions = load_questions(ROOT / "data/legalir/dev_500.json", require_labels=True)
        # load_questions trả LIST Question — map theo qid (bug kernel 06/09:
        # `qid in dev_list` luôn False → quần thể 0/0 → KILL rỗng)
        dev = {q.question_id: q for q in questions}
        gold_map = {qid: set(q.positive_document_ids) for qid, q in dev.items()}
        text_map = {qid: q.text for qid, q in dev.items()}

    def top_ids(qid: str) -> list[str]:
        return [d["document_id"] for d in rankings[qid][: args.k]]

    # --- Quần thể: miss (gold ngoài top-5) + control (gold trong top-5) ---
    miss_cases, gate_misses, control_cases, control_pool_size = select_population(
        rankings, gold_map, args.k, args.controls)
    LOGGER.info(
        "Quần thể: %d miss (gate-eligible %d, confound %d) + %d control "
        "(pool %d) → %d calls",
        len(miss_cases), len(gate_misses), len(miss_cases) - len(gate_misses),
        len(control_cases), control_pool_size,
        (len(miss_cases) + len(control_cases)) * args.k,
    )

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

    payload = load_prompt_payload("llm_score_pointwise")
    system_messages = [{"role": "system", "content": str(payload["system_prompt"])}]
    for example in payload.get("few_shot_examples", []):
        system_messages.append({"role": "user", "content": str(example["user"])})
        system_messages.append({"role": "assistant", "content": str(example["assistant"])})

    from legal.chunking.passage import best_passage

    def candidate_line(doc_id: str, question: str) -> str:
        document = docs_by_id.get(doc_id)
        if document is None:
            return ""
        excerpt = best_passage(question, document, max_chars=2000)
        excerpt = " ".join(str(excerpt).split())[:2000]
        meta = document.metadata
        return (
            f"[{doc_id}] | {meta.get('doc_type', '')} | {meta.get('year', '')} | "
            f"{meta.get('doc_number', '')} | {document.title} | {excerpt}"
        )

    cases = [(qid, "MISS", note) for qid, note in miss_cases] + [
        (qid, "CONTROL", "") for qid in control_cases]
    query_order: list[tuple[str, str, list[str]]] = []
    all_prompts: list[str] = []
    for qid, kind, note in cases:
        question = text_map.get(qid, "")
        window = shuffle_window(top_ids(qid), seed=int(qid))
        for doc_id in window:
            line = candidate_line(doc_id, question)
            if not line:
                continue
            messages = system_messages + [{"role": "user", "content": render_prompt(
                "llm_score_pointwise", question=question, candidate=line)}]
            all_prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=True))
        query_order.append((qid, kind, window))

    with stage(LOGGER, f"generate {len(all_prompts)} pointwise calls"):
        outputs = llm.generate(all_prompts, sampling_params)

    raw_path = ROOT / "artifacts/llm_score_probe_raw.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    miss_ranks: list[int | None] = []
    control_ranks: list[int | None] = []
    parse_fail = 0
    total = 0
    cursor = 0
    with raw_path.open("w", encoding="utf-8") as raw_file:
        for qid, kind, window in query_order:
            question = text_map.get(qid, "")
            gold = gold_map.get(qid, set())
            targets = gold if kind == "CONTROL" else {
                g for g in gold if g not in set(window[:5])}
            doc_scores: list[tuple[str, float]] = []
            doc_ranks = {d: pos + 1 for pos, d in enumerate(
                [x["document_id"] for x in rankings[qid]])}
            for doc_id in window:
                raw = outputs[cursor].outputs[0].text.strip()
                cursor += 1
                total += 1
                score, ok = parse_score(raw)
                if not ok or score is None:
                    parse_fail += 1
                    LOGGER.warning("parse-fail %s/%s", qid, doc_id)
                else:
                    doc_scores.append((doc_id, score))
                raw_file.write(json.dumps(
                    {"qid": qid, "kind": kind, "doc_id": doc_id,
                     "ltr_rank": doc_ranks.get(doc_id), "score": score, "raw": raw},
                    ensure_ascii=False) + "\n")
            rank = llm_rank_of_gold(doc_scores, doc_ranks, targets)
            if kind == "MISS":
                miss_ranks.append(rank)
            else:
                control_ranks.append(rank)
            top2_mean = (
                sum(s for _, s in sorted(doc_scores, key=lambda x: -x[1])[:2])
                / max(1, min(2, len(doc_scores))))
            LOGGER.info(
                "[%s] %s%s | outside-gold LLM-rank: %s | top-2 mean score: %.2f",
                kind, qid, f" ({note})" if note else "",
                rank if rank is not None else "(gold không parse được điểm)",
                top2_mean,
            )

    parse_rate = parse_fail / max(1, total)
    decision = compute_gate(miss_ranks, control_ranks, parse_rate)
    n_alive = sum(1 for r in miss_ranks if r is not None and r <= 3)
    n_ctrl_ok = sum(1 for r in control_ranks if r is not None and r <= 3)
    LOGGER.info(
        "RESULT miss_gold_top3=%d/%d control_gold_top3=%d/%d parse_fail=%.1f%% "
        "decision=%s",
        n_alive, len(miss_ranks), n_ctrl_ok, len(control_ranks),
        parse_rate * 100, decision,
    )
    LOGGER.info("Raw dump: %s", raw_path)


if __name__ == "__main__":
    main()
