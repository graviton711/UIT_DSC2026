"""Guard chống rác tái phát (fix 14/09): refs chết phải lộ ngay bằng máy.

Audit tay từng phát hiện: step push slug không tồn tại, script mồ côi,
dataset không ai mount/push, skip entry thừa. Test này khóa lại vĩnh viễn —
thay vì tin trí nhớ người review.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load_cli():
    spec = importlib.util.spec_from_file_location("kaggle_cli_mod", SCRIPTS / "kaggle_cli.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _text_of(*names: str) -> str:
    return "\n".join((SCRIPTS / n).read_text(encoding="utf-8") for n in names)


# Tools chạy tay, không wired vào steps nhưng còn dùng (ghi rõ lý do giữ).
MANUAL_TOOLS = {
    "smoke_reproduce",  # smoke chain end-to-end chạy tay theo docstring
}

# Datasets đã nghỉ hưu nhưng giữ trên Kaggle làm lịch sử (không step nào đụng).
RETIRED_DATASETS: set[str] = {
    "out-pairs-v2",
    "out-pairs-hybrid",
    "out-pairs-v4",  # track lambda chết 19/09 (chưa từng ra số gate)
    "out-reranker-micro",
    "out-reranker-micro-hybrid",
    "out-reranker-listnet",  # chain ListNet nghỉ 17/09 (chuyển Lambda)
    "out-reranker-lambda",  # track lambda chết 19/09
    "out-reranker-st-bce",  # track ST-parity chết 19/09
}


def test_every_dataset_slug_wired_into_kernel_runtime() -> None:
    """Mọi dataset phải có slug + execute-branch trong kaggle_runtime.py.

    Kernel là BẢN SAO source nhúng base64 (không import kaggle_cli) — registry
    trùng lặp ở 2 nơi. Bug 19/09: thêm `out-reranker-st-bce` vào kaggle_cli
    nhưng quên bản kernel → train xong 70' thì `push_dataset` chết `KeyError`,
    mất luôn adapter. Test này bắt mọi dataset mới phải sync cả 2 phía.
    """
    module = _load_cli()
    runtime_text = _text_of("kaggle_runtime.py")
    for name, (slug, _paths) in sorted(module.DATASETS.items()):
        assert f'"{slug}"' in runtime_text, (
            f"dataset {name} (slug {slug}) thiếu trong kaggle_runtime.py — "
            "kernel push sẽ KeyError"
        )


def test_runtime_slug_dict_covers_datasets() -> None:
    """slug-map trong push_dataset() phải có entry cho mọi DATASETS.

    Bài học 21/09 (v10c): test substring slug cũ pass nhờ mount block trong
    khi KeyError xảy ra ở dict lookup `"name": "legalir-..." — rewrite 68s
    xong rồi chết lúc push. Check regex đúng form dict-entry mới bắt được.
    Ngoại lệ: `data` push thủ công từ local, không qua kernel.
    """
    import re

    module = _load_cli()
    runtime_text = _text_of("kaggle_runtime.py")
    for name in sorted(module.DATASETS):
        if name == "data":
            continue
        assert re.search(rf'^\s*"{name}":\s*"legalir-', runtime_text, re.MULTILINE), (
            f"dataset {name} thiếu entry slug-dict trong push_dataset() — "
            "kernel push sẽ KeyError sau khi job xong"
        )


def test_step_push_targets_exist_in_datasets() -> None:
    """Mọi dataset step push phải có trong DATASETS (kẻo push vào hư không)."""
    module = _load_cli()
    for name, step in sorted(module.STEPS.items()):
        push = step[5]
        targets = [push] if isinstance(push, str) else list(push or [])
        for target in targets:
            assert target in module.DATASETS, f"step {name} push {target} không có trong DATASETS"


def test_datasets_all_referenced_or_retired() -> None:
    """Mọi dataset phải được step mount/push, hoặc khai retired rõ ràng."""
    module = _load_cli()
    steps_text = _text_of("kaggle_cli.py")
    for name in sorted(module.DATASETS):
        assert f'"{name}"' in steps_text or name in RETIRED_DATASETS, (
            f"dataset {name} không step nào mount/push mà cũng không retired"
        )
    for name in sorted(RETIRED_DATASETS):
        assert name not in module.DATASETS, (
            f"dataset {name} vừa retired vừa còn trong DATASETS"
        )


def test_dataset_titles_fit_kaggle_limit() -> None:
    """Title dataset 6-50 ký tự cả 2 phía (cli + kernel).

    Bug 19/09: title v5 dài 53 chars — mine xong 1.75h rồi kernel mới rớt ở
    `push_dataset`, chain đứng luôn (train/eval không được push tiếp).
    """
    module = _load_cli()
    for name in sorted(module.DATASETS):
        title = module.DATASET_TITLES.get(name, f"LegalIR {name}")
        assert 6 <= len(title) <= 50, (
            f"dataset {name} title dài {len(title)} ký tự: {title!r}"
        )
    runtime_text = _text_of("kaggle_runtime.py")
    for title in sorted(set(re.findall(r'title = "([^"]+)"', runtime_text))):
        assert 6 <= len(title) <= 50, (
            f"kaggle_runtime title dài {len(title)} ký tự: {title!r}"
        )
    # Mirror 1:1 cli↔kernel (lệch 1 chữ là dataset push 2 title khác nhau).
    branch_titles = dict(re.findall(
        r'elif name == "([a-z0-9-]+)":(?:[^e]|e(?!lif))*?title = "([^"]+)"',
        runtime_text,
    ))
    for name in sorted(module.DATASETS):
        if name in branch_titles:
            assert module.DATASET_TITLES.get(name) == branch_titles[name], (
                f"dataset {name}: cli {module.DATASET_TITLES.get(name)!r} != "
                f"kernel {branch_titles[name]!r}"
            )


def test_step_groups_consistent_with_steps() -> None:
    """STEP_GROUPS phải phủ đúng STEPS — không thừa key, không sót step."""
    module = _load_cli()
    assert set(module.STEP_GROUPS) == set(module.STEPS), (
        f"STEP_GROUPS lệch STEPS: thừa={sorted(set(module.STEP_GROUPS) - set(module.STEPS))}, "
        f"thiếu={sorted(set(module.STEPS) - set(module.STEP_GROUPS))}"
    )
    assert {"chain", "qa", "diagnostic"} <= set(module.STEP_GROUPS.values())


def test_required_outputs_keys_are_steps() -> None:
    """REQUIRED_OUTPUTS không được trỏ step đã xóa (mồ côi sau khi dọn legacy)."""
    module = _load_cli()
    orphans = sorted(set(module.REQUIRED_OUTPUTS) - set(module.STEPS))
    assert not orphans, f"REQUIRED_OUTPUTS trỏ step không tồn tại: {orphans}"


def test_scripts_all_referenced_or_archived() -> None:
    """Mọi scripts/*.py phải được reference, hoặc nằm archive/, hoặc manual-tool."""
    haystacks = _text_of("kaggle_cli.py", "kaggle_runtime.py")
    haystacks += "\n" + "\n".join(
        p.read_text(encoding="utf-8")
        for p in SCRIPTS.glob("*.py")
        if p.name not in ("kaggle_cli.py", "kaggle_runtime.py")
    )
    test_text = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("*.py"))
    doc_text = "\n".join(p.read_text(encoding="utf-8") for p in ROOT.glob("docs/**/*.md"))
    for path in sorted(SCRIPTS.glob("*.py")):
        stem = path.stem
        if stem in MANUAL_TOOLS:
            continue
        assert (stem in haystacks or stem in test_text or stem in doc_text), (
            f"scripts/{path.name} mồ côi (không steps/runtime/scripts/tests/docs nào nhắc)"
        )


def test_mount_skip_keys_all_mounted() -> None:
    """Mọi key _MOUNT_SKIP phải đang được step mount (skip thừa gây nhầm)."""
    module = _load_cli()
    runtime_text = (SCRIPTS / "kaggle_runtime.py").read_text(encoding="utf-8")
    block = runtime_text.split("_MOUNT_SKIP", 1)[1].split("def collect_outputs", 1)[0]
    keys = set(re.findall(r'"([a-z0-9-]+)"\s*:', block))
    mounted: set[str] = set()
    for step in module.STEPS.values():
        for mount in step[4] or []:
            mounted.add(mount)
    for key in sorted(keys):
        assert key in mounted, f"_MOUNT_SKIP[{key}] thừa — không step nào mount"


def test_consumer_mounts_match_config_adapter() -> None:
    """Step chấm/predict bằng adapter config phải mount đúng dataset của nó.

    Bug adopt v5 19/09: production đổi model_path → reranker-v5 nhưng 5 steps
    (dump/eval/predict/predict-private/audit) còn mount out-reranker (champion
    cũ) → kernel thiếu model, crash Hub error. Test suy dataset từ config.
    """
    import yaml

    module = _load_cli()
    configs: dict[str, dict] = {}

    def cfg_of(args_str: str) -> dict:
        match = re.search(r"--config\s+(\S+)", args_str)
        path = ROOT / (match.group(1) if match else "configs/production.yaml")
        if str(path) not in configs:
            configs[str(path)] = yaml.safe_load(path.read_text(encoding="utf-8"))
        return configs[str(path)]

    def expected_dataset(task: str, config: dict) -> str | None:
        key = "reranker" if task == "ir" else "generation"
        adapter = Path(str(config.get(key, {}).get("model_path", ""))).name
        if not adapter:
            return None
        for ds_name, (_slug, paths) in module.DATASETS.items():
            if any(adapter == part for p in paths for part in Path(str(p)).parts):
                return ds_name
        return None

    for name, step in sorted(module.STEPS.items()):
        task, args_str = step[0], step[1]
        if not any(k in args_str for k in ("predict ", "evaluate ", "eval-rerank ", "audit ")):
            continue
        if "reranker.model_path=" in args_str or "reranker.type=none" in args_str:
            continue
        need = expected_dataset(task, cfg_of(args_str))
        if need is None:
            continue
        assert need in (step[4] or []), (
            f"step {name} dùng adapter config nhưng mount thiếu {need}"
        )


def test_chain_mounts_match_producers() -> None:
    """Khóa chain mounts: train ăn pairs do mine push, predict không lẫn adapter."""
    module = _load_cli()
    assert module.STEPS["train-reranker-v5"][4] == ["data", "out-pairs-v5"]
    assert module.STEPS["mine-pairs-v5"][4] == ["data", "out-index", "out-qembs"]
    assert module.STEPS["predict-private"][4] == ["data", "out-index", "out-lexical", "out-reranker-v5"]
    assert module.STEPS["train-reranker-v6"][4] == ["data", "out-pairs-v6"]
    assert module.STEPS["predict-v6"][4] == ["data", "out-index", "out-lexical", "out-reranker-v6"]
    assert module.STEPS["measure-window"][4] == ["data", "out-index", "out-lexical"]
    assert module.STEPS["train-reranker-v9"][4] == ["data", "out-pairs-v6"]
    assert module.STEPS["eval-v9"][4] == ["data", "out-candidates", "out-reranker-v9"]
    assert module.STEPS["predict-v9"][4] == ["data", "out-index", "out-lexical", "out-reranker-v9"]
    assert "out-reranker" not in module.STEPS["predict-v6"][4]
    # Hai track không mount chéo adapter nhau (trộn là sai âm thầm).
    assert "out-reranker-v6" not in module.STEPS["predict-private"][4]
    assert "out-reranker" not in module.STEPS["predict-v6"][4]
    # Mọi mount out-* trong MỌI chain phải do step trước đó push (trừ data).
    # Pass-through/self-mount gỡ sạch 16/09 cùng LTR — mount nào không đọc
    # là dep giả, cấm trở lại.
    chains = {
        group: [name for name, grp in module.STEP_GROUPS.items() if grp == group]
        for group in ("chain", "chain-v6")
    }
    assert set(chains) == {"chain", "chain-v6"}
    # chain-v6 nối tiếp chain chính (dùng lại index/candidates đã push,
    # không re-run) — duyệt main trước, v6 sau, chung 1 tập pushed.
    pushed: set[str] = set()
    for name in chains["chain"] + chains["chain-v6"]:
        mounts = module.STEPS[name][4] or []
        push = module.STEPS[name][5]
        pushes = [push] if isinstance(push, str) else list(push or [])
        for mount in mounts:
            if mount != "data":
                assert mount in pushed or mount in pushes, (
                    f"step {name} mount {mount} chưa step nào push trước đó"
                )
        pushed.update(pushes)


def test_kernel_bootstrap_silences_tqdm_everywhere() -> None:
    """Bootstrap phải export TQDM_DISABLE + HF_HUB_DISABLE_PROGRESS_BARS.

    Job chạy qua SUBPROCESS nên lệnh in-process (disable_progress_bar) không
    tới được script con (vụ spam e1 20/09: embed_ft_probe.py load model trực
    tiếp). Chỉ ENV VAR mới lan sang tiến trình con — thiếu là spam log lại.
    """
    runtime_text = (SCRIPTS / "kaggle_runtime.py").read_text(encoding="utf-8")
    assert 'os.environ.setdefault("TQDM_DISABLE", "1")' in runtime_text
    assert 'os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")' in runtime_text


def test_check_mounts_empty_list_returns_empty() -> None:
    """Step không mount gì (migrate-datasets) không được crash.

    Bug 20/09: ThreadPoolExecutor(max_workers=min(0, 5)) raise ValueError —
    đường mounts=[] chưa từng chạy/test tới khi migrate cần nó.
    """
    module = _load_cli()
    assert module._check_mounts([], set()) == set()
    assert module._check_mounts([], None) == set()
