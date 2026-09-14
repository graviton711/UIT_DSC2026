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
RETIRED_DATASETS: set[str] = set()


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
