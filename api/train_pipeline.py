"""
JSONL normalization and TokenFormer preprocess/train subprocess helpers for POST /train.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Iterator

import yaml

EventChunk = tuple[str, dict[str, Any]]


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def tokenformer_root() -> Path:
    """Fixed layout: repository root contains a `TokenFormer/` tree (same as single container image)."""
    return (repo_root() / "TokenFormer").resolve()


def active_model_dir(tf_root: Path) -> Path:
    """Persistent directory that holds the evolving model checkpoint across training runs."""
    return (tf_root / "data" / "active_model").resolve()


def pretrained_ckpt_dir(tf_root: Path) -> Path:
    """DeepSpeed-formatted 1.5B base checkpoint (created by scripts/prepare_1_5B_weights.py)."""
    return (tf_root / "pretrained" / "1-5B").resolve()


def ensure_under_parent(path: Path, parent: Path) -> Path:
    path = path.resolve()
    parent = parent.resolve()
    path.relative_to(parent)
    return path


def normalize_uploads_jsonl(upload_dir: Path, out_path: Path) -> dict[str, Any]:
    """
    Merge all *.jsonl under upload_dir (sorted) into out_path with a guaranteed `text` field per line.
    Returns stats: files_read, lines_written, source_files.
    """
    upload_dir = upload_dir.resolve()
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sources = sorted(upload_dir.glob("*.jsonl"))
    if not sources:
        raise FileNotFoundError(f"no *.jsonl files under {upload_dir}")

    lines_written = 0
    for src in sources:
        ensure_under_parent(src, upload_dir)

    with out_path.open("w", encoding="utf-8") as out_f:
        for src in sources:
            with src.open("r", encoding="utf-8", errors="replace") as in_f:
                for line in in_f:
                    raw = line.rstrip("\n\r")
                    if not raw.strip():
                        continue
                    try:
                        parsed: Any = json.loads(raw)
                    except json.JSONDecodeError:
                        doc = {"text": raw}
                    else:
                        if (
                            isinstance(parsed, dict)
                            and "text" in parsed
                            and isinstance(parsed["text"], str)
                            and parsed["text"].strip()
                        ):
                            doc = parsed
                        else:
                            doc = {"text": json.dumps(parsed, ensure_ascii=False)}
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    lines_written += 1

    return {
        "files_read": len(sources),
        "lines_written": lines_written,
        "source_files": [str(s) for s in sources],
        "output_path": str(out_path),
    }


def write_merged_run_config(
    tf_root: Path,
    base_config: str,
    out_path: Path,
    *,
    data_path: str,
    train_iters: int,
    save: str,
    load: str,
    pretrain_partial_init: str | None = None,
    log_dir: str,
) -> None:
    """
    NeoX from_ymls() rejects duplicate keys across files, so we merge overrides into one YAML.

    ``load`` / ``save`` point at the persistent model checkpoint directory.
    ``pretrain_partial_init`` is the fallback path to the base 1.5B DeepSpeed
    checkpoint — NeoX uses it only when ``load`` contains no checkpoint yet
    (first run), copying the smaller pretrained weights into the expanded
    architecture via ``custom_load_fn_incremental``.
    """
    base_path = (tf_root / "configs" / base_config).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"base config not found: {base_path}")
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"invalid base config (expected mapping): {base_path}")

    cfg["data_path"] = data_path
    cfg["train_iters"] = train_iters
    cfg["lr_decay_iters"] = train_iters
    cfg["save"] = save
    cfg["load"] = load
    cfg["log_dir"] = log_dir
    cfg["extra_save_iters"] = []

    if pretrain_partial_init is not None:
        cfg["pretrain_partial_init"] = pretrain_partial_init

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def _popen_tf(
    tf_root: Path,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
) -> subprocess.Popen[str]:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.Popen(
        [sys.executable, *args],
        cwd=str(tf_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=full_env,
    )


def iter_command_events(
    proc: subprocess.Popen[str],
    *,
    source: str,
) -> Iterator[EventChunk]:
    assert proc.stdout is not None
    for line in proc.stdout:
        yield ("log", {"source": source, "line": line.rstrip("\n")})
    proc.wait()
    if proc.returncode != 0:
        yield (
            "error",
            {
                "message": f"{source} exited with code {proc.returncode}",
                "code": proc.returncode,
            },
        )


def iter_preprocess(
    tf_root: Path,
    *,
    input_path: Path,
    output_prefix: Path,
    workers: int,
) -> Iterator[EventChunk]:
    """Run preprocess_data.py; yields log lines then optionally error."""
    input_path = input_path.resolve()
    output_prefix = output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "tools/datasets/preprocess_data.py",
        "--input",
        str(input_path),
        "--output-prefix",
        str(output_prefix),
        "--tokenizer-type",
        "HFTokenizer",
        "--vocab-file",
        "tokenizer.json",
        "--dataset-impl",
        "mmap",
        "--append-eod",
        "--jsonl-keys",
        "text",
        "--workers",
        str(workers),
    ]
    proc = _popen_tf(tf_root, cmd)
    yield from iter_command_events(proc, source="preprocess")


def mmap_data_path(output_prefix: Path) -> str:
    """NeoX data_path for default jsonl key `text`."""
    p = output_prefix.resolve()
    return str(p) + "_text_document"


def iter_train(
    tf_root: Path,
    *,
    config_path: Path,
) -> Iterator[EventChunk]:
    """Run deepy.py train.py with a single merged config path."""
    cmd = [
        "deepy.py",
        "train.py",
        str(config_path.resolve()),
    ]
    proc = _popen_tf(tf_root, cmd, env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    yield from iter_command_events(proc, source="train")


def new_run_id() -> str:
    return uuid.uuid4().hex[:16]
