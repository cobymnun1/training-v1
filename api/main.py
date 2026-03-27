import gzip
import json
import os
import sys
import threading
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Optional

from flask import Flask, Response, abort, jsonify, request, stream_with_context

from api.train_pipeline import (
    active_model_dir,
    mmap_data_path,
    new_run_id,
    normalize_uploads_jsonl,
    iter_preprocess,
    iter_train,
    pretrained_ckpt_dir,
    repo_root,
    tokenformer_root,
    write_merged_run_config,
)

API_KEY = os.environ.get("API_KEY", "").strip()
UPLOAD_DIR = (repo_root() / "uploads").resolve()

TRAIN_BASE_CONFIG = "tokenformer/1-5B_train_api.yml"
TRAIN_ITERS = 100
PREPROCESS_WORKERS = 1

_train_lock = threading.Lock()

app = Flask(__name__)


def _log_startup_paths() -> None:
    print(
        f"[api] repo={repo_root()} uploads={UPLOAD_DIR} tokenformer={tokenformer_root()} "
        f"train_python={sys.executable}",
        file=sys.stderr,
        flush=True,
    )


_log_startup_paths()


@app.get("/health")
def health():
    """Liveness probe; no API key (Docker HEALTHCHECK, load balancers)."""
    return jsonify(ok=True)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _require_key() -> None:
    if not API_KEY:
        abort(503, description="set API_KEY in the environment")
    if request.headers.get("X-API-Key") != API_KEY:
        abort(401)


def _valid_txid(txid: str) -> bool:
    return len(txid) == 43 and all(c.isalnum() or c in "_-" for c in txid)


def _decode_http_body(data: bytes, content_encoding: Optional[str]) -> bytes:
    """Undo gateway Content-Encoding so we store the real payload (e.g. NDJSON), not gzip bytes."""
    if not data:
        return data
    enc = (content_encoding or "").lower()

    if "gzip" in enc or "x-gzip" in enc:
        try:
            return gzip.decompress(data)
        except OSError:
            return data
    if "deflate" in enc:
        for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS):
            try:
                return zlib.decompress(data, wbits)
            except zlib.error:
                continue
        return data

    if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
        try:
            return gzip.decompress(data)
        except OSError:
            pass
    return data


def _content_type_base() -> str:
    ct = request.content_type or ""
    return ct.split(";")[0].strip().lower()


def _txid_from_body() -> str:
    base = _content_type_base()
    if base in ("application/jsonl", "application/json-lines", "application/x-ndjson"):
        for line in request.get_data(as_text=True).splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                abort(400, description="invalid jsonl line")
            if isinstance(obj, dict):
                t = obj.get("txid")
                if t is not None and str(t).strip():
                    return str(t).strip()
        return ""

    body = request.get_json(silent=True)
    if body is None:
        body = {}
    if not isinstance(body, dict):
        abort(400, description="invalid json body")
    return (body.get("txid") or "").strip()


@app.post("/upload")
def upload():
    _require_key()
    txid = _txid_from_body() or (request.args.get("txid") or "").strip()
    if not txid:
        abort(400, description="missing txid")
    if not _valid_txid(txid):
        abort(400, description="invalid txid")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{txid}.jsonl"
    url = f"https://arweave.net/{txid}"

    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
            encoding = resp.headers.get("Content-Encoding")
            data = _decode_http_body(data, encoding)
    except urllib.error.HTTPError as e:
        return jsonify(error=f"arweave HTTP {e.code}"), 502
    except urllib.error.URLError as e:
        return jsonify(error=str(e.reason)), 502

    path.write_bytes(data)
    return jsonify(ok=True, path=str(path))


@app.post("/wipe")
def wipe():
    """Delete all uploaded .jsonl files so the next training run starts fresh."""
    _require_key()
    if not _train_lock.acquire(blocking=False):
        return jsonify(error="training in progress, cannot wipe"), 409
    try:
        removed = []
        if UPLOAD_DIR.is_dir():
            for f in sorted(UPLOAD_DIR.iterdir()):
                if f.is_file():
                    removed.append(f.name)
                    f.unlink()
        return jsonify(ok=True, removed=removed)
    finally:
        _train_lock.release()


_LR_DECAY_STYLES = ("cosine", "linear", "constant")


def _validate_train_body(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Extract and validate optional hyperparameter fields from the request body.

    Returns (params, errors). params always contains every key; unset fields are None.
    """
    errors: list[str] = []

    def _pos_int(key: str, default: int | None = None) -> int | None:
        val = body.get(key, default)
        if val is None:
            return None
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            errors.append(f"{key} must be a positive integer")
            return None
        return val

    def _pos_float(key: str) -> float | None:
        val = body.get(key)
        if val is None:
            return None
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
            errors.append(f"{key} must be a positive number")
            return None
        return float(val)

    def _dropout(key: str) -> float | None:
        val = body.get(key)
        if val is None:
            return None
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0 <= val < 1):
            errors.append(f"{key} must be a number in [0, 1)")
            return None
        return float(val)

    train_iters = _pos_int("train_iters", TRAIN_ITERS)

    lr_decay_style = body.get("lr_decay_style")
    if lr_decay_style is not None and lr_decay_style not in _LR_DECAY_STYLES:
        errors.append(f'lr_decay_style must be one of {_LR_DECAY_STYLES}')
        lr_decay_style = None

    params: dict[str, Any] = {
        "train_iters": train_iters,
        "learning_rate": _pos_float("learning_rate"),
        "warmup": _pos_float("warmup"),
        "lr_decay_style": lr_decay_style,
        "min_lr": _pos_float("min_lr"),
        "weight_decay": _pos_float("weight_decay"),
        "gradient_clipping": _pos_float("gradient_clipping"),
        "train_micro_batch_size_per_gpu": _pos_int("train_micro_batch_size_per_gpu"),
        "gradient_accumulation_steps": _pos_int("gradient_accumulation_steps"),
        "hidden_dropout": _dropout("hidden_dropout"),
        "attention_dropout": _dropout("attention_dropout"),
        "checkpoint_factor": _pos_int("checkpoint_factor"),
        "keep_last_n_checkpoints": _pos_int("keep_last_n_checkpoints"),
    }
    return params, errors


@app.post("/train")
def train():
    _require_key()

    body = request.get_json(silent=True) or {}
    params, errors = _validate_train_body(body)
    if errors:
        return jsonify(errors=errors), 400

    if not _train_lock.acquire(blocking=False):
        return jsonify(error="training already in progress"), 409

    tf_root = tokenformer_root()
    upload_dir = UPLOAD_DIR

    def gen():
        try:
            run_id = new_run_id()
            run_dir = (tf_root / "data" / "api_train_scratch" / run_id).resolve()
            run_dir.mkdir(parents=True, exist_ok=True)

            yield _sse(
                "phase",
                {
                    "step": "start",
                    "run_id": run_id,
                    "upload_dir": str(upload_dir),
                    "tokenformer_root": str(tf_root),
                    "python": sys.executable,
                },
            )

            normalized_path = run_dir / "normalized.jsonl"
            try:
                stats = normalize_uploads_jsonl(upload_dir, normalized_path)
            except FileNotFoundError as e:
                yield _sse("error", {"message": str(e)})
                yield _sse("done", {"ok": False})
                return
            yield _sse("phase", {"step": "normalize", **stats})

            output_prefix = run_dir / "corpus"
            yield _sse(
                "phase",
                {
                    "step": "preprocess",
                    "output_prefix": str(output_prefix),
                },
            )
            preprocess_failed = False
            for ev, payload in iter_preprocess(
                tf_root,
                input_path=normalized_path,
                output_prefix=output_prefix,
                workers=PREPROCESS_WORKERS,
            ):
                yield _sse(ev, payload)
                if ev == "error":
                    preprocess_failed = True
            if preprocess_failed:
                yield _sse("done", {"ok": False})
                return

            data_path = mmap_data_path(output_prefix)
            run_config_path = run_dir / "run_config.yml"
            model_dir = active_model_dir(tf_root)
            ckpt = model_dir / "checkpoints"
            logs = run_dir / "logs_train"
            ckpt.mkdir(parents=True, exist_ok=True)
            logs.mkdir(parents=True, exist_ok=True)
            try:
                write_merged_run_config(
                    tf_root,
                    TRAIN_BASE_CONFIG,
                    run_config_path,
                    data_path=data_path,
                    train_iters=params["train_iters"],
                    save=str(ckpt),
                    load=str(ckpt),
                    pretrain_partial_init=str(pretrained_ckpt_dir(tf_root)),
                    log_dir=str(logs),
                    learning_rate=params["learning_rate"],
                    warmup=params["warmup"],
                    lr_decay_style=params["lr_decay_style"],
                    min_lr=params["min_lr"],
                    weight_decay=params["weight_decay"],
                    gradient_clipping=params["gradient_clipping"],
                    train_micro_batch_size_per_gpu=params["train_micro_batch_size_per_gpu"],
                    gradient_accumulation_steps=params["gradient_accumulation_steps"],
                    hidden_dropout=params["hidden_dropout"],
                    attention_dropout=params["attention_dropout"],
                    checkpoint_factor=params["checkpoint_factor"],
                    keep_last_n_checkpoints=params["keep_last_n_checkpoints"],
                )
            except (FileNotFoundError, ValueError) as e:
                yield _sse("error", {"message": str(e)})
                yield _sse("done", {"ok": False})
                return

            yield _sse(
                "phase",
                {
                    "step": "train",
                    "data_path": data_path,
                    "config_path": str(run_config_path),
                    "base_config": TRAIN_BASE_CONFIG,
                    "train_iters": params["train_iters"],
                },
            )
            train_failed = False
            for ev, payload in iter_train(
                tf_root,
                config_path=run_config_path,
            ):
                yield _sse(ev, payload)
                if ev == "error":
                    train_failed = True
            if train_failed:
                yield _sse("done", {"ok": False})
                return

            yield _sse(
                "done",
                {
                    "ok": True,
                    "run_id": run_id,
                    "data_path": data_path,
                    "run_dir": str(run_dir),
                },
            )
        except Exception as e:
            yield _sse("error", {"message": str(e), "type": type(e).__name__})
            yield _sse("done", {"ok": False})
        finally:
            _train_lock.release()

    return Response(
        stream_with_context(gen()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
