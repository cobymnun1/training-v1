# API Reference

Flask service that accepts Arweave transaction IDs, downloads JSONL data, tokenizes it, and runs TokenFormer 1.5B fine-tuning. Every request (except `GET /health`) requires a shared secret via `X-API-Key`.

## Setup

**Flask only** (no training):

```bash
pip install -r api/requirements.txt
```

**Full pipeline** (Flask + TokenFormer preprocessing + training) — install into the same environment that has PyTorch / CUDA:

```bash
pip install -r api/requirements-all.txt
```

(`requirements-all.txt` includes `api/requirements.txt` and `TokenFormer/requirements/requirements.txt`. You still need PyTorch nightly cu128 and the other Blackwell-stack deps — see the top-level [README.md](../README.md).)

Also apply DeepSpeed patches (idempotent) and prepare the base checkpoint before the first training run:

```bash
bash docker/patch-deepspeed.sh
python scripts/prepare_1_5B_weights.py
```

## Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `API_KEY` | **Yes** | — | Shared secret; must match the `X-API-Key` header. Unset → HTTP **503** on all protected routes. |
| `PORT` | No | `8000` | Listen port. |
| `PYTORCH_CUDA_ALLOC_CONF` | Recommended | — | Set to `expandable_segments:True` to prevent CUDA memory fragmentation OOM during 1.5B training. |

**Fixed layout (not configurable):**

- **Uploads** → `<repo root>/uploads/` (created as needed).
- **TokenFormer** → `<repo root>/TokenFormer/`.
- **Training subprocesses** use `sys.executable` (same interpreter as Flask).
- **Per-run scratch** → `TokenFormer/data/api_train_scratch/<run_id>/` (tokenized corpus, merged config, logs).
- **Model checkpoint** accumulates at `TokenFormer/data/active_model/checkpoints/`.

## Run

```bash
export API_KEY='your-secret'
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m api.main
```

Binds to `0.0.0.0:PORT`.

## Authentication

```http
X-API-Key: your-secret
```

| Situation | HTTP |
|-----------|------|
| Correct key | — (proceeds normally) |
| Wrong key | **401** |
| `API_KEY` not set in env | **503** |

---

## `GET /health`

Liveness probe. No authentication required.

**200 OK**
```json
{"ok": true}
```

---

## `POST /upload`

Downloads one Arweave transaction and saves it as **`{txid}.jsonl`** under `<repo>/uploads/`. Calling `/upload` again for the same txid overwrites the existing file.

### Request

**Header:** `X-API-Key` (required)

**Content-Type / body** — one of:

- `application/json` → `{"txid": "<43-char id>"}`
- `application/jsonl`, `application/json-lines`, `application/x-ndjson` → first non-empty line must be a JSON object containing `txid`
- Body optional if using query string: `POST /upload?txid=<43-char id>`

When both body and query string provide a txid, **body wins**.

**Txid rules:** exactly 43 characters, each alphanumeric, `_`, or `-`.

### Response

**200 OK**
```json
{"ok": true, "path": "/absolute/path/to/uploads/<txid>.jsonl"}
```

### Errors

| Situation | HTTP |
|-----------|------|
| Missing txid | 400 — `missing txid` |
| Invalid txid format | 400 — `invalid txid` |
| Invalid JSONL line | 400 — `invalid jsonl line` |
| JSON body not an object | 400 — `invalid json body` |
| Arweave HTTP error | 502 — `{"error": "arweave HTTP <code>"}` |
| Network / DNS failure | 502 — `{"error": "<reason>"}` |

Download timeout is **120 seconds**. Arweave `Content-Encoding: gzip` responses are transparently decompressed before writing.

---

## `POST /train`

Runs the full pipeline on **all** `*.jsonl` files currently in `<repo>/uploads/` (sorted). Streams progress as Server-Sent Events.

**Pipeline steps:**

1. **normalize** — merge all `*.jsonl` files; ensure every line is a JSON object with a `text` field
2. **preprocess** — tokenize via `TokenFormer/tools/datasets/preprocess_data.py` into mmap binaries
3. **train** — run `deepy.py train.py` with `configs/tokenformer/1-5B_train_api.yml` (100 iterations, ZeRO stage 0, bitsandbytes 8-bit Adam, fp16)

**Single-flight:** only one run at a time. If a run is already in progress, returns `409 Conflict` immediately (not streamed):

```json
{"error": "training already in progress"}
```

**Response:** `text/event-stream`. Use `curl -N` or `EventSource` so chunks arrive as produced. Client disconnect does **not** kill the child processes.

### SSE event types

| `event` | `data` keys | Meaning |
|---------|-------------|---------|
| `phase` | `step`, plus step-specific fields | Lifecycle marker: `start`, `normalize`, `preprocess`, `train` |
| `log` | `source` (`"preprocess"` or `"train"`), `line` | One line of subprocess stdout/stderr |
| `error` | `message`, optional `code` (subprocess exit code) | Failure description |
| `done` | `ok` (bool), on success: `run_id`, `data_path`, `run_dir` | Stream complete |

### Normalization rules

For each non-empty line across all uploads (sorted by filename):

- Parse as JSON. If the result is an object with a non-empty string `text` field → write it as-is.
- Otherwise → write `{"text": <json.dumps(parsed)>}` (or `{"text": <raw line>}` if not valid JSON).

### Example

```bash
# Upload data
curl -sS -X POST http://localhost:8000/upload \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"txid":"YOUR_43_CHAR_ARWEAVE_TRANSACTION_ID"}'

# Train (streams SSE)
curl -N -sS -X POST http://localhost:8000/train \
  -H "X-API-Key: $API_KEY"
```

Expected SSE stream:

```
event: phase
data: {"step": "start", "run_id": "...", ...}

event: phase
data: {"step": "normalize", "files_read": 1, "lines_written": 42, ...}

event: phase
data: {"step": "preprocess", ...}

event: log
data: {"source": "preprocess", "line": "..."}

event: phase
data: {"step": "train", ...}

event: log
data: {"source": "train", "line": "iteration 1/100 ..."}

... (100 iterations) ...

event: done
data: {"ok": true, "run_id": "...", "run_dir": "..."}
```

---

## `POST /wipe`

Deletes **all files** in `<repo>/uploads/`. Use this to clear previously uploaded data before starting a fresh training run.

**Blocked if training is in progress** → `409 Conflict`:

```json
{"error": "training in progress, cannot wipe"}
```

### Response

**200 OK**
```json
{"ok": true, "removed": ["abc123...jsonl", "def456...jsonl"]}
```

`removed` lists the filenames (not full paths) that were deleted. Empty list if the directory was already empty.

### Example

```bash
curl -sS -X POST http://localhost:8000/wipe \
  -H "X-API-Key: $API_KEY"
```
