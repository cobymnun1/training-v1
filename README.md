# Provenant v1 — TokenFormer API

This repository provides a **Flask training API** built on top of **[TokenFormer](TokenFormer/)** (a GPT-NeoX–based language model with tokenized parameters). It is tuned for single-GPU fine-tuning on **NVIDIA Blackwell (RTX 5090 / H200)** hardware.

The API accepts Arweave transaction IDs via `POST /upload`, then runs the full normalize → preprocess → train pipeline via `POST /train`, streaming progress as Server-Sent Events.

Upstream paper: [TokenFormer on arXiv](https://arxiv.org/abs/2410.23168) — weights: [HuggingFace Haiyang-W](https://huggingface.co/Haiyang-W).

---

## Documentation

| Document | Purpose |
|----------|---------|
| **[TOKENFORMER_SETUP_RECORD.md](TOKENFORMER_SETUP_RECORD.md)** | Full Blackwell stack: PyTorch nightly, flash-attn wheel, Apex, DeepSpeed patches, transformers pin |
| **[api/README.md](api/README.md)** | API endpoint reference (`/upload`, `/train`, `/wipe`) |
| **[TokenFormer/README.md](TokenFormer/README.md)** | Upstream install, training, eval, datasets |

---

## Prerequisites

- **Conda env:** `TokenFormer310` (Python 3.10 — PyTorch cu128 wheels require 3.10)
- **GPU driver:** 590+ with CUDA 12.8 runtime (Blackwell-compatible)
- **CUDA toolkit 12.8:** needed to build NVIDIA Apex (`nvcc`, `CUDA_HOME`)
- **DeepSpeed patches** (applied by `docker/patch-deepspeed.sh`):
  - `elastic_agent.py` — PyTorch 2.12+ compat
  - `torch_checkpoint_engine.py` — `weights_only=False` for PyTorch 2.6+ checkpoint loads
- **`transformers>=4.45.0`** — fixes `lm_eval` / `peft` import errors
- **`bitsandbytes`** — required for the 8-bit Adam optimizer used in the 1.5B config

Full install instructions are in [TOKENFORMER_SETUP_RECORD.md](TOKENFORMER_SETUP_RECORD.md).

---

## Quick start (local, no Docker)

```bash
conda activate TokenFormer310
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
```

Apply DeepSpeed patches (idempotent, safe to re-run):

```bash
bash docker/patch-deepspeed.sh
```

Prepare the 1.5B base checkpoint (downloads ~6 GB from HuggingFace once):

```bash
python scripts/prepare_1_5B_weights.py
```

Start the API:

```bash
export API_KEY='your-secret'
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m api.main
```

Upload a JSONL file from Arweave, then train:

```bash
curl -sS -X POST http://localhost:8000/upload \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"txid":"<43-char-arweave-txid>"}'

curl -N -sS -X POST http://localhost:8000/train \
  -H "X-API-Key: $API_KEY"
```

To wipe uploaded files before the next training run:

```bash
curl -sS -X POST http://localhost:8000/wipe \
  -H "X-API-Key: $API_KEY"
```

See [api/README.md](api/README.md) for the full endpoint reference.

---

## Training config

The API trains using `TokenFormer/configs/tokenformer/1-5B_train_api.yml`:

| Setting | Value |
|---------|-------|
| Architecture | 1.5B params, 40 layers, hidden 1536, 16 heads |
| Precision | fp16 |
| Optimizer | Adam via `bitsandbytes` 8-bit (reduces optimizer memory ~75%) |
| ZeRO stage | 0 (appropriate for single GPU — stage 1 causes ~6 GB overhead with no benefit) |
| Activation checkpointing | Every layer (`checkpoint_num_layers: 1`, `partition_activations: true`) |
| Batch | micro_batch=1, gradient_accumulation=8 → effective batch 8 |
| Iterations | 100 per API call |
| VRAM | ~30 GB on RTX 5090 (32 GB); requires `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

Per-run scratch data (tokenized corpus, run config, logs) lands under `TokenFormer/data/api_train_scratch/<run_id>/`. The evolving model checkpoint accumulates at `TokenFormer/data/active_model/checkpoints/`.

---

## Docker

Single image: **CUDA 12.8 devel**, **PyTorch nightly cu128**, prebuilt **flash-attn** wheel, **Apex**, both DeepSpeed patches, **`bitsandbytes`**, then the Flask API. First build takes **30–60+ minutes**.

**Host requirement:** [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) with a driver supporting CUDA 12.8 (Blackwell 590+).

**Build**

```bash
docker build -t provenant-v1:latest .
```

Optional build args:

| Build-arg | Default |
|-----------|---------|
| `TORCH_INDEX_URL` | `https://download.pytorch.org/whl/nightly/cu128` |
| `FLASH_ATTN_WHEEL_URL` | mjun0812 `flash_attn` 2.8.3+cu128 cp310 wheel (see Dockerfile) |
| `HF_TOKEN` | empty (public HuggingFace download) |

**Run**

```bash
docker run --gpus all \
  -e API_KEY='your-secret' \
  -p 8000:8000 \
  -v provenant_uploads:/app/uploads \
  provenant-v1:latest
```

**Compose**

```bash
export API_KEY='your-secret'
docker compose up --build
```

Notes:
- `API_KEY` is required — the container exits immediately if unset.
- `GET /health` requires no auth (used by Docker `HEALTHCHECK` and load balancers).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set automatically by `docker/entrypoint.sh` and `docker-compose.yml`.
- `/app/uploads` is a named volume so uploaded files persist across restarts.
- If the flash-attn wheel URL 404s after a PyTorch nightly bump, pass a fresh `FLASH_ATTN_WHEEL_URL` build arg.

---

## Repository layout

```
.
├── README.md
├── Dockerfile                        # Blackwell-first image
├── docker-compose.yml
├── docker/
│   ├── entrypoint.sh                 # Sets PYTORCH_CUDA_ALLOC_CONF, starts Flask
│   └── patch-deepspeed.sh            # Idempotent DeepSpeed patches (2 locations)
├── api/
│   ├── main.py                       # Flask app: /health, /upload, /train, /wipe
│   ├── train_pipeline.py             # normalize, preprocess, train helpers
│   ├── requirements.txt              # Flask-only deps
│   └── requirements-all.txt          # Flask + TokenFormer deps
├── scripts/
│   └── prepare_1_5B_weights.py       # Download & convert HF weights to DeepSpeed format
├── TokenFormer/                      # GPT-NeoX + TokenFormer source
│   ├── configs/tokenformer/
│   │   └── 1-5B_train_api.yml        # API training config (1.5B, ZeRO-0, bnb Adam)
│   ├── deepy.py                      # Training/eval launcher
│   └── ...
├── TOKENFORMER_SETUP_RECORD.md       # Full Blackwell env reproducibility notes
└── cudatest.py                       # Quick CUDA/PyTorch sanity check
```

---

## License

TokenFormer and all bundled dependencies retain their original licenses. See `TokenFormer/LICENSE` and upstream repositories.
