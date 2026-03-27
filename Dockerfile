# Blackwell-oriented image: CUDA 12.8 devel, PyTorch nightly cu128, flash-attn wheel, Apex, TokenFormer + Flask API.
# Build: docker build -t provenant-v1 .
# Run:  docker run --gpus all -e API_KEY=secret -p 8000:8000 -v uploads:/app/uploads provenant-v1

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
ENV PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip setuptools wheel

WORKDIR /app

COPY TokenFormer/ TokenFormer/
COPY api/ api/
COPY scripts/ scripts/
COPY apex/ /tmp/apex/
COPY docker/entrypoint.sh docker/entrypoint.sh
COPY docker/patch-deepspeed.sh docker/patch-deepspeed.sh
RUN chmod +x docker/entrypoint.sh docker/patch-deepspeed.sh

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/nightly/cu128
RUN python3 -m pip install --pre torch torchvision torchaudio \
    --index-url "${TORCH_INDEX_URL}"

RUN python3 -m pip install -r TokenFormer/requirements/requirements.txt

RUN /app/docker/patch-deepspeed.sh

ARG FLASH_ATTN_WHEEL_URL=https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3%2Bcu128torch2.10-cp310-cp310-linux_x86_64.whl
RUN python3 -m pip install "${FLASH_ATTN_WHEEL_URL}"

WORKDIR /tmp/apex
# Install Apex then delete source + build tree in the same layer (saves many GB on disk at export/unpack).
RUN MAX_JOBS=1 python3 -m pip install -v --no-cache-dir --no-build-isolation \
    --config-settings "--build-option=--cpp_ext" \
    --config-settings "--build-option=--cuda_ext" \
    ./ \
    && rm -rf /tmp/apex

WORKDIR /app

RUN python3 -m pip install "transformers>=4.45.0"

RUN python3 -m pip install bitsandbytes

RUN python3 -m pip install -r api/requirements.txt

ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}
ENV HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}

RUN if [ ! -s TokenFormer/tokenizer.json ]; then \
      python3 -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b').save_pretrained('TokenFormer')"; \
    fi

RUN python3 scripts/prepare_1_5B_weights.py

EXPOSE 8000

VOLUME /app/uploads

# Matches default PORT=8000; if you change PORT at runtime, override HEALTHCHECK.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
CMD ["/app/docker/entrypoint.sh"]
