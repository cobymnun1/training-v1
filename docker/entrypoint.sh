#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${API_KEY:-}" ]]; then
  echo "ERROR: API_KEY must be set (e.g. docker run -e API_KEY=your-secret ...)" >&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p /app/uploads
cd /app
exec python3 -m api.main
