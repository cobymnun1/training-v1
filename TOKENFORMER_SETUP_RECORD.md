# TokenFormer Setup Record

Record of changes made to get TokenFormer running on Ubuntu with RTX 5090 (Blackwell).

**Date:** 2026-02-24  
**Status:** Verified working (eval completed successfully)

---

## Environment

| Component | Version |
|-----------|---------|
| **OS** | Ubuntu (latest) |
| **GPU** | NVIDIA GeForce RTX 5090 (Blackwell, sm_120) |
| **Driver** | 590.48.01 |
| **Conda env** | TokenFormer310 (Python 3.10) |
| **PyTorch** | 2.12.0.dev20260224+cu128 (nightly) |
| **CUDA Toolkit** | 12.8 (for building Apex) |
| **Flash-attn** | 2.8.3 (pre-built wheel) |
| **Transformers** | ≥4.45.0 (upgraded from 4.36.0 for peft compatibility) |

---

## Changes Made

### 1. DeepSpeed / DeeperSpeed PyTorch 2.12 Compatibility Patch

**File modified:**  
`$CONDA_PREFIX/lib/python3.10/site-packages/deepspeed/elasticity/elastic_agent.py`

With `TokenFormer310` active, full path:  
`/home/coby/anaconda3/envs/TokenFormer310/lib/python3.10/site-packages/deepspeed/elasticity/elastic_agent.py`

**Reason:** PyTorch 2.12 removed `log` and `_get_socket_with_port` from `torch.distributed.elastic.agent.server.api`, causing `ImportError` when loading DeepSpeed.

**Original (line 9):**
```python
from torch.distributed.elastic.agent.server.api import log, _get_socket_with_port
```

**Replacement:**
```python
from torch.distributed.elastic.utils import get_socket_with_port
import logging
log = logging.getLogger("torch.distributed.elastic.agent.server.api")
```

**Usage change (line ~46):**
```python
# Before:
sock = _get_socket_with_port()

# After:
sock = get_socket_with_port()
```

### 2. Transformers Upgrade (peft / lm_eval compatibility)

**Reason:** `peft` (pulled in by `lm_eval`) requires `EncoderDecoderCache` from transformers, which was added in transformers 4.45+. TokenFormer pins `transformers==4.36.0`, which lacks it.

**Fix:**
```bash
pip install "transformers>=4.45.0"
```

---

## Setup Steps (No Project File Edits)

1. **Python 3.10** – TokenFormer’s Python 3.8 env is incompatible with PyTorch cu128; use `TokenFormer310` with Python 3.10.

2. **PyTorch nightly cu128:**
   ```bash
   pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
   ```

3. **CUDA Toolkit 12.8** – Required for building Apex. Install via NVIDIA repo for your Ubuntu version.

4. **Base requirements:**
   ```bash
   pip install -r TokenFormer/requirements/requirements.txt
   ```

5. **Flash-attn 2.8.3** – Use pre-built wheel (avoids Blackwell build freeze):
   ```bash
   pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3%2Bcu128torch2.10-cp310-cp310-linux_x86_64.whl
   ```

6. **NVIDIA Apex** – Build from source (requires CUDA_HOME set):
   ```bash
   export PATH=/usr/local/cuda-12.8/bin:$PATH
   export CUDA_HOME=/usr/local/cuda-12.8
   git clone https://github.com/NVIDIA/apex && cd apex
   pip install -v --no-cache-dir --no-build-isolation \
     --config-settings "--build-option=--cpp_ext" \
     --config-settings "--build-option=--cuda_ext" ./
   ```

7. **Transformers upgrade:**
   ```bash
   pip install "transformers>=4.45.0"
   ```

8. **Tokenizer** – Download GPT-NeoX 20B tokenizer:
   ```bash
   cd TokenFormer
   python -c "
   from transformers import AutoTokenizer
   AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b').save_pretrained('.')
   "
   ```

9. **Checkpoint** (for eval) – Download 150M model:
   ```bash
   mkdir -p TokenFormer-150M
   huggingface-cli download Haiyang-W/TokenFormer-150M pytorch_model.bin --local-dir TokenFormer-150M
   ```

---

## Reapplying the DeepSpeed Patch

If the conda environment is recreated or DeepSpeed is reinstalled, reapply the patch:

1. Locate the file:
   ```bash
   python -c "import deepspeed, os; print(os.path.join(os.path.dirname(deepspeed.__file__), 'elasticity', 'elastic_agent.py'))"
   ```

2. Edit the file and apply the changes described in section 1 above.

---

## Verification

**Quick import test:**
```bash
conda activate TokenFormer310
cd TokenFormer
python -c "import deepy; print('deepy OK')"
```

**Full eval test:**
```bash
conda activate TokenFormer310
export PATH=/usr/local/cuda-12.8/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.8
cd TokenFormer
CUDA_VISIBLE_DEVICES=0 python ./deepy.py eval.py -d configs tokenformer/150M_eval.yml --eval_tasks lambada_openai
```

**Expected result:** LAMBADA accuracy ~45%, perplexity ~16. Process exits successfully.

---

## Known Issues / Notes

- **Blackwell (RTX 5090):** PyTorch nightly cu128 required. Official flash-attn does not support Blackwell; use pre-built wheel from mjun0812.
- **Apex build:** If build freezes (OOM), try `MAX_JOBS=1 pip install ...`.
- **lm_eval warnings:** "Some tasks could not be loaded due to missing dependencies" is normal; lambada_openai works.
