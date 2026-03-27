"""Download TokenFormer-1.5B weights from HuggingFace and convert to DeepSpeed checkpoint format.

The NeoX training ``load`` path expects a DeepSpeed checkpoint directory
(``global_step*/mp_rank_00_model_states.pt``), but the published HF weights are
a single ``pytorch_model.bin`` state-dict file.  This script bridges the gap:

    TokenFormer/pretrained/1-5B/
        latest                              -> "global_step0"
        global_step0/
            mp_rank_00_model_states.pt      -> {"module": <state_dict>}

Idempotent: skips download/conversion when the checkpoint already exists.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ID = "Haiyang-W/TokenFormer-1-5B"
HF_FILENAME = "pytorch_model.bin"


def _resolve_output_dir() -> Path:
    """Checkpoint lands inside the TokenFormer tree so relative config paths work."""
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    return repo_root / "TokenFormer" / "pretrained" / "1-5B"


def main() -> None:
    output_dir = _resolve_output_dir()
    ds_dir = output_dir / "global_step0"
    ds_file = ds_dir / "mp_rank_00_model_states.pt"
    latest_file = output_dir / "latest"

    if ds_file.exists() and latest_file.exists():
        print(f"[prepare_1_5B] checkpoint already exists at {ds_dir}, skipping.")
        return

    # -- download --------------------------------------------------------
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is required – pip install huggingface_hub")

    hf_token = os.environ.get("HF_TOKEN") or None
    print(f"[prepare_1_5B] downloading {REPO_ID}/{HF_FILENAME} ...")
    bin_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=HF_FILENAME,
        token=hf_token,
    )
    print(f"[prepare_1_5B] downloaded to {bin_path}")

    # -- convert to DeepSpeed format -------------------------------------
    import torch

    print("[prepare_1_5B] loading state_dict ...")
    state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)

    ds_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prepare_1_5B] writing DeepSpeed checkpoint to {ds_file} ...")
    torch.save({"module": state_dict, "dp_world_size": 1}, ds_file)

    latest_file.write_text("global_step0\n")
    print("[prepare_1_5B] done.")


if __name__ == "__main__":
    main()
