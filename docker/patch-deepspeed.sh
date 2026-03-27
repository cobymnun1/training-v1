#!/usr/bin/env bash
# Idempotent PyTorch 2.12+ compatibility patch for DeepSpeed / DeeperSpeed elasticity.
# See TOKENFORMER_SETUP_RECORD.md §1.
#
# We must NOT `import deepspeed` here: that loads elasticity/elastic_agent.py before we can patch it.
set -euo pipefail
exec python3 <<'PY'
import pathlib
import subprocess
import sys


def site_packages_with_deepspeed() -> pathlib.Path:
    out = subprocess.check_output(
        [sys.executable, "-m", "pip", "show", "deepspeed"],
        text=True,
    )
    for line in out.splitlines():
        if line.startswith("Location:"):
            return pathlib.Path(line.split(":", 1)[1].strip())
    print("deepspeed: pip show had no Location line", file=sys.stderr)
    sys.exit(1)


root = site_packages_with_deepspeed()

# --- Patch 1: elasticity/elastic_agent.py (PyTorch 2.12 compat) ----------
f = root / "deepspeed" / "elasticity" / "elastic_agent.py"
if not f.is_file():
    print("deepspeed: missing", f, file=sys.stderr)
    sys.exit(1)

text = f.read_text(encoding="utf-8")

if "from torch.distributed.elastic.utils import get_socket_with_port" in text:
    print("deepspeed elastic_agent: already patched")
else:
    old = "from torch.distributed.elastic.agent.server.api import log, _get_socket_with_port"
    if old not in text:
        print(
            "deepspeed elastic_agent: expected import line not found; inspect",
            f,
            file=sys.stderr,
        )
        sys.exit(1)

    new = """from torch.distributed.elastic.utils import get_socket_with_port
import logging
log = logging.getLogger("torch.distributed.elastic.agent.server.api")"""
    text = text.replace(old, new, 1)
    text = text.replace("sock = _get_socket_with_port()", "sock = get_socket_with_port()", 1)
    f.write_text(text, encoding="utf-8")
    print("deepspeed elastic_agent: patched OK")

# --- Patch 2: torch_checkpoint_engine.py (weights_only for PyTorch 2.6+) -
f2 = root / "deepspeed" / "runtime" / "checkpoint_engine" / "torch_checkpoint_engine.py"
if not f2.is_file():
    print("deepspeed: missing", f2, file=sys.stderr)
    sys.exit(1)

text2 = f2.read_text(encoding="utf-8")

if "weights_only=False" in text2:
    print("deepspeed torch_checkpoint_engine: already patched")
else:
    old2 = "partition = torch.load(path, map_location=map_location)"
    if old2 not in text2:
        print(
            "deepspeed torch_checkpoint_engine: expected torch.load line not found; inspect",
            f2,
            file=sys.stderr,
        )
        sys.exit(1)
    text2 = text2.replace(old2, "partition = torch.load(path, map_location=map_location, weights_only=False)", 1)
    f2.write_text(text2, encoding="utf-8")
    print("deepspeed torch_checkpoint_engine: patched OK")
PY
