# verify_blackwell.py - run this first
import subprocess
import sys

def check(name, fn):
    try:
        result = fn()
        print(f"✓ {name}: {result}")
        return True
    except Exception as e:
        print(f"✗ {name}: {e}")
        return False

# Driver
check("NVIDIA Driver", lambda: subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "-o=csv,noheader"]).decode().strip())

# PyTorch + CUDA
import torch
check("PyTorch", lambda: torch.__version__)
check("CUDA available", lambda: str(torch.cuda.is_available()))
if torch.cuda.is_available():
    check("GPU name", lambda: torch.cuda.get_device_name(0))
    check("Compute capability", lambda: str(torch.cuda.get_device_capability(0)))
    # sm_120 = (12, 0)
    cap = torch.cuda.get_device_capability(0)
    if cap >= (12, 0):
        print("  → Blackwell detected (sm_120)")
