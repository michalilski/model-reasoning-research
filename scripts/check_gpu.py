"""Report the Python, torch and CUDA setup of the current node."""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version

import torch


def package_version(name: str) -> str:
    """Installed version of a package, or 'not installed'."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def main() -> None:
    print(f"python {sys.version.split()[0]} on {platform.machine()}")
    print(f"torch {torch.__version__}, vllm {package_version('vllm')}")
    print(f"cuda available: {torch.cuda.is_available()}, built for: {torch.version.cuda}")
    for index in range(torch.cuda.device_count()):
        print(f"  gpu {index}: {torch.cuda.get_device_name(index)}")
    if torch.cuda.is_available():
        ones = torch.ones(2, 2, device="cuda")
        print(f"  matmul ok: {(ones @ ones).sum().item() == 8}")


if __name__ == "__main__":
    main()
