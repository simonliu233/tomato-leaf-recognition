"""Install the project dependencies for the CPU or the first visible CUDA device."""

import argparse
import ctypes
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTORCH_INDEX = "https://download.pytorch.org/whl"
COMPUTE_CAPABILITY_MAJOR = 75
COMPUTE_CAPABILITY_MINOR = 76


def detect_cuda():
    """Read the CUDA driver version and compute capability of logical device 0."""
    try:
        if sys.platform == "win32":
            driver = ctypes.WinDLL("nvcuda.dll")
        elif sys.platform == "linux":
            driver = ctypes.CDLL("libcuda.so.1")
        else:
            return None

        version = ctypes.c_int()
        device = ctypes.c_int()
        major = ctypes.c_int()
        minor = ctypes.c_int()
        if (driver.cuInit(0)
                or driver.cuDeviceGet(ctypes.byref(device), 0)
                or driver.cuDriverGetVersion(ctypes.byref(version))
                or driver.cuDeviceGetAttribute(ctypes.byref(major), COMPUTE_CAPABILITY_MAJOR, device)
                or driver.cuDeviceGetAttribute(ctypes.byref(minor), COMPUTE_CAPABILITY_MINOR, device)):
            return None
    except (OSError, AttributeError):
        return None

    return version.value, (major.value, minor.value)


def torch_backend(cuda):
    if cuda is None:
        return "cpu"
    version, capability = cuda
    if version >= 13000 and capability >= (7, 5):
        return "cu130"
    if version >= 12080 and capability >= (10, 0):
        return "cu128"
    if (5, 0) <= capability < (10, 0):
        if version >= 12060:
            return "cu126"
        if version >= 11080 and sys.version_info < (3, 14):
            return "cu118"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Install CPU PyTorch explicitly")
    parser.add_argument("--constraints", type=Path, help="Pin dependencies to a tested environment")
    args = parser.parse_args()

    cuda = None if args.cpu else detect_cuda()
    backend = torch_backend(cuda)
    if cuda is not None:
        version, (major, minor) = cuda
        print(f"The driver supports CUDA {version // 1000}.{version % 1000 // 10}. "
              f"GPU compute capability is {major}.{minor}.", flush=True)
    print(f"Installing PyTorch build: {backend}", flush=True)

    # Match the versions published together on the selected PyTorch index.
    # The exact build suffix also switches an existing CPU-only virtual environment.
    torch_version, vision_version = {
        "cu118": ("2.7.1", "0.22.1"),
        "cu128": ("2.11.0", "0.26.0"),
    }.get(backend, ("2.14.1", "0.29.1"))
    suffix = "" if sys.platform == "darwin" else f"+{backend}"
    command = [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt"),
               "--extra-index-url", f"{PYTORCH_INDEX}/{backend}",
               f"torch=={torch_version}{suffix}", f"torchvision=={vision_version}{suffix}"]
    if args.constraints is not None:
        command += ["--constraint", str(args.constraints.resolve())]
    subprocess.run(command, check=True)

    device = "cpu" if backend == "cpu" else "cuda"
    subprocess.run(
        [sys.executable, "-B", "-c",
         f"from model_training.engine import select_device; select_device({device!r})"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
