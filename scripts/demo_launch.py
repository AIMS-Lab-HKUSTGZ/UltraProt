"""Set up the local demo and check a fresh run. Only the standard library is needed here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".ultraprot"
WINDOWS = os.name == "nt"
UV = STATE / ("uv.exe" if WINDOWS else "uv")
WEIGHTS = ROOT / "weights"
LOCK = ROOT / "examples" / "requirements-macos.txt"
REQUIREMENTS = ROOT / "requirements.txt"


def gpu_build(device):
    """Choose the Torch distribution. PyTorch will check the actual device at runtime."""
    if sys.platform == "darwin":
        if device.startswith("cuda"):
            raise ValueError("CUDA is unavailable on macOS. Use --device mps or --device cpu.")
        return "mac"
    if device == "mps":
        raise ValueError("Apple MPS requires macOS. Try --device cpu or --device cuda.")
    if device == "cpu" or (device == "auto" and os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")):
        return "cpu"
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            status = subprocess.run([smi], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, errors="replace", timeout=10)
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", status.stdout)
            if status.returncode == 0 and m:
                version = tuple(map(int, m.groups()))
                if version >= (12, 8):
                    return "cu128"
                if version >= (12, 0):
                    return "cu126"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "cu128" if device.startswith("cuda") else "cpu"


def run(*args):
    subprocess.run([str(x) for x in args], check=True, cwd=ROOT)


def setup(backend, offline):
    env = STATE / ("env-" + backend)
    python = env / ("Scripts/python.exe" if WINDOWS else "bin/python")
    marker = env / "demo-ready"
    digest = hashlib.sha256(LOCK.read_bytes() + REQUIREMENTS.read_bytes() +
                            str((sys.version_info[:3], backend, ROOT)).encode()).hexdigest()
    if python.is_file() and marker.exists() and marker.read_text().strip() == digest:
        print("[Setup] Reusing verified environment:", env.name)
        run(UV, "pip", "check", "--offline", "--python", python)
        return python
    if offline:
        raise ValueError(f"Run online once to prepare the {backend} environment.")
    if not python.is_file():
        run(UV, "venv", "--no-config", "--no-project", "--python", sys.executable, env)
    print(f"[Setup] Installing the {backend} dependencies locally.")
    args = ["pip", "install", "--no-config", "--python", python]
    if backend == "mac":
        args += ["-r", LOCK]
    else:
        # The pins constrain the shared packages. uv resolves platform-specific transitive dependencies.
        args += ["--torch-backend", backend, "-r", REQUIREMENTS, "-c", LOCK]
    run(UV, *args)
    run(UV, "pip", "check", "--offline", "--python", python)
    marker.write_text(digest + "\n")
    return python


def timed(fn, *args):
    start = time.monotonic()
    result = fn(*args)
    return result, round(time.monotonic() - start, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--offline", action="store_true", help="Require an existing local environment and weights.")
    args = parser.parse_args()
    if not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", args.device):
        parser.error("Choose auto, cpu, mps, cuda or cuda:N")
    t0 = time.monotonic()
    os.environ.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
                      HF_HOME=str(STATE / "hf"), HF_HUB_OFFLINE="1", MPLCONFIGDIR=str(STATE / "mpl"),
                      UV_CACHE_DIR=str(STATE / "cache"), UV_PYTHON_INSTALL_DIR=str(STATE / "python"),
                      UV_NO_CONFIG="1", UV_NO_PROGRESS="1", UV_HTTP_TIMEOUT="180", UV_HTTP_RETRIES="5")
    os.environ.pop("PYTHONPATH", None)
    os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
    if args.offline:
        os.environ["UV_OFFLINE"] = "1"
    backend = gpu_build(args.device)
    print(f"π-UltraProt   |   {platform.system()} {platform.machine()}   |   Python {platform.python_version()}")
    print("[Setup] Checking the environment and all four pretrained checkpoints.")
    with ThreadPoolExecutor(max_workers=1) as pool:
        weights = pool.submit(timed, run, sys.executable, "-u", "scripts/demo_weights.py", WEIGHTS,
                              *(["--offline"] if args.offline else []))
        python, install_seconds = timed(setup, backend, args.offline)
        _, weights_seconds = weights.result()
    print(f"[Setup] Environment {install_seconds:.1f} s, weights {weights_seconds:.1f} s (in parallel).")
    dest = ROOT / "outputs"
    dest.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=time.strftime("demo_%Y%m%d_%H%M%S_"), dir=dest))
    print("[Run] Writing fresh results to", output)
    options = [] if args.device == "auto" else ["--device", args.device]
    _, runtime = timed(run, python, "scripts/run_demo.py", "--weights-dir", WEIGHTS,
                       "--output-dir", output, *options)
    run(sys.executable, "scripts/verify_demo.py", output)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    receipt = {"system": platform.system(), "arch": platform.machine(), "python": platform.python_version(),
               "device_requested": args.device, "device": summary["device"], "gpu_name": summary["gpu_name"],
               "offline": args.offline, "environment_seconds": install_seconds,
               "checkpoint_seconds": weights_seconds, "demo_process_seconds": runtime,
               "after_bootstrap_seconds": round(time.monotonic() - t0, 3)}
    if "ULTRAPROT_START" in os.environ:
        receipt["launch_to_verification_seconds_approx"] = int(time.time()) - int(os.environ["ULTRAPROT_START"])
    (output / "timing.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Demo including Python startup: {runtime:.1f} s. Results: {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Demo stopped: {exc}", file=sys.stderr)
        sys.exit(1)
