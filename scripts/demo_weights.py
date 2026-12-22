#!/usr/bin/env python3
"""Fetch the four public demo checkpoints and verify them before use."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from .download_weights import EXPECTED_SHA256, sha256_file
else:
    from download_weights import EXPECTED_SHA256, sha256_file

REVISION = "fb0c1e17abbbd0df680683c87338aea15fc5f0e7"
BASE_URL = f"https://huggingface.co/PanLiu/UltraProt/resolve/{REVISION}"
SIZES = {
    "ultraprot_pretrain.pt": 1_062_802_481,
    "ultraprot_intensity.pt": 347_454_648,
    "ultraprot_rt.pt": 345_481_427,
    "ultraprot_ccs.pt": 345_481_707,
}
CHUNK = 16 * 1024 * 1024
CURL = "curl.exe" if os.name == "nt" else "curl"


class NoRanges(Exception):
    """The endpoint ignored the Range header."""


def fetch(url: str, dest: Path, size: int, start: int | None = None) -> None:
    """Resume a byte range. A whole-file request always starts from zero."""
    temp = dest.with_suffix(".partial")
    ranged = start is not None
    for attempt in range(6 if ranged else 3):
        done = dest.stat().st_size if dest.exists() else 0
        if done == size:
            return
        if done > size or not ranged:
            dest.unlink(missing_ok=True)
            done = 0
        args = [CURL, "-q", "-fsL", "--proto", "=https", "--connect-timeout", "20",
                "--speed-limit", "1024", "--speed-time", "45", "--max-time",
                "120" if ranged else "3600", "--max-filesize", str(size - done),
                "--write-out", "%{http_code}", "--output", str(temp)]
        if ranged:
            args += ["--range", f"{start + done}-{start + size - 1}"]
        temp.unlink(missing_ok=True)
        response = subprocess.run([*args, url], stdout=subprocess.PIPE)
        status = response.stdout.strip()
        try:
            if ranged and status in (b"200", b"416"):
                raise NoRanges
            # Keep partial data after a timeout only for a real HTTP 206.
            if (status == (b"206" if ranged else b"200")
                    and temp.exists() and temp.stat().st_size <= size - done):
                if done:
                    with temp.open("rb") as src, dest.open("ab") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)
                else:
                    temp.replace(dest)
                if dest.stat().st_size == size:
                    return
        finally:
            temp.unlink(missing_ok=True)
        time.sleep(min(10, 2 ** attempt))
    raise RuntimeError(f"Download failed for {url.rsplit('/', 1)[1]} "
                       f"(HTTP {status.decode('ascii', 'replace')}, curl {response.returncode}). "
                       "Check the connection and rerun to resume.")


def checkpoint(target: Path, *, offline: bool = False) -> None:
    name = target.name
    digest, size = EXPECTED_SHA256[name], SIZES[name]
    if target.is_file() and target.stat().st_size == size and sha256_file(target) == digest:
        print(f"  Verified local {name}", flush=True)
        return
    if offline:
        raise RuntimeError(f"{name} is missing or failed integrity checks. Run once online to repair it.")
    print(f"  Downloading {name} ({size / 1e6:.1f} MB)", flush=True)
    url = f"{BASE_URL}/{name}"
    scratch = target.parent / f".{name}.{digest[:12]}"
    scratch.mkdir(exist_ok=True)
    staging = scratch / "assembled.pt"
    chunks = {start: scratch / f"{start}.chunk" for start in range(0, size, CHUNK)}
    pool = ThreadPoolExecutor(max_workers=8)
    try:
        tasks = [pool.submit(fetch, url, part, min(CHUNK, size - offset), offset)
                 for offset, part in chunks.items()]
        for i, task in enumerate(as_completed(tasks), 1):
            task.result()
            if i % 8 == 0 or i == len(tasks):
                print(f"    {i}/{len(tasks)} parts", flush=True)
    except NoRanges:
        whole_file = True
    else:
        whole_file = False
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if whole_file:
        print("    Range requests unavailable. Downloading the whole file.", flush=True)
        fetch(url, staging, size)
    else:
        with staging.open("wb") as out:
            for part in chunks.values():
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out, length=1024 * 1024)

    if sha256_file(staging) != digest:
        # A proxy may have served an incorrect range or a cached part may be corrupt.
        staging.unlink()
        for part in chunks.values():
            part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {name}. Discarded downloaded parts. "
                           "Rerun to download a fresh copy.")
    staging.replace(target)
    for part in chunks.values():
        part.unlink(missing_ok=True)
    if not any(scratch.iterdir()):
        scratch.rmdir()
    print(f"  Verified {name} (SHA-256 {digest[:12]}...)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights_dir", type=Path)
    parser.add_argument("--offline", action="store_true", help="Verify local checkpoints only")
    args = parser.parse_args()
    try:
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        for name in EXPECTED_SHA256:
            checkpoint(args.weights_dir / name, offline=args.offline)
    except (OSError, RuntimeError) as exc:
        print(f"Checkpoint setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
