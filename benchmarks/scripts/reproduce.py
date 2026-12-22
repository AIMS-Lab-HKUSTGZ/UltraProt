"""Reproduce Main Figures 2-5 source-data tables and Fig. 4e structural renders."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCHMARKS_DIR = HERE.parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = BENCHMARKS_DIR / "data"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "benchmarks"

PACKAGES = ["numpy==2.4.6", "pymol-open-source==3.2.0a0.post5918"]
MIN_NUMPY_VERSION = (1, 23, 5)
PANELS = (
    "4e 2ab 5c 3b 5e 3a 2cd 2e 2f 2g 2h 2i 3cd 3ef 4ab 4c 4d 4f 4g 5ab 5d 5f 5g".split()
)
EXPECTED = {2: (15, 0), 3: (7, 0), 4: (19, 9), 5: (18, 0)}


def parse_numpy_version(version_text: str) -> tuple[int, int, int] | None:
    """Parse a NumPy version string into a (major, minor, patch) integer tuple."""
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", version_text)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def normalize_panels(raw_panels: list[str] | None, skip_pymol: bool) -> list[str]:
    """Resolve optional --only selections against PANELS in deterministic order."""
    if not raw_panels:
        selected = list(PANELS)
    else:
        known = set(PANELS)
        requested = set()
        unknown = []
        for item in raw_panels:
            token = item[3:] if item.startswith("Fig") else item
            if token in known:
                requested.add(token)
            else:
                unknown.append(item)
        if unknown:
            raise SystemExit(
                f"Unknown panel(s): {', '.join(unknown)}. Valid panels: {', '.join(PANELS)}"
            )
        selected = [p for p in PANELS if p in requested]
    if skip_pymol:
        selected = [p for p in selected if p != "4e"]
    return selected


def verify_fig4e_inputs(data_dir: Path = DATA_DIR) -> int:
    """Verify Fig. 4e PDB SHA-256 digests and atom counts without requiring PyMOL."""
    fig4e_dir = data_dir / "Fig4e"
    with (fig4e_dir / "models.csv").open(encoding="utf-8-sig", newline="") as f:
        models = list(csv.DictReader(f))
    if not models:
        raise RuntimeError(f"No model rows found in {fig4e_dir / 'models.csv'}")
    for model in models:
        pdb_path = fig4e_dir / f"{model['candidate']}.pdb"
        if not pdb_path.is_file():
            raise RuntimeError(f"Missing PDB file: {pdb_path}")
        digest = hashlib.sha256(pdb_path.read_bytes()).hexdigest()
        if digest != model["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {pdb_path.name}")
        atoms = sum(
            line.startswith(("ATOM  ", "HETATM"))
            for line in pdb_path.read_text(encoding="utf-8").splitlines()
        )
        if atoms != int(model["atoms"]):
            raise RuntimeError(
                f"Atom count mismatch for {pdb_path.name}: {atoms} != {model['atoms']}"
            )
    return len(models)


def ensure_isolated_environment(base: Path) -> Path:
    """Provision an isolated Python runtime with pinned NumPy and PyMOL."""
    local_uv = REPO_ROOT / ".ultraprot" / ("uv.exe" if os.name == "nt" else "uv")
    uv = shutil.which("uv") or (str(local_uv) if local_uv.is_file() else None)
    version = "3.11" if uv else f"{sys.version_info.major}.{sys.version_info.minor}"
    env = base / f".runtime-{version}"
    exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not exe.is_file():
        if uv:
            subprocess.run([uv, "venv", "--python", version, str(env)], check=True)
        else:
            if sys.version_info < (3, 11):
                raise SystemExit(
                    "Install Python 3.11+ or uv to prepare the isolated PyMOL runtime "
                    "(or pass --skip-pymol to run the 22 tabular scripts only)."
                )
            subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)

    probe = (
        "from importlib.metadata import version; import numpy, pymol2; "
        "print([version(p) for p in ('numpy', 'pymol-open-source')])"
    )
    expected_versions = str([pkg.split("==")[1] for pkg in PACKAGES])

    def ready() -> bool:
        result = subprocess.run(
            [str(exe), "-I", "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0 and result.stdout.strip() == expected_versions

    if not ready():
        install = (
            [uv, "pip", "install", "--python", str(exe)]
            if uv
            else [str(exe), "-I", "-m", "pip", "install"]
        )
        subprocess.run(install + ["--only-binary=:all:", *PACKAGES], check=True)
        if not ready():
            raise SystemExit(f"NumPy/PyMOL verification failed in {env}")
    return exe


def find_statistics_python(fallback: Path | None) -> Path:
    """Select an existing Python >= NumPy 1.23.5 environment to avoid altering UltraProt."""
    candidates = [Path(sys.executable)]
    for env in [REPO_ROOT / ".venv", *sorted((REPO_ROOT / ".ultraprot").glob("env-*"))]:
        candidates.append(
            env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
    seen: set[Path] = set()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        probe = subprocess.run(
            [str(candidate), "-I", "-B", "-c", "import numpy as np; print(np.__version__)"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            raw_ver = probe.stdout.strip()
            parsed = parse_numpy_version(raw_ver)
            if parsed is not None and parsed >= MIN_NUMPY_VERSION:
                print(f"Statistics: {candidate} (NumPy {raw_ver})", flush=True)
                return candidate
    if fallback is not None:
        print("Statistics: using isolated benchmark runtime", flush=True)
        return fallback
    raise SystemExit(
        "No Python environment with NumPy >= 1.23.5 was found. "
        "Activate the UltraProt environment, install NumPy, or omit --skip-pymol."
    )


def run_panel(panel: str, exe: Path, folder: Path) -> None:
    """Execute one panel script inside its figure output folder."""
    start = time.perf_counter()
    name = f"Fig{panel}"
    result = subprocess.run(
        [str(exe), "-I", "-B", str(HERE / f"{name}.py")],
        cwd=folder / name[:4],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{name} failed\n{result.stdout}\n{result.stderr}")
    print(f"{name:8} {time.perf_counter() - start:6.2f} s", flush=True)


def validate_outputs(
    folder: Path, selected_panels: list[str], full_run: bool, skip_pymol: bool
) -> tuple[int, int]:
    """Validate generated CSV tables and PNG renders; return (csv_count, png_count)."""
    total_csv = 0
    total_png = 0
    active_figs = sorted({int(p[0]) for p in selected_panels})

    for figure in active_figs:
        fig_dir = folder / f"Fig{figure}"
        tables = sorted(fig_dir.glob("*.csv"))
        images = sorted(fig_dir.glob("*.png"))
        total_csv += len(tables)
        total_png += len(images)

        if full_run:
            exp_csv, exp_png = EXPECTED[figure]
            if skip_pymol and figure == 4:
                exp_png = 0
            if (len(tables), len(images)) != (exp_csv, exp_png):
                raise RuntimeError(
                    f"Unexpected output count for Fig. {figure}: "
                    f"got ({len(tables)} CSV, {len(images)} PNG), "
                    f"expected ({exp_csv} CSV, {exp_png} PNG)"
                )

        for path in tables:
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                first = next(reader, [])
                if not header or len(first) != len(header):
                    raise RuntimeError(f"Empty or malformed table: {path}")
        for path in images:
            with path.open("rb") as f:
                if f.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError(f"Invalid PNG header: {path}")

    return total_csv, total_png


def main(argv: list[str] | None = None) -> int:
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Base output directory (default: outputs/benchmarks).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of parallel worker threads (default: up to 4).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="PANEL",
        help="Optional subset of panels to run (e.g., 2ab 5e or Fig2ab Fig5e).",
    )
    parser.add_argument(
        "--skip-pymol",
        action="store_true",
        help="Skip Fig. 4e PyMOL rendering (offline-friendly; still verifies PDB SHA-256).",
    )
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Run all selected scripts inside the isolated pinned benchmark runtime.",
    )
    args = parser.parse_args(argv)

    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.isolated and args.skip_pymol:
        parser.error("--isolated and --skip-pymol cannot be combined")

    selected = normalize_panels(args.only, skip_pymol=args.skip_pymol)
    if not selected:
        raise SystemExit("No panels selected to run.")
    full_run = args.only is None
    needs_pymol = "4e" in selected

    base = args.output.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    print("Preparing runtime...", flush=True)

    renderer: Path | None = None
    if needs_pymol or args.isolated:
        renderer = ensure_isolated_environment(base)
        print(f"PyMOL runtime: {renderer}", flush=True)
    else:
        n_pdbs = verify_fig4e_inputs()
        print(
            f"Fig4e: skipped PyMOL rendering (verified {n_pdbs} PDB SHA-256 digests and atom counts)",
            flush=True,
        )

    if args.isolated:
        assert renderer is not None
        stats_exe = renderer
        print("Statistics: using isolated benchmark runtime (--isolated)", flush=True)
    else:
        stats_exe = find_statistics_python(renderer)

    ready = time.perf_counter()
    print(
        f"Runtime ready in {ready - start:.2f} s. Running {len(selected)} script(s).",
        flush=True,
    )

    folder = Path(tempfile.mkdtemp(prefix=".running-", dir=base))
    for figure in sorted({int(p[0]) for p in selected}):
        (folder / f"Fig{figure}").mkdir()

    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(
                    run_panel,
                    panel,
                    renderer if panel == "4e" else stats_exe,
                    folder,
                )
                for panel in selected
            ]
            for task in as_completed(futures):
                task.result()
        n_csv, n_png = validate_outputs(
            folder, selected, full_run=full_run, skip_pymol=args.skip_pymol
        )
        dest = base / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        folder.rename(dest)
    except BaseException:
        print(f"Incomplete run saved in {folder}", file=sys.stderr)
        raise

    end = time.perf_counter()
    print(
        f"{n_csv} CSV files and {n_png} PNG files verified. "
        f"Analysis {end - ready:.2f} s. Total {end - start:.2f} s."
    )
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
