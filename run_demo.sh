#!/usr/bin/env bash
# Run from a writable checkout. All tools, Python packages and caches stay local.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"
runtime="$root/.ultraprot"
uv="$runtime/uv"
python="$runtime/bootstrap/bin/python"
offline=0
for arg in "$@"; do
    case "$arg" in
        --offline) offline=1 ;;
        -h|--help)
            echo "Usage: bash run_demo.sh [--device auto|cpu|mps|cuda|cuda:N] [--offline]"
            echo "First launch downloads uv, Python 3.11.15, dependencies and 4 official models."
            echo "Run again with --offline to require the local installation and weights."
            exit 0 ;;
    esac
done
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX UV_PYTHON UV_PROJECT_ENVIRONMENT
export PYTHONNOUSERSITE=1 PYTHONUTF8=1 UV_NO_CONFIG=1
export UV_CACHE_DIR="$runtime/cache" UV_PYTHON_INSTALL_DIR="$runtime/python"
export UV_PYTHON_BIN_DIR="$runtime/bin" UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=5
export UV_NO_PROGRESS=1
export ULTRAPROT_START="$(date +%s)"
mkdir -p "$runtime"
if [[ "$offline" == 1 && ( ! -x "$uv" || ! -x "$python" ) ]]; then
    echo "Offline setup is missing. Run bash run_demo.sh once with network access." >&2
    exit 1
fi
if [[ ! -x "$uv" ]]; then
    # Pinned official PyPI wheels. Verify the archive before extracting the uv executable.
    case "$(uname -s)-$(uname -m)" in
        Darwin-arm64)
            url="https://files.pythonhosted.org/packages/fa/37/f64decba47d7afaace3f238aa4a416dca947bd0a1a9b534c3a0f179e1016/uv-0.11.11-py3-none-macosx_11_0_arm64.whl"
            expected="6eec6ad051e6e5d922cd547b9f7b09a7f821597ae01900a6f01b0a01317e5fd0" ;;
        Linux-x86_64)
            url="https://files.pythonhosted.org/packages/4c/f8/a5d5bac297b1379719050788c6b852c6b3eefcb1e82d8465ed22c10cede7/uv-0.11.11-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
            expected="d5b9f31dab557b5ee4257d8c6ba2608a63c7278537cb0cd102cf6fc518e3fb5c" ;;
        Linux-aarch64|Linux-arm64)
            url="https://files.pythonhosted.org/packages/93/a6/c129878d7c2a66ffdaa12dc253d3135c5e10fc5b5e15812791e188c6dbec/uv-0.11.11-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.musllinux_1_1_aarch64.whl"
            expected="1d227bb53b701e533f0aa074dd145a6fa31492dc7d6d57a6e72a700b9a4a1991" ;;
        *) echo "Use Apple silicon macOS or 64-bit Linux (x86_64 or aarch64). For Windows x64, use run_demo.cmd." >&2; exit 2 ;;
    esac
    for tool in curl unzip; do
        command -v "$tool" >/dev/null || { echo "Missing system tool: $tool" >&2; exit 2; }
    done
    echo "[Setup] Fetching the local uv 0.11.11 executable from PyPI."
    tmp="$(mktemp -d "$runtime/bootstrap.XXXXXXXX")"
    trap 'rm -f "$tmp/uv.whl" "$tmp/uv"; rmdir "$tmp"' EXIT
    curl -q --proto '=https' --proto-redir '=https' -fsSL --retry 4 --connect-timeout 20 --max-time 240 "$url" -o "$tmp/uv.whl"
    if command -v sha256sum >/dev/null; then
        digest="$(sha256sum < "$tmp/uv.whl")"
    else
        digest="$(shasum -a 256 < "$tmp/uv.whl")"
    fi
    [[ "${digest%% *}" == "$expected" ]] || { echo "uv checksum mismatch. Stopping." >&2; exit 1; }
    unzip -p "$tmp/uv.whl" '*/scripts/uv' > "$tmp/uv"
    chmod 755 "$tmp/uv"
    mv "$tmp/uv" "$uv"
    rm -f "$tmp/uv.whl"
    rmdir "$tmp"
    trap - EXIT
fi
if [[ ! -x "$python" ]]; then
    echo "[Setup] Installing private Python 3.11.15 in .ultraprot/"
    "$uv" venv --no-config --no-project --managed-python --python 3.11.15 "$runtime/bootstrap"
fi
exec "$python" -u scripts/demo_launch.py "$@"
