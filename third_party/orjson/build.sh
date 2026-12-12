#!/bin/bash
# Build orjson 3.13.0 with Aura's fix for PYSEC-2026-4403, -4404, -4405 and -4406, for one Python.
#
#   third_party/orjson/build.sh /path/to/python [out-dir]
#
# Needs git, a Rust toolchain (cargo) and network access. Prints the wheel's path. It installs nothing:
#   /path/to/python -m pip install --no-deps --force-reinstall <wheel>
# Then check it:  /path/to/python -I third_party/orjson/attacks.py
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python=${1:?give the Python to build for}
out=${2:-$here/dist}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git clone -q --branch 3.13.0 --depth 1 https://github.com/ijl/orjson.git "$work/orjson"
git -C "$work/orjson" -c user.name=build -c user.email=build@localhost am -q "$here/aura-security-3.13.0.patch"
"$python" -m venv "$work/tools"
"$work/tools/bin/pip" install -q maturin
mkdir -p "$out"
(cd "$work/orjson" && PYO3_PYTHON="$python" "$work/tools/bin/maturin" build --release --strip --interpreter "$python" --out "$out" >&2)
ls -t "$out"/orjson-3.13.0+aura.1-*.whl | head -1
