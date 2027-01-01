#!/usr/bin/env bash
set -Eeuo pipefail

# Only the SM120a backend is packaged. No JIT, compiler or network access
# is needed on the Pod. Verify the Python builder before running it.
revision=03bd0029455e1295cd9055352c7ea67bc2adfb9d
url="https://raw.githubusercontent.com/NVlabs/Sana/${revision}/techniques/sparse_backends/sol_attn2"
dest=/out/foxhunter_sol2
mkdir -p /build/src/sm120 "$dest"
cd /build/src
for file in NOTICE.md sm120/{NOTICE.md,__init__.py,api.py,build.py,fixed.py,core.cu,prep.cu,dense_core.cu,fragments.cuh,mma.cuh,packing.cuh}; do
    curl -fsSL --retry 4 --retry-all-errors "$url/$file" -o "$file"
done
sha256sum -c <<'CHECKSUMS'
164f371514805e51cb4558bf87de56e5e926dac1faec19e5fad7c63605756e61  NOTICE.md
b45d6531d53e8740f8f8a59596ac07dd41c6dc4787a085474a9682078aefd000  sm120/NOTICE.md
34f5ca73844f78996ee2acb9af01fe9e4dc378b0f24eed9f11adb0c93a85d1a7  sm120/__init__.py
11415dd66bb3cf39116745bc2ee2df09a32c5fc7b0e5e599c32b52ffd181fd61  sm120/api.py
0200e2dc994c7390575e7fa3afd8d31bc73a8274eac9859b91e196b7f7ed46cf  sm120/build.py
e8772e54d220482eeb560c783c96537319f92eecf5c8ca6fd1184184ea1991da  sm120/fixed.py
CHECKSUMS

# Upstream verify() checks all six .cu/.cuh files against the pinned hashes.
cd sm120
python3 -c '
import build
from pathlib import Path
import sys
build.verify()
for name in ("prep", "core", "dense_core"):
    print("Compiling Sol-Attn2 SM120a:", name, flush=True)
    build.compile_binary(build.SOURCE / (name + ".cu"), Path(sys.argv[1]) / (name + ".so"))
' "$dest"

cp __init__.py api.py fixed.py NOTICE.md "$dest/"
cp ../NOTICE.md "$dest/NOTICE-sol_attn2.md"
cp /usr/share/common-licenses/Apache-2.0 "$dest/LICENSE"
cp /build/foxhunter_sol2_prebuilt.py "$dest/build.py"
