#!/bin/bash
# Downloads TinyDecide (TheREZOR/TinyDecide, Apache-2.0) at a pinned commit, checks every file against
# tools/tinydecide.sha256, exports the integer blobs the contract holds (tools/export_int.py, frozen calibration)
# and checks them against tools/int12.sha256. The weights are not in this repository.
#
#   tools/fetch-model.sh            # models/tinydecide and models/int12
#   PYTHON=/path/to/python tools/fetch-model.sh   (needs numpy)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="TheREZOR/TinyDecide"
COMMIT="aa745b73a2db9a43bce731f0e8e5c90a6899fe2c"
DST="$ROOT/models/tinydecide"
PY="${PYTHON:-python3}"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

mkdir -p "$DST"
while read -r want file; do
  [ -z "$file" ] && continue
  if [ -f "$DST/$file" ] && [ "$(sha "$DST/$file" | cut -d' ' -f1)" = "$want" ]; then continue; fi
  mkdir -p "$(dirname "$DST/$file")"
  echo "fetch $file"
  curl -fsSL --retry 3 -o "$DST/$file.part" "https://huggingface.co/$REPO/resolve/$COMMIT/$file"
  got="$(sha "$DST/$file.part" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    echo "SHA-256 MISMATCH for $file: got $got, want $want" >&2
    rm -f "$DST/$file.part"
    exit 1
  fi
  mv "$DST/$file.part" "$DST/$file"
done < "$ROOT/tools/tinydecide.sha256"
echo "TinyDecide $COMMIT: all files match tools/tinydecide.sha256"

"$PY" -c "import numpy" 2>/dev/null || { echo "numpy is needed for the export: pip install numpy (or set PYTHON)" >&2; exit 1; }
PYTHONDONTWRITEBYTECODE=1 "$PY" "$ROOT/tools/export_int.py"
(cd "$ROOT/models/int12" && sha -c "$ROOT/tools/int12.sha256" --quiet) && echo "models/int12: all files match tools/int12.sha256"
