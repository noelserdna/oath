#!/bin/bash
# Reproducible build of the DecisionEngine blueprint and the Blake2b-256 of its code (the CodeHash the ledger stores).
#
#   tools/repro-build/build.sh portable             # path-independent; expect node/code-identity.json portable_reference
#   tools/repro-build/build.sh as-deployed <root>   # stage at <root> and build as the Stokenet package was built
#   tools/repro-build/build.sh in-place             # quick local build, path-dependent
#
# Output in blueprints/decision-engine/target/repro/{package.wasm,package.rpd,code_hash.txt}. See
# docs/reproducible-build.md for what each mode proves and how to recreate the original paths.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/.cargo/env" 2>/dev/null || true
mode="${1:-portable}"
PKG="$ROOT/blueprints/decision-engine"
OUT="$PKG/target/repro"
(cd "$ROOT/tools/repro-build" && cargo build --release -q ${CARGO_JOBS:+-j "$CARGO_JOBS"})
BIN="$ROOT/tools/repro-build/target/release/repro-build"
export REPRO_ROOT="$ROOT"
case "$mode" in
  portable) "$BIN" "$PKG" "$OUT" --portable ;;
  as-deployed)
    root="${2:?usage: build.sh as-deployed <absolute root of the original build>}"
    "$BIN" "$PKG" "$OUT" --stage-root "$root" ;;
  in-place) "$BIN" "$PKG" "$OUT" ;;
  *) echo "unknown mode $mode (portable | as-deployed <root> | in-place)" >&2; exit 1 ;;
esac
got="$(cat "$OUT/code_hash.txt")"
want=""
case "$mode" in
  portable) want="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["portable_reference"]["decision-engine"]["code_hash"])' "$ROOT/node/code-identity.json" 2>/dev/null || true)" ;;
  as-deployed) want="91783df8672cf16eb10515835fa6e27835b01706792b96cace12668efb67caae" ;;
esac
if [ -n "$want" ]; then
  if [ "$got" = "$want" ]; then echo "MATCH: $got"; else echo "DIFFERENT: got $got, expected $want"; exit 3; fi
fi
