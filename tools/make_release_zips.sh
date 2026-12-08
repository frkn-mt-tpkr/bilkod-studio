#!/usr/bin/env bash
# Makes one ZIP per operating system from the committed files (nothing local or ignored gets in).
# Each ZIP holds the app plus only that system's launcher. Usage: bash tools/make_release_zips.sh [out_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-dist-zips}"
mkdir -p "$OUT"

COMMON=(':!.github' ':!docs' ':!tools/make_release_zips.sh')
WIN=':!Bilkod Studio (Windows).bat'
MAC=':!Bilkod Studio (Mac).command'
LIN=':!Bilkod Studio (Linux).sh'

make_zip() {  # name, then the launchers to leave out
  local name="$1"; shift
  git archive --format=zip --prefix="Bilkod Studio/" -o "$OUT/Bilkod-Studio-$name.zip" HEAD -- . "${COMMON[@]}" "$@"
  echo "$OUT/Bilkod-Studio-$name.zip"
}

make_zip Windows "$MAC" "$LIN"
make_zip Mac "$WIN" "$LIN"
make_zip Linux "$WIN" "$MAC"
