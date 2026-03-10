#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$ROOT_DIR/dist}"
ARCHIVE_NAME="${2:-control_det_release}"

mkdir -p "$OUT_DIR"
ARCHIVE_PATH="$OUT_DIR/${ARCHIVE_NAME}.zip"

cd "$ROOT_DIR"

# Build a clean source archive from tracked files only.
git archive --format=zip --output "$ARCHIVE_PATH" HEAD

echo "$ARCHIVE_PATH"
