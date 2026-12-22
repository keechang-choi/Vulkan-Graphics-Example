#!/bin/sh
# Usage: ./build.sh [gcc|clang] [Debug|Release]
set -e
PRESET="${1:-gcc}"
CONFIG="${2:-Debug}"

cd "$(dirname "$0")"
cmake --preset "$PRESET"
cmake --build "build/$PRESET" --config "$CONFIG" --parallel
