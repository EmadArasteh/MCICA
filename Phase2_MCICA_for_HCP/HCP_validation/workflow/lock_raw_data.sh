#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/scratch/earasteh/Datasets/HCP_YA_2025/subjects}"

if [[ ! -d "$ROOT" ]]; then
    echo "Missing subject root: $ROOT" >&2
    exit 2
fi

find "$ROOT" -type f -exec chmod a-w {} +
find "$ROOT" -type d -exec chmod a-w {} +
echo "Raw HCP subject tree made read-only: $ROOT"

