#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MEGATRON_DIR="${1:-${SCRIPT_DIR}/../../Megatron-LM-core_v0.13.0}"
PATCH_FILE="${SCRIPT_DIR}/router_bias_counts.patch"
if patch --dry-run --batch --forward -d "$MEGATRON_DIR" -p1 < "$PATCH_FILE" >/dev/null 2>&1; then
    patch --batch --forward -d "$MEGATRON_DIR" -p1 < "$PATCH_FILE"
elif patch --dry-run --batch --reverse -d "$MEGATRON_DIR" -p1 < "$PATCH_FILE" >/dev/null 2>&1; then
    echo 'Router bias count fix already applied.'
else
    echo 'Router source does not match this patch; inspect the checkout before applying.' >&2
    exit 1
fi
