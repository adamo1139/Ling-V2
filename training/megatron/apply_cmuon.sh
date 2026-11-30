#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
megatron_dir="${1:-${script_dir}/../../Megatron-LM-core_v0.13.0}"
patch_file="${script_dir}/cmuon.patch"
if patch --dry-run --batch --forward -d "$megatron_dir" -p1 < "$patch_file" >/dev/null 2>&1; then
    patch --batch --forward -d "$megatron_dir" -p1 < "$patch_file"
elif patch --dry-run --batch --reverse -d "$megatron_dir" -p1 < "$patch_file" >/dev/null 2>&1; then
    echo 'CMuon patch already applied.'
else
    echo 'Megatron source does not match the CMuon patch.' >&2
    exit 1
fi
