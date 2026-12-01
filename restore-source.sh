#!/usr/bin/env bash
set -euo pipefail

destination=${1:?Usage: bash restore-source.sh NEW_DIRECTORY}
kit_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -e "$destination" ]]; then
  echo "Choose a new destination directory." >&2
  exit 1
fi
git init -q --initial-branch=restoring "$destination"
git -C "$destination" fetch --quiet --no-tags --depth=1 https://github.com/idaholab/moose.git a13a1f8073e437dd6f4ade126496dfc5e0b25aa5
git -C "$destination" bundle verify "$kit_dir/mariner-changes.bundle"
git -C "$destination" fetch --quiet --no-tags "$kit_dir/mariner-changes.bundle" refs/heads/master
test "$(git -C "$destination" rev-parse FETCH_HEAD)" = cfd691696fe8b4208bd1879ca6c01ee7970e2d89
git -C "$destination" checkout -q -b master FETCH_HEAD
git -C "$destination" remote add origin https://github.com/shenyaojin/moose-fiberis.git
test "$(git -C "$destination" rev-parse 'HEAD^{tree}')" = 212fc9dadca3e616711f90cb84634b0597d047ab
git -C "$destination" rev-parse HEAD 'HEAD^{tree}'
