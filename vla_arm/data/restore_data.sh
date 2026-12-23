#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for f in demos.npz demos_v2.npz demos_dagger.npz; do
  if [ ! -f "$f" ] && ls "${f}.part_"* >/dev/null 2>&1; then
    echo "Restoring $f..."
    cat "${f}.part_"* > "$f"
  fi
done
echo "Done."
