#!/usr/bin/env bash
# Read-only upstream CLDG clone & commit/license recorder for Gate A on local WSL2 machine.
# Does NOT redistribute upstream source code (yimingxu24/CLDG has no LICENSE file).
set -euo pipefail

TARGET_DIR="third_party/CLDG/upstream_readonly"
REPO_URL="https://github.com/yimingxu24/CLDG.git"

if [ -d "$TARGET_DIR/.git" ]; then
  echo "[upstream] Already cloned at $TARGET_DIR"
else
  mkdir -p "$(dirname "$TARGET_DIR")"
  git clone --depth 1 "$REPO_URL" "$TARGET_DIR"
fi

COMMIT_HASH=$(git -C "$TARGET_DIR" rev-parse HEAD)
COMMIT_DATE=$(git -C "$TARGET_DIR" show -s --format=%ci HEAD)
HAS_LICENSE=$(ls -la "$TARGET_DIR" | grep -i license || echo "NO_LICENSE_FILE")

cat <<EOF > third_party/CLDG/UPSTREAM_AUDIT_RECEIPT.txt
repo_url: $REPO_URL
recorded_utc: $(date -u +"%Y-%m-%dT%H:%M:%SZ")
commit_hash: $COMMIT_HASH
commit_date: $COMMIT_DATE
license_check: $HAS_LICENSE
policy: READ_ONLY_AUDIT_ONLY_DO_NOT_REDISTRIBUTE
EOF

echo "[upstream] Recorded commit $COMMIT_HASH ($COMMIT_DATE). License check: $HAS_LICENSE"
