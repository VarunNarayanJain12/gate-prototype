#!/usr/bin/env bash
# Backup: a consistent copy of the SQLite database plus the photos and snapshots, uploaded to the
# private S3 bucket (30-day expiry set on the bucket). The server may only ADD backups; it cannot
# read or delete them. Pallet videos are confidential and large, so they are left out. Run as the gate user (gate-backup.timer) or by deploy.sh before an update.
set -euo pipefail
: "${GATE_BACKUP_BUCKET:?GATE_BACKUP_BUCKET not set}"
DATA=/opt/gate/data
STAMP=$(date -u +%Y-%m-%d_%H%M)
TMP=$(mktemp -d /tmp/gate-backup.XXXX)
trap 'rm -rf "$TMP"' EXIT

# SQLite's own online backup: safe while the app is running (a plain file copy is not).
python3 - "$DATA/app.db" "$TMP/app.db" <<'PY'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1]); dst = sqlite3.connect(sys.argv[2])
src.backup(dst); dst.close(); src.close()
PY
tar -czf "$TMP/gate-$STAMP.tar.gz" --exclude=./app.db --exclude='./app.db-*' --exclude=./pallets -C "$TMP" app.db -C "$DATA" .
SIZE=$(du -h "$TMP/gate-$STAMP.tar.gz" | cut -f1)
aws s3 cp "$TMP/gate-$STAMP.tar.gz" "s3://$GATE_BACKUP_BUCKET/daily/gate-$STAMP.tar.gz" --region "${GATE_REGION:-ap-southeast-1}" --only-show-errors
echo "backup uploaded: s3://$GATE_BACKUP_BUCKET/daily/gate-$STAMP.tar.gz ($SIZE)"
