#!/usr/bin/env bash
# Brings the server up to the code just pulled by gate-deploy. Run as root.
# Steps: backup the database -> Python packages -> models from S3 (checksum-verified) -> download
#        the plate models -> services and web server config -> restart -> health check.
set -euo pipefail
APP=/opt/gate
SRC="$APP/app"
export PATH="/usr/local/bin:$PATH"
as() { sudo -u gate -H env PATH="$PATH" HOME="$APP/home" "$@"; }

set -a; . "$SRC/deploy/config.env"; set +a
install -m 644 "$SRC/deploy/config.env" "$APP/config.env"

if [ -f "$APP/data/app.db" ] && [ "${SKIP_BACKUP:-0}" != "1" ]; then
  echo "== backup before the update (set SKIP_BACKUP=1 to skip)"
  as env GATE_BACKUP_BUCKET="$GATE_BACKUP_BUCKET" GATE_REGION="$GATE_REGION" bash "$SRC/deploy/backup.sh"
fi

echo "== Python 3.12 environment and packages"
cd "$SRC"
[ -x .venv/bin/python ] || as uv venv --quiet --python 3.12 .venv
as uv pip install --quiet --python .venv/bin/python -r deploy/requirements.server.txt

echo "== face models (from S3, checksum-verified)"
cd "$APP/models"
if ! sha256sum -c --quiet "$SRC/deploy/models.sha256" 2>/dev/null; then
  as aws s3 sync "s3://$GATE_MODELS_BUCKET/models/" "$APP/models/" --region "$GATE_REGION" --only-show-errors
  sha256sum -c --quiet "$SRC/deploy/models.sha256"
fi
echo "models OK"

echo "== plate models (downloaded once, then cached)"
cd "$SRC"
as env PYTHONPATH="$SRC/backend" "$SRC/.venv/bin/python" -c \
  "from app.core.plate.reader import PlateReader; PlateReader(); print('plate models ready')"

echo "== services and web server"
install -m 644 "$SRC/deploy/gate-api.service" "$SRC/deploy/gate-backup.service" "$SRC/deploy/gate-backup.timer" /etc/systemd/system/
install -m 644 "$SRC/deploy/Caddyfile" /etc/caddy/Caddyfile
systemctl daemon-reload
systemctl enable -q gate-api caddy
systemctl enable -q --now gate-backup.timer
systemctl restart gate-api
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null 2>&1
systemctl reload-or-restart caddy

echo "== health check (the models take a while to load)"
for i in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "API healthy: $(curl -fsS http://127.0.0.1:8000/health)"
    echo "Caddy: $(systemctl is-active caddy). Memory: $(free -m | awk '/Mem:/{print $3" MB used of "$2" MB"}')"
    echo "Live: $(as git -C "$SRC" log -1 --format='%h %s')"
    exit 0
  fi
  sleep 2
done
echo "API did not answer within 180 s. Last log lines:" >&2
journalctl -u gate-api -n 40 --no-pager >&2
exit 1
