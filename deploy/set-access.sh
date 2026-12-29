#!/usr/bin/env bash
# Sets the site's access code and the AI key, typed by the owner on the server (hidden while typing, never logged):
#   AWS console -> EC2 -> the server -> Connect -> Session Manager, then:
#   sudo bash /opt/gate/app/deploy/set-access.sh
# Locks the whole site behind the code and switches the pallet pages on. Run again to change either.
set -euo pipefail
FILE=/opt/gate/secrets.env
[ "$(id -u)" = 0 ] || { echo "Run it with sudo." >&2; exit 1; }
read -rsp "Access code for the site (8 or more letters, digits, - or _): " CODE; echo
[[ "$CODE" =~ ^[A-Za-z0-9_-]{8,}$ ]] || { echo "Not saved: use 8 or more letters, digits, - or _." >&2; exit 1; }
read -rsp "Type it once more: " AGAIN; echo
[ "$CODE" = "$AGAIN" ] || { echo "Not saved: the two codes differ." >&2; exit 1; }
read -rsp "Cheaper Inference API key (Enter = keep the saved one): " KEY; echo
[ -n "$KEY" ] || KEY=$(sed -n 's/^CHEAPER_INFERENCE_API_KEY=//p' "$FILE" 2>/dev/null || true)
[[ "$KEY" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Not saved: the key is empty or has unexpected characters." >&2; exit 1; }
umask 077
printf 'GATE_ACCESS_CODE=%s\nPALLETS_ENABLED=true\nCHEAPER_INFERENCE_API_KEY=%s\n' "$CODE" "$KEY" > "$FILE.new"
mv "$FILE.new" "$FILE"
systemctl restart gate-api
echo "Saved. The site is restarting; it needs about a minute."
