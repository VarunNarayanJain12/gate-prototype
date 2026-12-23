#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 server (Arm or x86) for the Gate prototype.
# Run as root (tools/server.sh --bootstrap sends it through AWS Systems Manager). Safe to run again.
#
# Installs: security updates, 2 GB swap, Caddy (web server + automatic HTTPS), uv (Python), the AWS
# CLI (models and backups in S3), a locked-down "gate" user, a read-only GitHub deploy key, and the
# gate-deploy command.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
APP=/opt/gate
REPO=git@github.com:VarunNarayanJain12/gate-prototype.git   # keep in step with deploy/config.env
# GitHub's published ed25519 host key fingerprint (docs.github.com -> GitHub's SSH key fingerprints).
GITHUB_ED25519_FP="SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU"
ARCH=$(uname -m)   # aarch64 (Graviton) or x86_64

echo "== system packages and automatic security updates"
apt-get update -q
apt-get install -y -q git curl unzip caddy unattended-upgrades python3 >/dev/null
systemctl enable --now unattended-upgrades >/dev/null

echo "== 2 GB swap (spare memory on disk, so a busy moment can't crash a small server)"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "== AWS CLI"
if ! command -v aws >/dev/null; then
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-$ARCH.zip" -o /tmp/awscli.zip
  unzip -q -o /tmp/awscli.zip -d /tmp && /tmp/aws/install --update >/dev/null
  rm -rf /tmp/aws /tmp/awscli.zip
fi

echo "== uv (Python package manager; installs Python 3.12 for the app)"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh >/dev/null
fi

echo "== gate user and folders"
id gate >/dev/null 2>&1 || useradd --system --home-dir "$APP" --shell /usr/sbin/nologin gate
install -d -o gate -g gate -m 750 "$APP" "$APP/data" "$APP/models" "$APP/home" "$APP/.ssh"
install -d -o caddy -g caddy -m 755 /var/log/caddy

echo "== read-only GitHub deploy key"
KEY="$APP/.ssh/deploy_key"
[ -f "$KEY" ] || sudo -u gate ssh-keygen -q -t ed25519 -N "" -C "gate-server" -f "$KEY"
ssh-keyscan -t ed25519 github.com 2>/dev/null > /tmp/gh_host
if [ "$(ssh-keygen -lf /tmp/gh_host | awk '{print $2}')" != "$GITHUB_ED25519_FP" ]; then
  echo "GitHub host key fingerprint mismatch: refusing to trust it." >&2; exit 1
fi
install -o gate -g gate -m 644 /tmp/gh_host "$APP/.ssh/known_hosts" && rm /tmp/gh_host

echo "== gate-deploy command (pull the code, then run deploy/deploy.sh)"
cat > /usr/local/bin/gate-deploy <<EOS
#!/usr/bin/env bash
# Usage: gate-deploy [branch]   (default: main)
set -euo pipefail
APP=$APP
REPO=$REPO
EOS
cat >> /usr/local/bin/gate-deploy <<'EOS'
BRANCH="${1:-main}"
SSH="ssh -i $APP/.ssh/deploy_key -o IdentitiesOnly=yes -o UserKnownHostsFile=$APP/.ssh/known_hosts"
as() { sudo -u gate -H env GIT_SSH_COMMAND="$SSH" "$@"; }
if [ ! -d "$APP/app/.git" ]; then as git clone -q --branch "$BRANCH" "$REPO" "$APP/app"; fi
as git -C "$APP/app" fetch -q --prune origin
as git -C "$APP/app" reset -q --hard "origin/$BRANCH"
echo "code: $(as git -C "$APP/app" log -1 --format='%h %s')"
exec bash "$APP/app/deploy/deploy.sh"
EOS
chmod 755 /usr/local/bin/gate-deploy

echo
echo "== done. Add this public key to GitHub -> repo Settings -> Deploy keys (read-only):"
cat "$KEY.pub"
