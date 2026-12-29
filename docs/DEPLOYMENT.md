# Deploying the Gate prototype (POC)

Where things live: one AWS server (Ubuntu, Singapore) runs Caddy (HTTPS front door) and the app (FastAPI, one worker).
Code comes from the private GitHub repo; face models from a private S3 bucket; the SQLite database, photos and
snapshots live on the server disk in `/opt/gate/data`; backups go nightly to a second private S3 bucket.

## One-time setup (in this order)
1. **AWS (you, admin + MFA):** CloudShell may be blocked on new accounts, so follow the console click-through given in chat (same method as GeM). `deploy/aws/setup.sh` does the same thing by script, if CloudShell works.
   (optionally `export BUDGET_EMAIL=...` first). It prints the server's public IP.
2. **DNS:** add an A record `gatedemo` -> that IP at your domain provider.
3. **Deployer login on this PC:** in the IAM console create an access key for user `gate-deployer`, then run
   `aws configure --profile gate-deployer` and paste it there (never in chat). Use it with `export AWS_PROFILE=gate-deployer`.
4. **Models:** `tools/push-models.sh` (checks checksums, uploads the 3 files).
5. **Server setup:** `tools/server.sh --bootstrap` prints a public deploy key. Add it at GitHub -> repo
   `gate-prototype` -> Settings -> Deploy keys (leave "write access" OFF).
6. **First deploy:** `tools/server.sh --deploy`. Wait a few minutes for the HTTPS certificate, then open
   https://gatedemo.varunnarayanjain.me
7. **Check:** `python scripts/smoke_test.py --base-url https://gatedemo.varunnarayanjain.me`

## Every later update
`git push` then `tools/server.sh --deploy` (backs up the database first, installs, restarts, waits for /health).
Rollback: `tools/server.sh "gate-deploy <older-branch-or-tag>"`; restore data from the last S3 backup if needed.

## Access code, AI key and pallet pages
In the AWS console open EC2 -> the server -> Connect -> Session Manager, then run `sudo bash /opt/gate/app/deploy/set-access.sh`.
It asks for both (hidden) and saves them in `/opt/gate/secrets.env`. Until this is done the site has no lock and the pallet pages are off.
Videos uploaded on the live site stay in `/opt/gate/data/pallets` on the server and are not in the backups.

## Handy commands
- Logs: `tools/server.sh "journalctl -u gate-api -n 50 --no-pager"`
- Memory: `tools/server.sh "free -m"`
- Backup now: `tools/server.sh "sudo -u gate bash -c 'set -a; . /opt/gate/config.env; set +a; bash /opt/gate/app/deploy/backup.sh'"`
- Resize the server: stop it in the EC2 console, change instance type, start (Elastic IP and data stay).

## Known limits of this POC
One shared access code (`deploy/set-access.sh`), no user accounts; use team test faces only; one worker; models for plates are
downloaded from the internet at deploy time (RapidOCR, open-image-models); the plate detector is GPL-3.0 (replace before selling).
