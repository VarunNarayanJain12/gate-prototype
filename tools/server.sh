#!/usr/bin/env bash
# Runs something on the Gate server through AWS Systems Manager and prints the output.
# No SSH and no open login port: AWS carries the command, using the deployer login on this PC.
#
#   tools/server.sh --bootstrap      first-time setup of a new server (deploy/bootstrap.sh)
#   tools/server.sh --deploy         pull the latest main from GitHub and go live with it
#   tools/server.sh "uptime"         any shell command, run as root on the server
set -euo pipefail
# Git Bash on Windows rewrites arguments that look like paths; keep them as typed.
export MSYS_NO_PATHCONV=1
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
cd "$(dirname "$0")/.."
REGION="${GATE_REGION:-ap-southeast-1}"   # set AWS_PROFILE=gate-deployer to use that login
AWS="${AWS:-aws}"

ID=$("$AWS" ec2 describe-instances --region "$REGION" \
  --filters Name=tag:Project,Values=gate Name=instance-state-name,Values=running \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
[ "$ID" != "None" ] || { echo "No running server tagged Project=gate in $REGION." >&2; exit 1; }

case "${1:?usage: tools/server.sh --bootstrap | --deploy | \"command\"}" in
  --bootstrap) SCRIPT=$(cat deploy/bootstrap.sh) ;;
  --deploy)    SCRIPT="gate-deploy ${2:-main}" ;;
  *)           SCRIPT="$1" ;;
esac

PARAMS=$(mktemp ./.ssm-params.XXXX.json)
trap 'rm -f "$PARAMS"' EXIT
SCRIPT="$SCRIPT" python -c 'import json, os; print(json.dumps({"commands": [os.environ["SCRIPT"]], "executionTimeout": ["3600"]}))' > "$PARAMS"

CID=$("$AWS" ssm send-command --region "$REGION" --instance-ids "$ID" --document-name AWS-RunShellScript \
  --comment "gate: ${1:0:80}" --parameters "file://$PARAMS" --query Command.CommandId --output text)
echo "server $ID, command $CID"

while :; do
  sleep 5
  STATUS=$("$AWS" ssm get-command-invocation --region "$REGION" --command-id "$CID" --instance-id "$ID" \
    --query Status --output text 2>/dev/null || echo Pending)
  case "$STATUS" in Pending|InProgress|Delayed) printf . ;; *) echo; break ;; esac
done
"$AWS" ssm get-command-invocation --region "$REGION" --command-id "$CID" --instance-id "$ID" \
  --query '[StandardOutputContent, StandardErrorContent]' --output text
echo "status: $STATUS"
[ "$STATUS" = "Success" ]
