#!/usr/bin/env bash
# Upload the three face model files from models/ to the private models bucket (once, or when they change).
# Uses the gate-deployer login:  AWS_PROFILE=gate-deployer tools/push-models.sh
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.."
set -a; . deploy/config.env; set +a
(cd models && sha256sum -c --quiet ../deploy/models.sha256)   # never upload a damaged file
aws s3 sync models/ "s3://$GATE_MODELS_BUCKET/models/" --region "$GATE_REGION" --exclude "*" --include "*.onnx"
aws s3 ls "s3://$GATE_MODELS_BUCKET/models/" --region "$GATE_REGION" --human-readable
