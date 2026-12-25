#!/usr/bin/env bash
# Approves this checkout's host-deploy.sh and compose.yml on a host where an automated account may
# deploy the service. That account runs the approved script, and the script refuses a compose
# definition that is not approved, because either file decides over the whole host. Definitions
# approved earlier stay valid, so older versions can still be deployed.
#
#   QASR_DEPLOY_HOST=user@gpu-host deploy/approve.sh
set -euo pipefail

HOST="${QASR_DEPLOY_HOST:?set QASR_DEPLOY_HOST to the ssh destination of the GPU host}"
DIR=/etc/ci-deploy/qwen3-asr
cd "$(dirname "${BASH_SOURCE[0]}")"

sum="$(shasum -a 256 compose.yml | cut -d' ' -f1)"
ssh "$HOST" "sudo install -d -m 755 $DIR/compose && sudo tee $DIR/compose/$sum >/dev/null" <compose.yml
ssh "$HOST" "sudo tee $DIR/host-deploy.sh.next >/dev/null && sudo mv $DIR/host-deploy.sh.next $DIR/host-deploy.sh" <host-deploy.sh
echo "==> approved: host-deploy.sh and compose.yml ($sum)"
