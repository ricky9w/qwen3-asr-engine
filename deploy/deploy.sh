#!/usr/bin/env bash
# Deploys a published version to the GPU host, or returns to an older one.
#
#   QASR_DEPLOY_HOST=user@gpu-host deploy/deploy.sh 0.1.3
set -euo pipefail

HOST="${QASR_DEPLOY_HOST:?set QASR_DEPLOY_HOST to the ssh destination of the GPU host}"
VERSION="${1:-}"
[ -n "$VERSION" ] || { echo "usage: $0 <version>" >&2; exit 2; }
exec ssh "$HOST" bash -s -- "$VERSION" <"$(dirname "${BASH_SOURCE[0]}")/host-deploy.sh"
