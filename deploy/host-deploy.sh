#!/usr/bin/env bash
# Deploys or rolls back qwen3-asr-engine. Runs on the GPU host; deploy/deploy.sh pipes it there over
# ssh. A deploy and a rollback are the same path called with different versions.
#
# Usage: host-deploy.sh <version>      e.g. 0.1.3
#
# Environment:
#   QASR_DIR                 the service's directory, /opt/qwen3-asr by default
#   GHCR_USER / GHCR_TOKEN   registry login for this run only; the published image needs none
#   APPROVED_COMPOSE_DIR     when set, only compose definitions named there by checksum are used
set -euo pipefail

DIR=${QASR_DIR:-/opt/qwen3-asr}
IMAGE=ghcr.io/ricky9w/qwen3-asr-engine
KEEP_IMAGES=3

VERSION="${1:-}"
[ -n "$VERSION" ] || { echo "usage: $0 <version>" >&2; exit 2; }
# It becomes an image tag and part of a sed expression, so it must look like one.
[[ "$VERSION" =~ ^[0-9A-Za-z][0-9A-Za-z._-]*$ ]] || { echo "not a version: $VERSION" >&2; exit 2; }

say() { echo "==> $*"; }
fail() { echo "==> $*" >&2; exit 1; }

cd "$DIR"
[ -s api-keys ] || fail "$DIR/api-keys is missing or empty; the service refuses to start without a key"
[ -d models ] || fail "$DIR/models is missing; see the README for the model files"

# Two deploys at once would interleave halfway through a version switch.
exec 9>"$DIR/.deploy.lock"
flock -n 9 || fail "another deploy is running on this host"

[ -f .env ] || (umask 077 && : >.env)
get_var() { sed -n "s/^$1=//p" .env | tail -n 1; }
set_version() {
	if grep -q '^QASR_VERSION=' .env; then
		sed -i "s|^QASR_VERSION=.*|QASR_VERSION=$1|" .env
	else
		printf 'QASR_VERSION=%s\n' "$1" >>.env
	fi
}

# Healthy means the version just deployed answers, has its models on the GPU when it preloads them,
# and refuses a caller without a key.
verify() {
	local base health code
	base="http://$(get_var QASR_LISTEN)"
	[ "$base" != "http://" ] || base=http://127.0.0.1:8090
	for _ in $(seq 1 45); do
		health="$(curl -sf --max-time 5 "$base/health" 2>/dev/null || true)"
		if grep -q "\"version\":\"$1\"" <<<"$health" &&
			{ [ "$(get_var QASR_PRELOAD)" = 0 ] || ! grep -q '"unloaded"' <<<"$health"; }; then
			code="$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "$base/v1/jobs/none" || true)"
			[ "$code" = 401 ] && return 0
			echo "==> $1 answers a caller without a key with HTTP $code instead of 401" >&2
			return 1
		fi
		sleep 2
	done
	return 1
}

PREV="$(get_var QASR_VERSION)"
say "deploying $VERSION (running: ${PREV:-<none>})"

# 1. Fetch the image first: failing here has touched nothing.
if [ -n "${GHCR_TOKEN:-}" ]; then
	LOGIN_DIR="$(mktemp -d)"
	trap 'rm -rf "$LOGIN_DIR"' EXIT
	printf '%s' "$GHCR_TOKEN" |
		DOCKER_CONFIG="$LOGIN_DIR" docker login ghcr.io -u "${GHCR_USER:?}" --password-stdin >/dev/null
fi
if ! DOCKER_CONFIG="${LOGIN_DIR:-$HOME/.docker}" docker pull -q "$IMAGE:$VERSION"; then
	docker image inspect "$IMAGE:$VERSION" >/dev/null 2>&1 ||
		fail "could not pull $IMAGE:$VERSION and no local copy exists; nothing was changed"
	say "warning: pull failed, using the local copy of $IMAGE:$VERSION"
fi

# 2. Every image carries the compose definition it was released with, so a version comes back
#    together with its settings.
docker run --rm --entrypoint cat "$IMAGE:$VERSION" /app/deploy/compose.yml >compose.yml.next ||
	{ rm -f compose.yml.next; fail "$IMAGE:$VERSION carries no compose definition; nothing was changed"; }
QASR_VERSION="$VERSION" docker compose -f compose.yml.next config -q ||
	{ rm -f compose.yml.next; fail "the compose definition inside $IMAGE:$VERSION is invalid; nothing was changed"; }
# The definition decides what the container may do to the host, so a host can insist on known ones.
if [ -n "${APPROVED_COMPOSE_DIR:-}" ]; then
	sum="$(sha256sum compose.yml.next | cut -d' ' -f1)"
	if [ ! -f "$APPROVED_COMPOSE_DIR/$sum" ]; then
		rm -f compose.yml.next
		fail "the compose definition of $VERSION is not approved on this host; run deploy/approve.sh; nothing was changed"
	fi
fi

# 3. Switch. A transcription in progress is lost: jobs live in memory.
[ ! -f compose.yml ] || cp -a compose.yml compose.yml.prev
mv compose.yml.next compose.yml
set_version "$VERSION"
docker compose up -d --remove-orphans

# 4. Verify.
if verify "$VERSION"; then
	say "$VERSION is healthy"
	docker image ls --format '{{.Repository}}:{{.Tag}}' "$IMAGE" | tail -n +$((KEEP_IMAGES + 1)) |
		xargs -r docker rmi >/dev/null 2>&1 || true
	exit 0
fi

# 5. Roll back.
echo "==> $VERSION failed its health check; recent log:" >&2
docker compose logs --tail 50 >&2 || true
if [ -z "$PREV" ] || [ ! -f compose.yml.prev ]; then
	docker compose down || true
	sed -i '/^QASR_VERSION=/d' .env
	fail "there is no previous version to return to; the service is not running and needs attention"
fi
say "rolling back to $PREV"
cp -a compose.yml.prev compose.yml
set_version "$PREV"
docker compose up -d --remove-orphans
if verify "$PREV"; then
	echo "==> rolled back to $PREV; the service is up again" >&2
else
	echo "==> still unhealthy after rolling back to $PREV; needs attention" >&2
fi
exit 1
