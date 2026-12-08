#!/usr/bin/env bash
# Build the submission image from the committed files of the toolkit and of this repository.
#
# Usage: docker/build.sh [tag] [aic_repo] [aic_ref]
#   tag       image tag (default my-solution:v1, as in the toolkit's docker-compose.yaml)
#   aic_repo  the challenge toolkit checkout (default ../aic beside this repository)
#   aic_ref   toolkit commit to build from (default its HEAD)
#
# The build context is a fresh export (git archive), so build artifacts in a working tree
# (__pycache__, build/, *.egg-info) never reach the image; they would change the hashes of the
# toolkit's pixi path dependencies and fail its locked install.
set -euo pipefail
TAG=${1:-my-solution:v1}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
AIC=$(readlink -f "${2:-$REPO/../aic}"); AIC_REF=${3:-HEAD}
CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/aic" "$CTX/plugged_in"
git -C "$AIC" archive "$AIC_REF" aic_example_policies aic_model aic_interfaces aic_utils \
  pixi.toml pixi.lock robostack_mapping.json pixi_env_setup.sh | tar -x -C "$CTX/aic"
git -C "$REPO" archive HEAD plugged_in docker | tar -x -C "$CTX/plugged_in"
docker build -f "$CTX/plugged_in/docker/Dockerfile" -t "$TAG" "$CTX"
