#!/usr/bin/env bash
# Build the GPU image and push it, on a throwaway RunPod pod. No Docker needed.
#
#   docker/build_on_pod.sh <user>/voxserve:<tag>
#
# The pod must run the image that Dockerfile.gpu starts from. kaniko unpacks that
# image over the root filesystem, which is harmless only when it is the same one.
# NEVER run this on a machine you want to keep. Reads DOCKERHUB_USERNAME and
# DOCKERHUB_TOKEN from the environment, and the source tree from this checkout.
set -euo pipefail
destination=$1
source=$(cd "$(dirname "$0")/.." && pwd)
[[ -n ${RUNPOD_POD_ID:-} ]] || { echo "refusing: this is not a RunPod pod" >&2; exit 1; }
[[ $source == /w/* ]] || { echo "refusing: put the source under /w, which kaniko ignores" >&2; exit 1; }

mkdir -p /w/tools /kaniko/.docker
curl -fsSL https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_x86_64.tar.gz |
    tar xz -C /w/tools crane
/w/tools/crane export gcr.io/kaniko-project/executor:latest - | tar x -C / kaniko

# kaniko never puts /kaniko into the image, so the login cannot leak into it.
auth=$(printf '%s:%s' "$DOCKERHUB_USERNAME" "$DOCKERHUB_TOKEN" | base64 -w0)
(umask 077 && printf '{"auths":{"https://index.docker.io/v1/":{"auth":"%s"}}}' "$auth" >/kaniko/.docker/config.json)
unset auth DOCKERHUB_TOKEN

export DOCKER_CONFIG=/kaniko/.docker PATH=$PATH:/kaniko
/kaniko/executor --force --context "dir://$source" --dockerfile "$source/docker/Dockerfile.gpu" \
    --destination "$destination" --ignore-path=/w --snapshot-mode=redo --compressed-caching=false \
    --digest-file /w/digest
echo "pushed $destination@$(cat /w/digest)"
