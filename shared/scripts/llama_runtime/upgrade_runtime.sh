#!/bin/bash
# Upgrade the one llama-server image every model runs on.
#
#   upgrade_runtime.sh latest           newest llama.cpp release tag
#   upgrade_runtime.sh build   bNNNNN   build llama-runtime:bNNNNN-candidate
#   upgrade_runtime.sh smoke   bNNNNN   load every model the roles/remote profiles use on the candidate
#   upgrade_runtime.sh promote bNNNNN   tag the validated candidate as a stable image on the rig.
#                                       Update the Pi-owned registry and Dockerfile separately,
#                                       then sync; retain the previous image for rollback.
#
# Run on the rig while it is idle (`rig stop`). Smoke covers the models in use (roles and remote
# profiles), not every tested model; fix settings a new build changes in model_registry.json.
# Roll back by setting runtime_image to the previous image in model_registry.json.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="$(cd "${HERE}/../.." && pwd)"
BENCH="${TREE}/plans/shoulders/benchmarking"
PY="${PYTHON:-/home/bryan/llm-orchestration-venv/bin/python}"
REPO="https://github.com/ggml-org/llama.cpp.git"

cmd="${1:-}"
version="${2:-}"
need_version() {
  [[ "${version}" =~ ^b[0-9]+$ ]] || { echo "need a llama.cpp tag like b11669" >&2; exit 64; }
}

case "${cmd}" in
  latest)
    git ls-remote --tags --refs "${REPO}" 'refs/tags/b*' \
      | awk '{sub("refs/tags/", "", $2); if ($2 ~ /^b[0-9]+$/) print $2}' \
      | sort -V | tail -n 1
    ;;
  build)
    need_version
    "${HERE}/build_image.sh" "${version}"
    ;;
  smoke)
    need_version
    "${PY}" "${HERE}/smoke_runtime.py" "llama-runtime:${version}-candidate" "${@:3}"
    ;;
  promote)
    need_version
    docker image inspect "llama-runtime:${version}-candidate" >/dev/null
    ref="$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "llama-runtime:${version}-candidate")"
    docker tag "llama-runtime:${version}-candidate" "llama-runtime:${version}"
    echo "tagged llama-runtime:${version} on this rig (revision ${ref})."
    echo "Finish on the Pi source of truth: pin the Dockerfile to ${version}/${ref},"
    echo "set benchmarking/model_registry.json runtime_image to llama-runtime:${version},"
    echo "export and sync the model library and controller catalog, then deploy the library to the rig."
    echo "Keep the previous image for rollback until managed loads and benchmark smoke pass."
    ;;
  *)
    sed -n '2,12p' "$0"
    exit 64
    ;;
esac
