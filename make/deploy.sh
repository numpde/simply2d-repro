#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "${HUB_RELEASE_ROOT:?Run through make}/tools/deployment.sh"
deployment_compose_argv() {
    deployment_plan python3 -B -m make.deployment compose-argv "$1" "$2" "$3"
}
deployment_admit() {
    local rendered=$2 run=$3
    deployment_plan python3 -B -m make.deployment config-probe \
        "$rendered" "$run/inputs/image-facts.json" "$run/inputs/config"
    deployment_probe config
}
deployment_run "$root" "$@"
