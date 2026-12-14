#!/usr/bin/env bash
# Scientific selection only; shared operations own capture, networking and retirement.
set -euo pipefail
umask 077
[[ $# == 3 ]] || exit 2
endpoint=$1 action=$2 route=$3
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
tools=${HUB_RELEASE_ROOT:?Run through make}/tools
case $action in download|check) ;; *) exit 2 ;; esac
export NMR_SELECTED_DOCKER_ENDPOINT=$endpoint
source "$tools/container_operation.sh"
operation_begin "$root" "weights-$action" selected weights.json
run=$operation_record_run
operation_call --controller 'capture checkpoint selection' untimed stdio \
    bash -c 'trap "" HUP INT TERM; exec "$@"' bash python3 -I -S -B "$HUB_RELEASE_ROOT/hub/image_build.py" source "$root" "$run"
checkout=$run/inputs/repository
operation_call 'render acquisition interpreter' 30 stdio "${engine[@]}" compose --project-directory "$checkout" \
    --env-file /dev/null -f "$checkout/compose/images.yaml" config --no-path-resolution --format json > "$run/inputs/profiles.json"
operation_call 'read acquisition interpreter' 30 stdio python3 -I -S -B -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["x-build-targets"]["provider"]["x-package"]["base"])' \
    "$run/inputs/profiles.json" > "$run/inputs/base.txt"
read -r base < "$run/inputs/base.txt"
operation_call 'select acquired interpreter' 30 stdio python3 -I -S -B "$HUB_RELEASE_ROOT/hub/image_build.py" \
    acquired-image "$root" "$endpoint" "$base" > "$run/inputs/image.id"
read -r image < "$run/inputs/image.id"
operation_host_identity "$run/inputs/hub" "$image" /usr/local/bin/python "$(id -u)" "$(id -g)"
mkdir -p "$root/data/checkpoints"
grants=(--read-only --cap-drop ALL --security-opt no-new-privileges --cpus 2 --memory 512m --pids-limit 64
    --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m --env PYTHONDONTWRITEBYTECODE=1
    --env NMR_PROVIDER_TOOLS_IN_CONTAINER=1 --env PYTHONPATH=/bootstrap --workdir /workspace
    --mount "type=bind,src=$checkout,dst=/workspace,readonly"
    --mount "type=bind,src=$run/inputs/hub/acquisition_tool,dst=/bootstrap/acquisition_tool,readonly"
    --entrypoint python)
if [[ $action == download ]]; then
    # Durable shared-transfer partials permit reruns to resume without selecting an old operation.
    grants+=(--mount "type=bind,src=$root/data/checkpoints,dst=/checkpoints")
    operation_call --controller --acquisition-receipt "$run/logs/acquisition.retired" \
        'acquire selected checkpoints' untimed stdio bash "$tools/acquire.sh" "$endpoint" "$image" "$route" \
        --retired-receipt "$run/logs/acquisition.retired" "${grants[@]}" -- \
        -B /workspace/make/weights.py download --directory /checkpoints > "$run/logs/acquisition.log" 2>&1
else
    grants+=(--mount "type=bind,src=$root/data/checkpoints,dst=/checkpoints,readonly")
    operation_run untimed --pull never --network none --user "$operation_host_uid:$operation_host_gid" \
        "${grants[@]}" "$image" -B /workspace/make/weights.py check --directory /checkpoints
fi
