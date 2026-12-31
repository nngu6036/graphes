#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:-help}
if (( $# )); then shift; fi
run() {
    local job=$1
    shift
    bash commands/paper_missing.sh "$job" --datasets community_small ego_small --seeds 41 42 43 44 45 --num-samples 1024 --study-tag donors_v1 "$@"
}
case "$task" in
    replay) run donor_replay "$@" ;;
    random) run donor_random "$@" ;;
    guided) run donor_guided "$@" ;;
    haar) run haar "$@" ;;
    t-random) run guidance --models full --policies random "$@" ;;
    summary) run donor_summary "$@" ;;
    all)
        for job in replay random guided t-random haar summary; do
            bash commands/donors.sh "$job" "$@"
        done ;;
    *) echo "Usage: bash commands/donors.sh {replay|random|guided|t-random|haar|summary|all} [--seeds 41] [--execute]"
       [[ "$task" == help ]] || exit 2 ;;
esac
