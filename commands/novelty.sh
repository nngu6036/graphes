#!/usr/bin/env bash
# The underlying paper runner only writes when --execute is supplied.
set -euo pipefail
cd "$(dirname "$0")/.."
task="${1:-help}"
if (( $# )); then shift; fi
args=(--datasets community_small ego_small --seeds 41 42 43 44 45
      --num-samples 1024 --report-root outputs/ablations/grapher_novelty_v1
      --study-tag matched_v1)
run_paper() {
    local mode=$1
    shift
    bash commands/paper_missing.sh "$mode" "${args[@]}" "$@"
}
case "$task" in
    check) run_paper coordinates --coordinates log_gap --reuse-reference "$@" ;;
    replay) run_paper guidance --models full --policies guided --phase generate "$@" ;;
    random|shuffled) run_paper guidance --models full --policies "$task" "$@" ;;
    s4-guided) run_paper guidance --models S4 --policies guided "$@" ;;
    s4-random) run_paper guidance --models S4 --policies random "$@" ;;
    coordinates) run_paper coordinates --coordinates direct gap log_gap --reuse-reference "$@" ;;
    direct|gap) run_paper coordinates --coordinates "$task" --reuse-reference "$@" ;;
    heads) run_paper learning_diagnostics --variants full S4 "$@" ;;
    spectra) run_paper learning_diagnostics --variants Direct Gap "$@" ;;
    supervision) run_paper learning_summary --variants S0 S4 "$@" ;;
    summary) run_paper novelty_summary "$@" ;;
    all)
        for job in check heads random s4-guided shuffled coordinates spectra summary; do
            bash commands/novelty.sh "$job" "$@"
        done ;;
    *) echo "Usage: bash commands/novelty.sh {check|replay|heads|supervision|random|s4-guided|shuffled|coordinates|direct|gap|spectra|s4-random|summary|all} [--seeds 41] [--execute]"
       [[ "$task" == help ]] || exit 2 ;;
esac
