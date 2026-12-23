#!/usr/bin/env bash
# Use the pointing and transfer caches after the reference fits.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "Usage: bash run_graph.sh STAGE TRANSFER_CACHE POINTING_CACHE OUTPUT" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
transfer=$2
pointing=$3
output=$4
if [[ "$stage" == review ]]; then
    python summarize_graph.py "$output" "$output/review"
    exit
fi
for name in Crab CenA cygX3 NGC_4151 NGC_1068 4C71p07 3C454p3_low 3C454p3_high; do
    work="$transfer"
    weights="$transfer/frozen_weights"
    if [[ "$name" == 4C71p07 || "$name" == 3C454p3_* ]]; then
        work="$pointing"
        weights="$pointing/ref_weights"
        [[ "$name" == 3C454p3_* ]] && work="$pointing/states"
    fi
    case "$stage" in
        splits)
            for seed in 2410 2411 2412; do
                python compare_graph.py "$work/groups8/$name" "$output/splits" --seed "$seed"
            done
            ;;
        diagnostics)
            python check_graph.py "$work/groups8/$name" "$weights" "$output/diagnostics"
            ;;
        *)
            echo "Choose splits, diagnostics or review." >&2
            exit 2
            ;;
    esac
done
