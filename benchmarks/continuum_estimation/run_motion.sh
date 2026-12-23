#!/usr/bin/env bash
# Use the same cache and output as run_transfer.sh. Each stage runs serially.
set -euo pipefail
if [[ $# -ne 6 ]]; then
    echo "Usage: bash run_motion.sh STAGE RECOVERY DETECTOR LIBRARY CACHE OUTPUT" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
recovery=$2
detector=$3
library=$4
cache=$5
output=$6
fields=(Crab CenA cygX3 NGC_4151 NGC_1068)
configs=()
for name in "${fields[@]}"; do
    category=Extragalactic
    [[ "$name" == Crab || "$name" == cygX3 ]] && category=Galactic
    configs+=("$library/DC4/sources/$category/$name/$name.source")
done

case "$stage" in
    prepare)
        for i in "${!fields[@]}"; do
            name=${fields[i]}
            python detector_groups.py "$cache" "$cache/groups8" "$name" --nside 8 --sectors 1
            for degree in 0 1; do
                python sky_transfer.py "${configs[i]}" "$output/live" "$output/folds" \
                    "$output/skycut" --first 3 --degree "$degree"
            done
        done
        ;;
    fit)
        for name in "${fields[@]}"; do
            python score_motion.py "$cache/groups8/$name" "$output/frozen" \
                --weights "$cache/frozen_weights" --degree 6 8 --first 3 --map-degree 2 --strength 30000
        done
        python motion_spectrum.py "$detector" "$cache/groups8" "$cache/rates" \
            "$cache/frozen_weights" "$output/frozen" "$output/spectra" "${configs[@]}"
        ;;
    controls)
        python motion_controls.py "$recovery" "$detector" "$cache" "$output/controls8" \
            --nside 8 --sectors 1 --degrees 4 6 8
        python motion_controls.py "$recovery" "$detector" "$cache" "$output/validation" \
            --nside 8 --sectors 1 --degrees 6 8 --combined --validation
        ;;
    maps)
        for name in Crab CenA cygX3; do
            python validate_motion.py "$cache/groups8/$name" "$output/newton" \
                --seed 2401 --pool --degrees 0 2 4 6 --strengths 30000
        done
        for name in "${fields[@]}"; do
            for seed in 2402 2403 2404; do
                python validate_motion.py "$cache/groups8/$name" "$output/map_validation" \
                    --seed "$seed" --pool --degrees 2 --strengths 30000
            done
        done
        ;;
    trials)
        for name in "${fields[@]}"; do
            python motion_trials.py "$cache/groups8/$name" "$output/trials" --seeds {3101..3132}
        done
        ;;
    window)
        for name in "${fields[@]}"; do
            python score_motion.py "$cache/groups8/$name" "$output/window" \
                --weights "$cache/window_weights" --degree 4 6 --window --first 3 --map-degree 2 --strength 30000
        done
        python motion_spectrum.py "$detector" "$cache/groups8" "$cache/rates" \
            "$cache/window_weights" "$output/window" "$output/window_spectra" "${configs[@]}"
        python motion_controls.py "$recovery" "$detector" "$cache" "$output/window_controls" \
            --nside 8 --sectors 1 --degrees 4 6 --window --validation
        ;;
    window-trials)
        for name in "${fields[@]}"; do
            python motion_trials.py "$cache/groups8/$name" "$output/window_trials" \
                --degree 4 6 --window --seeds {3101..3132}
        done
        ;;
    field)
        for first in 0 3; do
            for degree in 0 1; do
                python sky_field.py "$output" "$output/joint" "${configs[@]}" \
                    --first "$first" --degree "$degree"
            done
        done
        python motion_field.py "$cache" "$cache/groups8" "$cache/field_weights" "$output/joint" "${fields[@]}"
        ;;
    estimate)
        group="$cache/groups8/Crab"
        python - "$group" "$cache/Crab_combined.npy" <<'PY'
import sys
from pathlib import Path
import numpy as np
group = Path(sys.argv[1])
total = np.load(group/"background_counts.npy", mmap_mode="r") + np.load(group/"Crab_counts.npy", mmap_mode="r")
np.save(sys.argv[2], total)
PY
        python estimate_detector.py "$cache/Crab_combined.npy" "$group/Crab_model.npy" \
            "$group/groups.npz" "$cache/estimateCrab" --first 3
        python check_detector.py "$group" "$cache/estimateCrab" "$cache/frozen_weights/Crab_1.npy" "$output/review"
        ;;
    review)
        python summarize_motion.py "$output" "$output/review" --only original maps trials window window-trials
        ;;
    *)
        echo "Choose prepare, fit, controls, maps, trials, window, window-trials, field, estimate or review." >&2
        exit 2
        ;;
esac
