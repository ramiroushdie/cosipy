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
    *)
        echo "Choose prepare, fit, controls, maps or trials." >&2
        exit 2
        ;;
esac
