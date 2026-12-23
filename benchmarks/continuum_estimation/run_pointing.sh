#!/usr/bin/env bash
# Use the transfer cache and output from run_motion.sh. Keep the new files separate.
set -euo pipefail
if [[ $# -ne 10 ]]; then
    echo "Usage: bash run_pointing.sh STAGE RECOVERY STRESS EVENTS LIBRARY TRANSFER_CACHE TRANSFER_OUTPUT CACHE OUTPUT DETECTOR" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
recovery=$2
stress=$3
events=$4
library="$5/DC4/sources"
transfer=$6
previous=$7
cache=$8
out=$9
detector=${10}
fields=(Crab CenA cygX3 NGC_4151 NGC_1068)
new=(4C71p07 3C454p3_low 3C454p3_high)
configs=()
extra=()
raw=()
for name in "${fields[@]}"; do
    folder=Extragalactic
    [[ "$name" == Crab || "$name" == cygX3 ]] && folder=Galactic
    configs+=("$library/$folder/$name/$name.source")
done
for name in "${new[@]}"; do
    extra+=("$library/Extragalactic/$name/$name.source")
    raw+=("$events/${name}_3months_unbinned_data_filtered_with_SAAcut.fits.gz")
done
link_input() {
    local source=$1 target=$2
    if [[ ! -e "$source" ]]; then
        echo "Missing input $source" >&2
        exit 1
    fi
    if [[ ! -e "$target" ]]; then
        ln -s "$(realpath "$source")" "$target"
    fi
    [[ "$source" -ef "$target" ]]
}
fit_modes() {
    python score_motion.py "$1/groups8/$2" "$out/fits" --weights "$cache/weights" \
        --degree 6 12 --window --first 3 --map-degree 2 --strength 30000
}
case "$stage" in
    prepare)
        mkdir -p "$cache/local" "$out/live/events"
        link_input "$previous/live/full.npz" "$out/live/full.npz"
        link_input "$transfer"/local/Total_DC4_BG_*.npy "$cache/local/$(basename "$transfer"/local/Total_DC4_BG_*.npy)"
        python cache_local_events.py "$recovery" "$stress/dc4.npz" "$cache/local" "${raw[@]}"
        python prepare_local_response.py "$recovery" "$detector" "$cache/rates" "${extra[@]}"
        python detector_groups.py "$cache" "$cache/groups8" 4C71p07 --nside 8 --sectors 1
        python split_continuum_states.py "$cache" "$cache/states" "${extra[1]}" "${extra[2]}"
        cp "$cache/states/selection.csv" "$out/selection.csv"
        link_input "$transfer/groups8/Crab" "$cache/groups8/Crab"
        for file in "$transfer"/rates/Crab.npy "$transfer"/rates/Crab_path.npz "$transfer"/local/Crab_DC4*.npy; do
            link_input "$file" "$cache/${file#"$transfer"/}"
        done
        ;;
    sky)
        original=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"]["detector_response"]["path"])' "$recovery/inputs.json")
        python bin_dc4_background.py "${raw[0]}" "$original" "$detector" "$out/4C71p07.npz"
        python match_live_selection.py "$cache" "${raw[0]}" "$out/4C71p07.npz" "$out/live/events/4C71p07.npz"
        python prepare_energy.py "$recovery" "$out/folds/4C71p07" --galactic 143.540759 34.425671 --detector "$detector"
        for first in 0 3; do
            for degree in 0 1; do
                python sky_transfer.py "${extra[0]}" "$out/live" "$out/folds" "$out/sky_$first" \
                    --first "$first" --degree "$degree"
            done
        done
        ;;
    fit)
        for name in "${fields[@]}"; do
            fit_modes "$transfer" "$name"
        done
        for name in "${new[@]}"; do
            work="$cache"
            [[ "$name" != 4C71p07 ]] && work="$cache/states"
            fit_modes "$work" "$name"
            python score_motion.py "$work/groups8/$name" "$out/reference" --weights "$cache/ref_weights" \
                --degree 6 8 --first 3 --map-degree 2 --strength 30000
            for seed in 2402 2403 2404; do
                python validate_motion.py "$work/groups8/$name" "$out/map_validation" \
                    --seed "$seed" --pool --degrees 2 --strengths 30000
            done
        done
        ;;
    spectra)
        python pointing_spectrum.py "$detector" "$transfer" "$cache/weights" "$out/fits" \
            "$out/spectra" "${configs[@]}" --block 12
        for name in quasar states; do
            work="$cache"
            files=("${extra[0]}")
            if [[ "$name" == states ]]; then
                work="$cache/states"
                files=("${extra[1]}" "${extra[2]}")
            fi
            python pointing_spectrum.py "$detector" "$work" "$cache/weights" "$out/fits" \
                "$out/$name" "${files[@]}" --block 16
            python pointing_spectrum.py "$detector" "$work" "$cache/ref_weights" "$out/reference" \
                "$out/ref_$name" "${files[@]}" --block 16 --reference
        done
        ;;
    controls)
        python pointing_controls.py "$recovery" "$detector" "$transfer" "$out/controls"
        ;;
    field)
        python motion_field.py "$transfer" "$transfer/groups8" "$cache/reference_field_weights" \
            "$out/field_baseline" "${fields[@]}"
        python motion_field.py "$transfer" "$transfer/groups8" "$cache/field_weights" \
            "$out/joint" "${fields[@]}" --compare-pointing
        python motion_field.py "$cache" "$cache/groups8" "$cache/pair_reference_weights" \
            "$out/pair_baseline" Crab 4C71p07
        python motion_field.py "$cache" "$cache/groups8" "$cache/pair_weights" \
            "$out/pair" Crab 4C71p07 --compare-pointing
        ;;
    review)
        python summarize_pointing.py "$previous" "$out" "$out/review"
        ;;
    *)
        echo "Choose prepare, sky, fit, spectra, controls, field or review." >&2
        exit 2
        ;;
esac
