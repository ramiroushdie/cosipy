#!/usr/bin/env bash
# Start with the recovery, calibration and stress runs from the README.
set -euo pipefail
if [[ $# -ne 7 ]]; then
    echo "Usage: bash run_transfer.sh RECOVERY CALIBRATION STRESS EVENTS LIBRARY CACHE OUTPUT" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
recovery=$1
calibration=$2
stress=$3
events=$4
library=$5
cache=$6
output=$7
detector=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"]["detector_response"]["path"])' "$recovery/inputs.json")
nf="$events/continuum_response_sampled_from_nf_response_20EiEmbins_nside8.h5"
background="$events/Total_DC4_BG_3months_unbinned_data_filtered_with_SAAcut_withSAAbck.fits.gz"
mkdir -p "$output/events" "$output/live/events"
fields=(Crab CenA cygX3 NGC_4151 NGC_1068)
configs=()
raw=()
for name in "${fields[@]}"; do
    category=Extragalactic
    [[ "$name" == Crab || "$name" == cygX3 ]] && category=Galactic
    config="$library/DC4/sources/$category/$name/$name.source"
    configs+=("$config")
    prefix="$name"
    [[ "$name" == Crab ]] && prefix=Crab_DC4
    path="$events/${prefix}_3months_unbinned_data_filtered_with_SAAcut.fits.gz"
    raw+=("$path")
    if [[ "$name" == Crab ]]; then
        cp "$calibration/Crab_DC4.npz" "$output/events/Crab.npz"
    else
        python bin_dc4_background.py "$path" "$detector" "$nf" "$output/events/$name.npz"
    fi
    read -r lon lat <<< "$(python -c 'from continuum_sources import source_position; import sys; print(*source_position(sys.argv[1]))' "$config")"
    python prepare_energy.py "$recovery" "$output/folds/$name" --galactic "$lon" "$lat" --detector "$nf"
done
python cache_local_events.py "$recovery" "$stress/dc4.npz" "$cache/local" "${raw[@]}" "$background"
python prepare_local_response.py "$recovery" "$nf" "$cache/rates" "${configs[@]}"
python match_live_selection.py "$cache" "$background" "$calibration/full.npz" "$output/live/full.npz"
for i in "${!fields[@]}"; do
    name=${fields[i]}
    python match_live_selection.py "$cache" "${raw[i]}" "$output/events/$name.npz" "$output/live/events/$name.npz"
    python detector_groups.py "$cache" "$cache/groups" "$name"
    for degree in 0 1; do
        python sky_transfer.py "${configs[i]}" "$output/live" "$output/folds" "$output/sky" --degree "$degree"
        for seed in {2101..2105}; do
            python sky_transfer.py "${configs[i]}" "$output/live" "$output/folds" "$output/sky" --degree "$degree" --seed "$seed"
        done
    done
done
