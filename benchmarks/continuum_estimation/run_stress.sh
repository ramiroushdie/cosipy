#!/usr/bin/env bash
# Run from benchmarks/continuum_estimation with the COSIPY environment active.
set -eu
if [ "$#" -ne 5 ]; then
    echo "Usage: bash run_stress.sh RECOVERY OUTPUT DC4_EVENTS DC4_SMOOTH NF_RESPONSE" >&2
    exit 2
fi

recovery=$1
output=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
detector=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"]["detector_response"]["path"])' "$recovery/inputs.json")
mkdir -p "$output"
python prepare_energy.py "$recovery" "$output"
python prepare_energy.py "$recovery" "$output" --detector "$5"
python bin_dc4_background.py "$3" "$detector" "$5" "$output/dc4.npz" --smooth "$4"
python stress_fields.py "$recovery" "$output"
for rank in 8 12; do
    python joint_spectra.py "$recovery" "$output" "$output" --rank "$rank"
done
for separation in 5 15 45 90; do
    python prepare_energy.py "$recovery" "$output" --separation "$separation"
    python stress_fields.py "$recovery" "$output" --separation "$separation"
done
for seed in 0 1 2; do
    python cone_graph.py "$recovery" "$output" --seed "$seed"
done
for seed in 501 502 503; do
    python stress_recovery.py "$recovery" "$output" --case dc3 --rank 8 --profile --seed "$seed"
    for background in dc3 matched smooth; do
        python stress_recovery.py "$recovery" "$output" --case "$background" --profile --seed "$seed"
    done
    for background in dc4 alternate; do
        python stress_recovery.py "$recovery" "$output" --case "$background" --seed "$seed"
    done
done
for background in dc3 smooth dc4 alternate; do
    python stress_angles.py "$recovery" "$output" "$output" --case "$background"
done
python compare_modes.py "$recovery" "$output"
python leakage_spectra.py "$recovery" "$output"
for background in dc3 dc4 alternate; do
    python compare_modes.py "$recovery" "$output" --case "$background"
    for seed in 801 802 803; do
        for fraction in 0.25 0.4 0.6; do
            if [ "$background" = alternate ] && [ "$fraction" = 0.25 ]; then
                continue
            fi
            python leakage_recovery.py "$recovery" "$output" --case "$background" --seed "$seed" --fraction "$fraction"
        done
    done
done
for background in dc3 dc4; do
    for seed in 901 902 903; do
        python stress_shape.py "$recovery" "$output" "$output" --case "$background" --seed "$seed"
    done
done
python plot_stress.py "$output"
