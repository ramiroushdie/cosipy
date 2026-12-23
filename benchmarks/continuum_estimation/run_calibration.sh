#!/usr/bin/env bash
# Run from benchmarks/continuum_estimation after preparing the stress-test inputs.
set -eu
if [ "$#" -ne 6 ]; then
    echo "Usage: bash run_calibration.sh RECOVERY ENERGY STRESS EVENTS LIBRARY OUTPUT" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
recovery=$1
energy=$2
stress=$3
events=$4
library=$5
output=$6
mkdir -p "$output"
cp "$library/DC3/sources/Galactic/crab_baseline/"{crab_baseline.source,crab_spec.dat} "$output/"
cp "$library/DC4/sources/Galactic/Crab/"{Crab.source,Crab_Ne_spec.dat,Crab_P1_spec.dat,Crab_P2_spec.dat,Crab_Brg_spec.dat} "$output/"
detector=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs"]["detector_response"]["path"])' "$recovery/inputs.json")
nf="$events/continuum_response_sampled_from_nf_response_20EiEmbins_nside8.h5"
for component in CosmicPhotons GalTotal_SA100_F98 SecondaryElectrons Crab_DC4; do
    python bin_dc4_background.py "$events/${component}_3months_unbinned_data_filtered_with_SAAcut.fits.gz" \
        "$detector" "$nf" "$output/$component.npz"
done
python calibration_inputs.py "$stress/dc4.npz" "$output"
for seed in {1101..1110}; do
    python calibrate_continuum.py "$recovery" "$output" --case dc3 --profile --seed "$seed"
done
for field in dc3 folded full exclusive; do
    for seed in {1201..1205}; do
        python calibrate_continuum.py "$recovery" "$output" --case "$field" --seed "$seed" --profile
        for model in rank8 rank12; do
            python calibrate_continuum.py "$recovery" "$output" --case "$field" --seed "$seed" --model "$model"
        done
    done
done
python score_calibration.py "$output"
for degree in 0 1; do
    for field in dc3 full exclusive; do
        python compare_source_shapes.py "$recovery" "$energy" "$output" --case "$field" --degree "$degree"
        if [ "$field" != dc3 ]; then
            python compare_source_shapes.py "$recovery" "$stress" "$output" --case "$field" --degree "$degree" --alternate
        fi
    done
done
for field in full exclusive; do
    for seed in {1301..1305}; do
        python check_dc4_response.py "$energy" "$output" --case "$field" --grid tutorial --seed "$seed"
        python check_dc4_response.py "$stress" "$output" --case "$field" --grid alternate --seed "$seed"
    done
done
for seed in {1301..1305}; do
    python check_dc4_response.py "$stress" "$output" --case full --grid alternate --seed "$seed" --faint-dipole
done
python score_responses.py "$output"
