#!/usr/bin/env bash
# Reuse the pointing and transfer caches. Keep raw files outside the repository.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash run_mock.sh STAGE CACHE OUTPUT" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
root=$2
out=$3
base=${BASE_CACHE:-$root/base}
initial=${BASE_RESULTS:-$out/base}
cyg=${CYG_CACHE:-$root/cygnus}
nine=${CYG_RESULTS:-$out/cygnus}
variable=${VARIABLE_CACHE:-$root/variable}
ten=${VARIABLE_RESULTS:-$out/variable}
train=${TRAIN_CACHE:-$root/train}
split=${TRAIN_RESULTS:-$out/train}
expanded=${EXTRA_CACHE:-$root/train_variable}
joint=${EXTRA_RESULTS:-$out/train_variable}
control=${CONTROL_CACHE:-$root/control}
test=${CONTROL_RESULTS:-$out/control}
allocation=${ALLOCATION_RESULTS:-$out/allocation}
scatter=${SCATTER_RESULTS:-$out/scatter}
methods=(frozen limited pointing)
mkdir -p "$root" "$out"

case "$stage" in
    weeks)
        python mock_cache.py "$WEEKS" "$TRANSFER/rates/pointing.npz" "$base/weeks" "$initial/weeks"
        python mock_inputs.py "$TRANSFER" "$POINTING" "$base" "$initial"
        python mock_bands.py "$DETECTOR" "${CRAB_SOURCE:-$LIBRARY/DC4/sources/Galactic/Crab/Crab.source}" "$base"
        ;;
    baseline)
        python mock_score.py "$base" "$initial"
        python mock_project.py "$base" "$initial"
        for method in frozen limited; do
            python mock_covariance.py "$base" "$initial" --method "$method"
        done
        python mock_fit.py "$base" "$initial"
        ;;
    neighbor)
        mkdir -p "$cyg" "$nine"
        python prepare_local_response.py "$RECOVERY" "$DETECTOR" "$cyg/rates" \
            "${X1_SOURCE:-$LIBRARY/DC3/sources/Galactic/cygX1_hard/cygX1_hard.source}"
        for step in prepare project covariance fit; do
            python mock_cygnus.py "$step" "$base" "$initial" "$cyg" "$nine"
        done
        ;;
    maps)
        for step in prepare "${methods[@]}"; do
            python mock_map.py "$cyg" "$nine" --stage "$step"
        done
        ;;
    audit)
        python cache_local_events.py "$RECOVERY" "$STRESS/dc4.npz" "$cyg/local" \
            "$EVENTS/cygX1_hard_3months_unbinned_data_filtered_with_SAAcut.fits.gz"
        python mock_composition.py "$TRANSFER" "$POINTING" "$cyg" "$nine" --save-other
        for step in frozen limited combine; do
            python mock_attribution.py "$TRANSFER" "$POINTING" "$initial" "$cyg" "$nine" --stage "$step"
        done
        python check_mock_map.py "$TRANSFER" "$POINTING" "$cyg" "$nine"
        ;;
    catalog)
        python cache_local_events.py "$RECOVERY" "$STRESS/dc4.npz" "$cyg/extra" "$OTHER"/*.fits.gz
        for step in frozen limited combine; do
            python mock_catalog.py "$cyg" "$nine" --stage "$step"
        done
        ;;
    variable)
        maxi="${MAXI_DIR:-$LIBRARY/DC3/sources/Galactic/MAXIJ1820}"
        python prepare_local_response.py "$RECOVERY" "$DETECTOR" "$variable/rates" "$maxi/MAXIJ1820.source"
        python mock_variable.py prepare "$cyg" "$nine" "$variable/full" "$ten" \
            --raw "$variable/rates" --curve "$maxi/MAXIJ1820_LC.dat"
        for step in project covariance fit; do
            python mock_variable.py "$step" "$cyg" "$nine" "$variable/full" "$ten"
        done
        python overlap.py "$ten" "$ten/overlap"
        ;;
    attribute)
        for step in frozen limited combine; do
            python check_variable.py "$TRANSFER" "$POINTING" "$cyg" "$nine" "$variable/full" "$ten" --stage "$step"
        done
        python overlap.py "$ten" "$ten/overlap" --evaluate
        ;;
    split)
        python mock_split.py split "$train" "$split" --initial "$cyg" --seed 2420
        for step in score project covariance fit; do
            python mock_split.py "$step" "$train" "$split"
        done
        python mock_prediction.py "$cyg" "$train" "$split" --stage prepare
        for method in "${methods[@]}"; do
            python mock_prediction.py "$cyg" "$train" "$split" --stage "$method"
        done
        ;;
    split-variable)
        python mock_variable.py prepare "$train" "$split" "$expanded" "$joint" \
            --raw "$variable/rates" --curve "${MAXI_DIR:-$LIBRARY/DC3/sources/Galactic/MAXIJ1820}/MAXIJ1820_LC.dat"
        for step in project covariance fit; do
            python mock_variable.py "$step" "$train" "$split" "$expanded" "$joint"
        done
        python overlap.py "$joint" "$joint/overlap" --fraction .8
        python mock_prediction.py "$cyg" "$train" "$split" --stage variable --additional "$expanded"
        for method in "${methods[@]}"; do
            python mock_prediction.py "$cyg" "$train" "$split" --stage "$method" --additional "$joint"
        done
        ;;
    variable-maps)
        python mock_prediction.py "$cyg" "$train" "$split" --stage variable --additional "$variable/full"
        for method in "${methods[@]}"; do
            python mock_map.py "$cyg" "$ten" --stage "$method" --variable
        done
        python check_mock_map.py "$TRANSFER" "$POINTING" "$cyg" "$ten" --original-results "$nine"
        ;;
    verify)
        for method in "${methods[@]}"; do
            python mock_precision.py "$cyg" "$train" "$split" "$joint" --method "$method"
        done
        for step in frozen limited combine; do
            python mock_unseen.py "$train" "$split" "$expanded" "$joint" --stage "$step"
        done
        ;;
    control)
        for step in prepare score project covariance fit; do
            python occultation.py "$step" "$variable/full" "$control" "$test"
        done
        python check_occultation.py "$TRANSFER" "$cyg" "$control" "$test"
        ;;
    balance)
        balance=${BALANCE_RESULTS:-$out/balance}
        for name in Crab CenA cygX3 NGC_4151 NGC_1068 4C71p07 3C454p3_low 3C454p3_high; do
            work="$TRANSFER"
            weights="$TRANSFER/frozen_weights"
            if [[ "$name" == 4C71p07 || "$name" == 3C454p3_* ]]; then
                work="$POINTING"
                weights="$POINTING/ref_weights"
                if [[ "$name" == 3C454p3_* ]]; then
                    work="$POINTING/states"
                fi
            fi
            python balance_maps.py "$balance/cases" --field "$work/groups8/$name" "$weights" "$GRAPH_RESULTS"
        done
        python balance_maps.py "$balance/cases" --mock "$cyg" "$train" "$joint"
        for step in mock review; do
            python check_balance.py "$step" "$cyg" "$ten" "$GRAPH_RESULTS" "$balance"
        done
        ;;
    allocation)
        mkdir -p "$allocation/splits" "$allocation/checks"
        for method in "${methods[@]}"; do
            python allocate_background.py "$allocation/splits" --mock "$cyg" "$train" "$split" "$joint" --method "$method"
        done
        for seed in 2410 2411 2412; do
            python allocate_background.py "$allocation/splits" --crab "$TRANSFER/groups8/Crab" --seed "$seed"
        done
        for step in Crab "${methods[@]}" review; do
            python check_allocation.py "$TRANSFER" "$POINTING" "$cyg" "$allocation" --stage "$step" \
                --graph "$GRAPH_RESULTS" --joint "$joint"
        done
        ;;
    scatter)
        for step in full train test project; do
            python scatter_scores.py "$step" "$variable/full" "$ten" "$expanded" "$joint" "$scatter" \
                --heldout "${train}_heldout"
        done
        python scatter_fit.py "$ten" "$joint" "$scatter"
        python scatter_scores.py components "$variable/full" "$ten" "$expanded" "$joint" "$scatter" \
            --labels "$TRANSFER" "$POINTING" "$cyg"
        python scatter_fit.py "$ten" "$joint" "$scatter" --evaluate
        python response_variance.py "$ten" "$joint" "$scatter"
        ;;
    angles)
        for name in cygX1_hard MAXIJ1820; do
            python scatter_audit.py "$variable/full" "$ten" "$cyg" "$scatter" --source "$name"
        done
        python scatter_cuts.py "$ten" "$joint" "$scatter"
        python plot_scatter.py "$scatter" "$scatter/figures"
        ;;
    review)
        python summarize_mock.py "$initial" "$nine" "$ten" "$split" "$joint" "$ten/review"
        python response_sensitivity.py "$variable/full" "$ten" "$joint" "$ten/review"
        python neighbor_spectra.py "$ten" "$joint" "$ten/review"
        python plot_mock.py "$ten" "$ten/figures"
        python plot_mock_brief.py "$ten" "$ten/figures"
        ;;
    *)
        echo "See MOCK.md for the stages and their inputs." >&2
        exit 2
        ;;
esac
