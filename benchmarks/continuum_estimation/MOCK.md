# What happens in the full DC4 mock observation?

I fit 14 weeks of simulated COSI events. I wanted to check whether a better background prediction also gave me a better source spectrum.

- I started with 182,327,971 events. I excluded 124 at zero live time. The source fit uses 127,076,019 events between 206.914 and 10,000 keV in measured energy.
- I used the observed counts, pointing history and folded source responses for each fit. I opened the individual component lists separately to account for the fitted flux. I used what I learned from that check to develop the longer source list.
- I fit the Crab in three true-energy bands. Each band keeps the library spectral shape within its limits. The nominal 300–1,000 keV integral is 0.00773211 photons cm⁻² s⁻¹.
- I compared the same ten templates with three ways of weighting the detector angles. These are fractional flux errors on one simulation.

| Detector fit | 100–300 keV | 300–1,000 keV | 1,000–10,000 keV |
| --- | ---: | ---: | ---: |
| Average of degrees 6 and 8 | +1.50% | +11.36% | +20.10% |
| Degrees 7–12 | +11.16% | +9.55% | +13.92% |
| Degrees 7–12 with the pointing integral | +3.12% | +0.89% | +3.04% |

I kept the original reference because the alternatives increased the RMS flux at empty positions in the [earlier control test](README.md#what-changes-when-i-integrate-the-pointing).

## What broke in Cygnus

- I fit one amplitude per spectrum in this check. I kept signed coefficients to see when the model subtracts too much. A value of one means I recovered the nominal 300–1,000 keV flux.
- I added the hard state of Cygnus X-1, then MAXI J1820+070 with its light curve. Their templates come from the DC3 library used for these DC4 components. I used an unpolarized response. Both spectra include polarized components in the source definitions.
- I used the [same linear interpolation fallback as MEGAlib](https://github.com/zoglauer/megalib/blob/11b797167eecb88ae84b63a852edf5a466d964ae/src/global/misc/src/MFunction.cxx#L187-L198) when a log spectrum includes zero intensities.

| Fitted X-3 amplitude | 8 templates | Add X-1 | Add MAXI |
| --- | ---: | ---: | ---: |
| Original | 15.61 | −1.39 | −4.07 |
| Degrees 7–12 | 24.92 | 5.04 | −2.58 |
| With pointing integral | 22.87 | 3.62 | −3.85 |

- In the last row, the X-3 events themselves contributed 0.92 with both nine and ten templates. Adding MAXI moved its contribution from +5.93 to −1.52. X-1 still contributed −3.05.
- I let every neighbor have its own scale in each measured-energy bin. The X-3 estimate stayed negative. Keeping all 30 scatter angles gave the two-neighbor correction a smaller counting error, but it still recovered 5.96 times the nominal X-3 flux.
- I used the pointing fit and an 80/20 event split to check the count prediction. Adding MAXI lowered held-out deviance by 0.0377% with the combined graph and wider averaging. The source fit and the count prediction answer different questions.

## What each stage does

| Stage | Input and check |
| --- | --- |
| `weeks`, `baseline` | [Read the event lists](mock_cache.py), check the 15 s history and bin local detector directions at NSIDE 8 in RING order. Fold the Crab bands, then fit five and eight components. |
| `neighbor`, `maps` | Add X-1. [Propagate shared counting noise](mock_covariance.py) and [solve jointly](mock_fit.py). Use the nonnegative solution and ordinary positive exposures for [count maps](mock_map.py). |
| `audit`, `catalog` | Check the simulated events by time and detector cell, including repeated events in one bin. Audit the 62 remaining component files after the nine-template fit. |
| `variable`, `attribute`, `variable-maps` | [Apply the MAXI light curve](mock_variable.py), refit ten templates, split each signed amplitude by component and check the full maps against the simulated remainder. |
| `split`, `split-variable` | [Split individual events](mock_split.py) with seed 2420. Refit all training weights and covariance. Predict the remaining counts at 20/80 of the training exposure. |
| `verify` | Compare paired [deviance differences](mock_precision.py) and apply [frozen training weights](mock_unseen.py) to the held-out events. |
| `control`, `allocation` | Check times when the two bright neighbors have zero modeled visibility. Test zero, one and three [updates to the background fractions](allocate_background.py). |
| `scatter` | Retain scatter angles in the X-3 score, check the full covariance and test [uncertainty in the bright-source contributions](response_variance.py). |
| `angles` | Trace the [bright-source response difference](scatter_audit.py) by energy and scatter angle, then [drop one sector at a time](scatter_cuts.py) from the X-3 measurement. |
| `review` | Check [source fits and map comparisons](summarize_mock.py), vary the [neighbor spectra](neighbor_spectra.py), test [smooth response corrections](response_sensitivity.py) and rebuild three figures and a one-page summary. |

## How I rerun it

I use the [DC4 products](https://github.com/cositools/cosi-data-challenges/blob/60823ce2c94432194cb4f7b7f1638196deda3b3c/data-products/README.md) and this [source library revision](https://github.com/cositools/cosi-sim/tree/28d28eeb8a011231ab16007c0752e04bbcdc76d4/cosi_sim/Source_Library). I start in `benchmarks/continuum_estimation` with the transfer, pointing and graph runs from the [README](README.md).

- Set `RECOVERY` to the folder with `inputs.json` for the history and `STRESS` to the folder with `dc4.npz`. Set `DETECTOR` to `continuum_response_sampled_from_nf_response_20EiEmbins_nside8.h5`.
- Set `LIBRARY` to `cosi_sim/Source_Library`, `WEEKS` to the folder with all 14 filtered weekly FITS files and `EVENTS` to the folder with the hard-state X-1 event list.
- Set `TRANSFER` and `POINTING` to the corresponding cache roots, `GRAPH_RESULTS` to the graph output root and `OTHER` to a folder with just the 62 additional FITS files. Include MAXI in that folder. Exclude the other nine source components and the background.
- Export the paths before running. Use separate writable locations for `cache` and `out`. The cache includes event arrays, response cubes and fitted weights. I keep those outside Git.

```bash
for stage in weeks baseline neighbor maps audit catalog variable attribute variable-maps \
             split split-variable verify control allocation scatter angles review
do
  bash run_mock.sh "$stage" "$cache" "$out" || exit 1
done
python plot_mock.py "$out/variable" "$out/variable/figures"
python plot_mock_brief.py "$out/variable" "$out/variable/figures"
python plot_scatter.py "$out/scatter" "$out/scatter/figures"
```

- `variable/review/estimates.csv` keeps the exposure fraction, source count and fit type. `integrated` sums the scores over energy. `fixed` uses their measured-energy dependence. `free` lets the three Crab bands vary.
- `variable/parts.csv` gives the signed contribution of each group of simulated events. `train_variable/unseen.csv` keeps the training and held-out estimates side by side. `variable/review/heldout.csv` scores predictions of total counts.
- I report counting errors conditional on the fitted weights. Reusing one sky for several splits measures sensitivity to resampling. I still need separate observations to check coverage.

## Do both margins need to match?

- The original modulation preserves the fitted count at each pointing. It changes the distribution over detector directions slightly. I tried [iterative proportional fitting](balance_maps.py) to match both distributions in each energy and scatter-angle plane.
- I reused the training scales and repeated the same splits. I checked the unmodified prediction against each saved deviance. The largest sum of absolute differences in a direction distribution fell from 0.00228 to less than 10⁻¹² in two updates.
- The balanced map improved held-out prediction in 7 of 24 controlled comparisons and none of the three full mock fits. The median change in deviance was about 0.00003% in both groups. I kept the original model.
- Run `bash run_mock.sh balance "$cache" "$out"` after the graph and mock comparisons. [The review](check_balance.py) checks all 27 pairs and 11 full-resolution projections. I use the original signed weights throughout.

## Which angles mattered for X-3?

- I held the joint weights fixed and divided the difference between simulated and expected contributions by measured energy and scatter angle. I report the change in multiples of the nominal X-3 flux.
- In the X-3 measurement, the X-1 mismatch contributed −3.97. Its own measurement offset that by +0.80 and the other eight together by +0.11. The net contribution was −3.05.
- For both X-1 and MAXI the strongest negative contribution came from 30–60° in the first three fitted energy bins, 206.9–428.1 keV.
- I tested all six 30° sectors. Omitting 30–60° in those three bins changed the six-sector estimate from −3.85 ± 0.43 to −3.47 ± 0.54. I kept the original selection. Every single-sector removal still gave a negative estimate.
