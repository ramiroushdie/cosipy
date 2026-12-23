# Testing continuum background estimates on the DC3 Crab

- I use the [DC3 Crab tutorial](https://cositools-cosipy.readthedocs.io/en/latest/tutorials/background_estimation/continuum_estimation/BG_estimationNN_example.html) to check the fill and the recovered spectrum against the simulated background.

## Run the comparison

- Python 3.12+, COSIPY and the ML extras for the GCN.
- `--fetch` checks the four inputs in `inputs/`. I keep outputs in `results/`.

```bash
cd benchmarks/continuum_estimation
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run_interp_baseline.py --fetch
python run_harmonic_baseline.py
python run_poisson_baseline.py
python run_poisson_baseline.py --strengths 0.003 0.01 0.03 \
  --output-dir results/dc3_poisson_0p6_lower_strengths
python analyze_mask_geometry.py
python compare_crab_spectra.py \
  --background interpolation results/dc3_interp_0p6/interp_estimated_bg.h5 \
  --background harmonic results/dc3_harmonic_0p6/harmonic_estimated_bg.h5 \
  --background poisson_graph results/dc3_poisson_0p6/poisson_estimated_bg.h5 \
  --background poisson_graph_lower_strength results/dc3_poisson_0p6_lower_strengths/poisson_estimated_bg.h5
python -m pytest -q test_crab_benchmark.py test_poisson_baseline.py test_crab_spectrum.py
```

- Corrected GCN — `python run_nn_baseline.py --epochs 20 --seed 0`.
- Original GCN — same settings on `742e316430d457219796eaed71f0f5e3fb16ceb5`, separate output directory.
- CPU runs used PyTorch 2.7.0+cpu and PyG 2.7.0. One epoch checks the setup.

## What I found

- 60% containment masked 75,410 cells.
- I compared 300–1,000 keV photon flux with the simulated-background fit for each setup.

| Background | Masked count bias | MAE per masked cell | Fitted flux shift |
| --- | ---: | ---: | ---: |
| DC3 interpolation | −0.30% | 66.76 | +7.95% |
| HEALPix harmonic | −2.45% | 62.84 | −33.95% |
| Poisson graph, strength 0.03 | −3.09% | 67.35 | −38.79% |
| Poisson graph, strength 0.003 | −3.07% | 66.70 | −38.18% |
| Original GCN, 20 epochs per plane | −29.42% | 539.35 | — |
| Corrected GCN, 20 epochs per plane | −70.00% | 793.39 | — |

- Harmonic gave me the smallest cell error here. Interpolation came closest on flux.
- I selected Poisson smoothing on connected holdouts outside the mask. Weaker smoothing still left the flux about 38% low.

- I fit a power law and a background multiplier inside the mask using the precomputed response.
- The GCN fix kept held-out counts out of the inputs. Error increased on this seed after 20 epochs per plane.

## Check how the background moves the Crab flux

```bash
python diagnose_crab_flux.py
```

- I scanned 40–90% containment on the masked and all-cell power laws.
- I compared fitted shifts with predictions from the normalization and index derivatives.
- I filled background alone, then background plus Crab. I checked both linear fills on Crab alone.

- For the tutorial I used the full detector response, spacecraft history and fixed Band shape. I let both amplitudes float.

```bash
python compare_tutorial_fits.py \
  --detector-response /path/to/tutorial-response.h5 \
  --orientation /path/to/tutorial-orientation.fits \
  --spectral-model /path/to/crab_DC2_astromodel.yaml \
  --background interpolation results/dc3_interp_0p6/interp_estimated_bg.h5 \
  --background harmonic results/dc3_harmonic_0p6/harmonic_estimated_bg.h5 \
  --background poisson_0.03 results/dc3_poisson_0p6/poisson_estimated_bg.h5
```

## Fit the source and background together

- I fit the folded source and background together. Rank 8 gave me the lowest held-out count deviance.

| Estimate | Masked power law | All-cell power law | ΔΓ | Fixed Γ = 2.2 | Tutorial Band |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpolation | +7.95% | +18.63% | +0.031 | +21.04% | +20.81% |
| Residual GCN, median of 3 seeds | +7.33% | +12.99% | +0.045 | +16.33% | +16.22% |
| Joint, 1 pattern | — | +24.89% | +0.438 | +58.46% | +64.04% |
| Joint, 4 patterns | — | +0.48% | +0.124 | +5.84% | +10.16% |
| Joint, 6 patterns | — | −2.31% | +0.074 | +0.93% | +5.12% |
| Joint, 8 patterns | — | +2.25% | +0.003 | +2.44% | +5.90% |

- GCN — two graph convolutions across 300 planes, correction capped at ±25%. Zero correction reproduces interpolation. Visible cells and zero baselines stay fixed.
- I hid the source and rotated targets before interpolation and scaling. I used 90° and 180° for training and 270° on every fifth plane for validation.

- Joint fit — all cells including zeros, positive background, separate plane levels and shared angular patterns.
- I initialized both factors by SVD after centering and scaling for Poisson noise. Quadratic penalty strength was 1.
- I used the simulated background for scoring, reference fits and injections.

### Rerun

- I save the Band prediction and power-law response once using the same tutorial files.

```bash
out=results/recovery
python prepare_recovery.py --output-dir "$out" \
  --detector-response /path/to/tutorial-response.h5 \
  --orientation /path/to/tutorial-orientation.fits \
  --spectral-model /path/to/crab_DC2_astromodel.yaml
python compare_recovery.py "$out"
python plot_recovery.py "$out"
for rank in 1 4 6 8
do
  python check_injections.py "$out" --rank "$rank"
  python check_slope.py "$out" --rank "$rank"
done
python check_injections.py "$out" --rank 8 --matched
for seed in 104 105 106
do
  python check_fill_leakage.py "$out" --seed "$seed"
done
python compare_folding.py "$out" --spectral-model /path/to/crab_DC2_astromodel.yaml \
  --background interpolation results/dc3_interp_0p6/interp_estimated_bg.h5 \
  --background harmonic results/dc3_harmonic_0p6/harmonic_estimated_bg.h5 \
  --background poisson results/dc3_poisson_0p6/poisson_estimated_bg.h5
python -m pytest -q test_joint_recovery.py test_residual_recovery.py
```

- I split the counts 80/20 with seed 731.
- I paired the background draws across methods. Band seeds were 104–106 and power-law seeds were 204–206 at Γ = 2.2.
- One Crab here is 0.00923970 photons cm⁻² s⁻¹ from 300 to 1,000 keV.

- Rank 8 gave me 0, 0.2804 and 0.9804 Crab for injections of 0, 0.3 and 1. All six positive injections missed the nominal one-sigma interval.
- I refit the background at the injected scale and checked twice the penalized objective change against 1. Fill errors assume a fixed map.

- Harmonic shifted Γ by +0.714. Fixing Γ at 2.2 moved the all-cell flux shift from −1.79% to +65.91%. Band gave +68.72% with the precomputed response and +68.43% with the full response.

### Does a spiking GCN recover more of the Crab spectrum?

- I kept interpolation on each latitude ring. The 152 cells on fully hidden rings kept the original fill.
- I replaced the first ReLU with a spiking unit and used a [surrogate gradient](https://arxiv.org/abs/1901.09948). DC3 has one time bin, so I used eight constant-current steps.

- Same graph, patches, 20 updates and 60% mask. I report medians for seeds 0–2.

| Fill and correction | Masked power law | All-cell power law | All-cell ΔΓ | All-cell Band |
| --- | ---: | ---: | ---: | ---: |
| DC3 interpolation | +7.95% | +18.63% | +0.031 | +20.81% |
| DC3 + continuous GCN | +7.33% | +12.99% | +0.045 | +16.22% |
| DC3 + spiking GCN | +6.94% | +13.56% | +0.043 | +16.63% |
| Latitude ring | +6.22% | +17.12% | +0.026 | +18.90% |
| Ring + continuous GCN | +5.77% | +13.69% | +0.035 | +16.11% |
| Ring + spiking GCN | +4.84% | +13.33% | +0.034 | +15.82% |
| Four shared angular patterns | −0.72% | −4.60% | +0.066 | −0.26% |

- With no source I got 0.376 Crab from the continuous GCN and 0.377 from spikes.
- For spikes, restoring the known background outside the mask gave 0.377. Restoring it inside gave 0.00023. I refit both amplitudes each time.

- I picked rank 4 after seeing the bright Crab fits. It gave me 0.176 Crab on background alone.
- Ranks 2, 6 and 8 shifted Band flux by +31.17%, +22.59% and +56.74%. Rank 2 won two of three rotated holdouts.

- I used the prepared inputs above, latitude rings for the GCNs and rank 4 for the shared fill. I held model seed 0 fixed across injections.

```bash
run=results/spiking
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for method in fill continuous spiking
do
  python compare_spiking.py "$out" "$run" --method "$method"
  python compare_spiking.py "$out" "$run" --method "$method" --ring
done
for rank in 2 4 6 8
do
  python compare_spiking.py "$out" "$run" --method patterns --rank "$rank"
done
python validate_patterns.py "$out" "$run"
for method in fill continuous spiking patterns
do
  for seed in 307 308 309
  do
    python check_spike_injections.py "$out" "$run" --method "$method" --seed "$seed"
  done
done
```

### What changes when I have event times?

- I predicted total 300–1,000 keV counts in the next 15 seconds using two minutes of DC4 history in three bands.
- I trained on days 1–4, chose the epoch on day 5 and scored 9,288 windows on days 6–7. I excluded windows crossing gaps or splits.
- Mean Poisson deviance was 1.124 for the rolling average, 1.067 for regression, 1.041 for continuous units and 1.036 for spikes. Neural results are medians over seeds 0–2.

```bash
python bin_week.py --events /path/to/week-one-filtered-events.fits.gz \
  --orientation /path/to/15s-spacecraft-history.fits --output "$run"
python temporal_counts.py "$run"
python -m pytest -q test_residual_recovery.py test_masked_patterns.py test_temporal_counts.py
```

### Where does the false Crab signal come from?

- I split the full Band prediction into ten true-energy bins. Their sum matches the saved response in every cell.
- On background alone, 100–398 keV accounted for 92–94% of the spiking GCN’s fitted Band amplitude across seeds 307–309.
- I replaced masked zeros with the visible plane mean capped at one count. The median dropped from 0.377 to 0.341 Crab. The low-energy contribution barely moved.
- I also learned two patterns per measured energy. Rank 2 won all three rotated holdouts among ranks 2, 4, 6 and 8. I still got 0.325 Crab on the null.
- `band_contribution` splits the fixed-shape fit using its Poisson score after fitting the background level. Terms can be negative. I leave them blank at the source boundary.
- `free_scale` comes from a separate fit with ten source amplitudes and one background level. `flux` is the photon flux in each true-energy bin in photons cm⁻² s⁻¹.

```bash
energy=results/energy
python prepare_energy.py "$out" "$energy"
python validate_patterns.py "$out" "$energy" --per-energy
for seed in 307 308 309
do
  python energy_trials.py "$out" "$energy" --seed "$seed"
done
```

### Which scatter angles drive the excess?

- I picked 84–90° and the surrounding 78–102° range on background draw 307. The peak moved between 84–90° and 90–96° across six draws from the same DC3 map.
- On fresh draws 407–409, 78–102° accounted for 44–46% of the spiking GCN’s signed 100–398 keV contribution. The first two measured bins accounted for 91–92% of that range.
- I used four shared patterns inside the masked 78–102° cells and kept the spiking fill elsewhere. The median false Band signal fell from 0.371 to 0.258 Crab. Four patterns across the whole mask gave 0.176.
- On the original Crab, combining the fills moved the Band shift from +15.82% to +2.98%. The masked power-law shift rose from +4.84% to +8.84%. I’d keep both controls.
- Each score uses the full fit. For the separate `restored_*` checks I replaced only the selected masked cells with the simulated mean and refit both amplitudes.

```bash
angles=results/angles
python scatter_angles.py "$out" "$energy" "$angles" --original-maps "$run"
mkdir -p "$angles/fresh"
cp "$energy/components.npz" "$angles/fresh/"
for seed in 407 408 409
do
  python energy_trials.py "$out" "$angles/fresh" --seed "$seed"
done
python scatter_angles.py "$out" "$angles/fresh" "$angles" --seeds 407 408 409
python plot_scatter_angles.py "$angles"
```

### How much Crab do I lose outside the mask?

- I subtracted a trial Band prediction from the visible cells, clipped at zero and rebuilt the four-pattern fill. I refit the original counts until the fitted and subtracted amplitudes agreed.
- At 40% containment, the median full injection went from 0.693 to 1.039 Crab on DC3 and 0.689 to 0.994 on DC4. The DC3 null went from 0.028 to 0.041 Crab. I’d keep this as a leakage check.
- At 60%, the uncorrected DC3 fill came within 0.27% of the tutorial Band reference. It also found 0.178 Crab on background alone. Correcting the leakage pushed that to 0.220.
- I used the same three background draws per case across five brightness levels. The 40% and 60% masks contain 47.9% and 68.3% of the folded Band counts on the tutorial grid.

### What changed when I fit the spectrum?

I held out 20% of the observed counts. Rank 12 had the lowest Poisson deviance among 8, 12, 16, 24 and 32. These are shifts in 300–1,000 keV photon flux on the original DC3 Crab. Each fit has its own simulated-background reference.

| Method | Masked power law | All-cell power law | All-cell Band | Ten true-energy bins |
| --- | ---: | ---: | ---: | ---: |
| Four patterns, 60% | −0.72% | −4.60% | −0.26% | |
| Refilled, 40% | −2.36% | −1.11% | +8.94% | |
| Joint, rank 8 | | +2.25% | +5.90% | +3.65% |
| Joint, rank 12 | | +3.41% | +8.16% | +4.71% |

- I fit all ten amplitudes together. I kept the Band shape within each bin and integrated only the part inside 300–1,000 keV. One rank 12 bin above 3.98 MeV hit zero.
- When I injected the saved DC3 Crab map at full strength, the rank 12 ten-bin fit came back 5.33% high on DC3 and 9.00% high on DC4. At 3% brightness it came back 83% and 29% low. These are medians over three draws relative to the corresponding known-background fits.
- Rank 12 recovered 0.066 Crab from a 0.1 injection on DC3. The nominal profile interval included 0 of 12 positive injections on DC3 and 8 of 12 on a background generated by the fit. I’d hold off on using those intervals for significance.
- With two equal sources 5° apart I got 1.853 Crab for the primary alone and 0.985 and 0.982 when I fit both. The planar, 3D and pooled graph corrections all gave about 1.62 for the primary when I left the companion out.
- I also tried a signed spherical harmonic fit. It returned negative background cells. I kept it as a diagnostic.

### Rerun the stress tests

- Start with `$out` from [Rerun](#rerun). Use the same COSIPY environment with PyTorch, pandas and SciPy 1.15 or newer.
- I used the DC4 total background, its smoothed comparison and the sampled normalizing flow (NF) response. The NF file has 19 energy bins. I rebuilt the mask from the folded Band counts there. DC4 shares some components with DC3.
- [run_stress.sh](run_stress.sh) runs the comparisons serially. Each command writes its own CSV. Use a fresh output folder. `stress.png` shows the paired runs and the two-source fits.
- `brightness_*` uses the folded source. `shape_*` uses the saved DC3 Crab as the injection and keeps the folded model for fitting. Compare `bin_flux` with `bin_reference` in photons cm⁻² s⁻¹. The Band columns use the tutorial normalization.
- `delta_stat` is twice the increase in penalized negative log likelihood at the injected amplitude. `absorbed` projects the change from the paired null background onto the injected source with inverse expected count weights. The joint fit uses all cells. Its mask statistics are for scoring.

```bash
dc4=/path/to/downloaded/files
bash run_stress.sh "$out" results/stress \
  "$dc4/Total_DC4_BG_3months_unbinned_data_filtered_with_SAAcut_withSAAbck.fits.gz" \
  "$dc4/gal_DC4_bkg_continuum_binned_smoothed_fwhm_10.0deg.hdf5" \
  "$dc4/continuum_response_sampled_from_nf_response_20EiEmbins_nside8.h5"
```

### How well does this transfer to the DC4 Crab?

- I used the [DC4 event lists](https://github.com/cositools/cosi-data-challenges/blob/60823ce2c94432194cb4f7b7f1638196deda3b3c/data-products/README.md). I subtracted the three shared DC3 components from 168,648,544 background events and got 62,826,063. Counts matched in both response grids and the 15 s bins.
- I fit the 3,840,085 DC4 Crab events with the full background and the remaining DC4 components separately. Removing the shared files changes the background composition.
- I integrated the [source-library tables](https://github.com/cositools/cosi-sim/tree/28d28eeb8a011231ab16007c0752e04bbcdc76d4/cosi_sim/Source_Library) at their listed fluxes. I used a time-averaged shape and the tutorial pointing. I left pulse phase and polarization out of this comparison.
- I fit the source and eight shared angular patterns to all cells. On the original full DC4 background the 300–1,000 keV flux shift changed from +3.74% on the tutorial grid to +2.59% on the sampled NF grid. Freeing all 19 NF bins gave +3.05%. The response and binning change together.

Median shifts over five fresh draws of the full DC4 background and Crab map, relative to the expected fit with known background shape. The grid changes the count cells so the two columns use separate draws.

| DC4 Crab fraction | Tutorial grid | NF grid |
| --- | ---: | ---: |
| 3% | −100% | −60.36% |
| 10% | −26.64% | −15.10% |
| 30% | −3.86% | −2.36% |
| 100% | +4.11% | +2.37% |

- On those same 3% NF draws, adding a dipole moved the median shift from −60.36% to +11.55%. The median null rose from zero to 0.0021 in library amplitude units. I’d keep the dipole optional.
- I added the dipole to the log background in each measured energy and scatter plane. I projected the shared patterns off those modes. I chose rank 8 and degree 1 on DC3. The default stays at degree 0.
- With the tutorial Band shape, the dipole reduced the median 3% DC3 error from −61.37% to +4.76%. On the full DC4 background the same check gave +30.14%. The median background-only fit was 0.0053 tutorial units there.
- For each DC3 draw I took the maximum of `abs(error) / (0.005 + 0.1 × target)` across all five levels. I used the tenth of ten ordered scores for a 90% target. It covered all five levels together on three of five full DC4 draws. I’d leave detection significance out.

### Rerun the DC4 comparison

- Use the frozen recovery, energy and stress folders above. Put the NF response and the four event files together in `events`. The [runner](run_calibration.sh) lists the exact filenames. Point `library` to `cosi_sim/Source_Library` at the revision linked above.
- I used seeds 1101–1110 for the envelope, 1201–1205 for the Band comparison and 1301–1305 for the DC4 library shape. I kept simulated backgrounds out of the source fits. They enter the simulations, reference fits and scoring.
- `summary.csv` and `coverage.csv` summarize the Band checks. `spectra.csv` compares the original maps. `response_summary.csv` gives the fresh DC4 draws. All flux columns use photons cm⁻² s⁻¹. A blank shift marks zero injected flux.

```bash
bash run_calibration.sh "$out" "$energy" results/stress "$events" "$library" results/calibration
```

### What happens at another source position?

- I added Centaurus A, Cygnus X-3, NGC 4151 and NGC 1068 to the DC4 Crab checks. Each field uses the same total background and its own simulated source events, coordinates and time-averaged spectrum.
- I matched the Galactic and detector frames by event time, measured energy and scatter angle. I removed 124 events in inactive intervals. I kept 168,648,420 background events.
- I caught a reference fit that returned 1.00 for an exact 1.30 injection. I now solve for the source fraction after profiling the total count. I check the parameter bounds separately. The largest change across 42 earlier Crab reference fits was 0.00019%.
- I fit the whole sky with eight shared patterns, with and without the dipole. The 60% mask only enters the score. Each amplitude multiplies its own library flux. I keep the nominal input, expected fit with known background and fit on the realized counts separate.
- The initial detector check compares the observed counts to the product of the pointing and detector margins after source subtraction. It lets me check for false flux without forcing the answer positive.

Start from the [DC4 comparison](#rerun-the-dc4-comparison). Put the four additional source event lists and the total background in the same events folder. Keep the cache on scratch. Run from this directory.

```bash
bash run_transfer.sh "$out" results/calibration results/stress "$events" "$library" "$cache" results/transfer
```

- [run_transfer.sh](run_transfer.sh) writes one CSV per source, seed and sky fit. I use the original maps and seeds 2101–2105. At 3% Crab the original map is a scaled expectation. The seeded runs draw integer counts.
- [prepare_local_response.py](prepare_local_response.py) checks each integrated exposure against the COSIPY dwell map with Earth occultation. [detector_groups.py](detector_groups.py) combines the same live intervals for the observed counts and response. I keep occulted intervals as background controls.

### Can I separate a moving source from the detector background?

- I grouped the live events by the apparent source direction in the detector at NSIDE 8. I used measured bins 3–18, starting at 206.914 keV. I still quote the integrated 300–1,000 keV photon flux.
- In each energy and scatter-angle plane I removed the average detector pattern at the observed pointing rates. I allowed smooth changes in that pattern at each pointing. I applied the same projection to the source response.
- I averaged the signed amplitudes for spherical harmonics through degrees 6 and 8. I combined the cell weights before computing counting noise. These fits share events.
- I chose the settings on the Crab, Centaurus A, Cygnus X-3 and 36 background-only positions. I kept two NGC positions for a transfer test. They share the DC4 background.

Each entry is a multiple of that source’s nominal flux. I fit a single amplitude on the original maps. A negative null tells me the direction of the offset.

| Field | Sky, rank 8 | Sky with dipole | Detector | Detector null |
| --- | ---: | ---: | ---: | ---: |
| Crab | 1.029 | 1.053 | 1.019 | −0.002 |
| 3% Crab | 0.012 | 0.035 | 0.029 | −0.002 |
| Centaurus A | 1.428 | 1.208 | 0.931 | −0.081 |
| Cygnus X-3 | 0.814 | 1.001 | 0.933 | 0.000 |
| NGC 4151 | 1.550 | 0.488 | 1.312 | 0.417 |
| NGC 1068 | 2.091 | 1.077 | 0.686 | −0.233 |

- The fitted amplitudes rose by 0.895 and 0.920 when I added the two NGC sources. I kept the offsets in the reported flux.
- I also repeated both sky fits with the same measured energy cut. The dipole gave 1.304 for NGC 4151 and 1.236 for NGC 1068. The original sky columns above include the full measured range.
- I folded the detector weights through all 19 true-energy bins. When I freed the amplitudes below 300 keV, in 300–1,000 keV and above 1,000 keV, the Crab middle band was 9.07% high. The fixed shape hid part of the error.
- On a second grid of 36 background-only positions, three exceeded 1.96 times the estimated counting noise. All three were on the Galactic plane. I use the noise estimate as a diagnostic.

### Rerun the motion checks

Use the same folders as [the sky comparison](#what-happens-at-another-source-position). Set `nf` to the sampled response file. Each stage writes separate files. Start with `prepare` and `fit`.

```bash
for stage in prepare fit controls maps trials
do
  bash run_motion.sh "$stage" "$out" "$nf" "$library" "$cache" results/transfer
done
```

- [motion_fit.py](motion_fit.py) takes combined counts and the folded source. [score_motion.py](score_motion.py) makes the comparison and saves the detector projections. [motion_spectrum.py](motion_spectrum.py) checks that evaluating the original spectrum reproduces the projection before freeing the bands.
- [motion_controls.py](motion_controls.py) compares two grids of positions. [motion_trials.py](motion_trials.py) uses a common Poisson background per seed and field. I inject the saved source map and the folded model separately.
- [pool_detector.py](pool_detector.py) learns how much to borrow from nearby planes. [validate_motion.py](validate_motion.py) fits on 80% of the events and predicts the rest at the held-out exposure. The map comparison keeps the source measurement fixed.

### Estimate a background from combined counts

I pass [estimate_detector.py](estimate_detector.py) one observed cube, a unit source response and pointing metadata. Both arrays use pointing group, measured energy, scatter angle and detector RING pixel in that order. I pass the same exposure and cuts to both.

```bash
python estimate_detector.py counts.npy unit_source.npy groups.npz new_estimate --first 3
```

- `groups.npz` supplies `seconds` per group, measured `energy` edges in keV and `phi` edges in degrees. I use index 3 for this DC4 response. If present, `flux` gives the unit 300–1,000 keV photon flux.
- I keep the signed fit in `fit.json`. I subtract the positive part to predict a nonnegative `background.npy` on the full detector grid. `diagnostics.npz` includes the mixture weights and score by plane.
- I ran this on 172,488,505 Crab plus background events. The map had 168,527,791 expected counts. The simulation had 168,648,420 background events. The error projected onto the source was +0.00228 in units of the nominal flux. [I checked the truth after writing the map.](check_detector.py)
- I split the events 80/20 with seeds 2402–2404. Pooling reduced held-out total-count Poisson deviance in all 15 field and seed pairs. The median drop was 0.507% versus fitting each plane separately. Both predictors used the same source fit and a half-count exposure prior for empty training planes.

### Where the fits break

- I ran 32 paired Poisson draws at each position using seeds 3101–3132. The 544 fits include background alone, source events and source models. They reuse the simulated maps as the Poisson means.
- At 3% Crab the median was 0.0280. At full brightness I got 1.0057. The ±1.96 counting-noise interval included the input in 28 of 32 full Crab event draws and 19 of 32 model draws. I need separate background realizations to measure coverage.
- Keeping only degrees 5 and 6 brought the three-band Crab error from +9.07% to +1.44%. It also put 17 of 36 background controls outside ±1.96 times the estimated counting noise, up from three. I kept the original settings.
- I combined the same five source lists with the background once. [The joint sky fit](sky_field.py) and [the coupled detector estimates](motion_field.py) both struggled. The detector response correction pushed Cygnus X-3 from 0.963 to 2.737. I kept that failure as a control for source confusion.

After the earlier stages I run these checks with the same arguments. The `estimate` stage needs a new `estimateCrab` directory. The review checks for every seed and source before writing its tables.

```bash
for stage in estimate window window-trials field review
do
  bash run_motion.sh "$stage" "$out" "$nf" "$library" "$cache" results/transfer
done
```

### Rebuild the review figures

I use the CSVs to keep the plots independent of the event and response caches.

```bash
python plot_motion.py results/transfer/review results/transfer/figures
```

- `recovery` compares the paired source and background draws. The lines cover the middle 68% of the draws.
- `spectrum_and_controls` shows the Crab bands and the same 36 positions with no point source.
- `background_residuals` compares the count error with the part of that error that resembles the source.
- `map_prediction` compares the two maps using the same held-out counts.

### What changes when I integrate the pointing?

- I kept the average of the degree 6 and 8 fits as the reference. I tested just degrees 7–12, then added a degree 12 expansion of the incident response along the actual source path. I chose these settings on the first five fields.
- [harmonic_pointing.py](harmonic_pointing.py) integrates spherical harmonics over the visible time. I use its signed coefficients only to project a response onto a linear score. The maps use nonnegative exposure.
- [pointing_spectrum.py](pointing_spectrum.py) folds three true-energy bands separately. [motion_field.py](motion_field.py) measures how much each source contributes to each score and carries the counting covariance through the joint fit.
- I added 4C +71.07 and the two time windows of 3C 454.3 from the DC4 source library. [I kept intervals inside a single state](split_continuum_states.py) and dropped seven transition events. The response is unpolarized. The library specifies polarization for 4C +71.07 and the high state of 3C 454.3.

| Fit | Five sources, mean absolute flux error | Crab and 4C, mean absolute flux error | 4C alone, middle band error | RMS flux on 36 new controls¹ |
| --- | ---: | ---: | ---: | ---: |
| Reference | 77.5% | 29.0% | +15.1% | 1.06 |
| Degrees 7–12 | 8.1% | 6.7% | +11.6% | 1.65 |
| Degrees 7–12 with pointing integral | 9.3% | 11.4% | +2.4% | 1.52 |

¹ In units of 10⁻⁴ photons cm⁻² s⁻¹, for a Crab spectrum from 300 to 1,000 keV. Each mixture uses one scale per source. The middle band is free in the single-source spectrum. Its counting noise is about 30% of the nominal flux.

- I kept the reference. Both alternatives increased the false flux on the new grid. The number of positions outside ±1.96 times the counting noise went from 8 to 9.
- I repeated the map check with the added fields. Pooling lowered held-out deviance for all 24 combinations of eight source scenarios and three seeds. The median drop was 0.52%. The splits share one simulated background.

Use the transfer cache from `run_motion.sh`. Put the three additional DC4 source event files in `$events`. Set `$pointing_cache` to a new scratch folder. Keep the source library at the same revision for both runs.

```bash
for stage in prepare sky fit spectra controls field review
do
  bash run_pointing.sh "$stage" "$out" results/stress "$events" "$library" \
    "$cache" results/transfer "$pointing_cache" results/pointing "$nf"
done
python plot_pointing.py results/pointing/review results/pointing/figures
```

### Does a graph help the background map?

I added an optional graph filter to the detector estimator. I fit the source first. I use the same source scale to compare all four maps.

- [graph_pool.py](graph_pool.py) connects HEALPix neighbors. The pointing graph preserves live time and uses NESTED pixels. The detector graph preserves a uniform distribution and uses RING pixels. I keep the occulted group separate.
- I mix the original distribution with 1, 2 and 4 graph steps. For each held-out count I subtract its contribution along all paths back to that pixel. The diagonal of each matrix power gives the amount to remove. For fractional margins I remove up to one count.
- `--variant wider` adds two plane averages. One uses other scatter angles at the same energy. The second uses the four diagonally adjacent planes. `graph` adds the walks alone and `both` combines the changes. The default is `pooled`.
- I ran three new 80/20 splits per scenario, seeds 2410–2412. I left the pilot seed 2401 out. Each comparison uses the same training counts, source fit and held-out events.

| Change | Median decrease in held-out Poisson deviance | Better splits |
| --- | ---: | ---: |
| Wider averaging vs. pooled | 0.0193% | 24/24 |
| Graph vs. pooled | 0.0189% | 24/24 |
| Both vs. pooled | 0.0307% | 24/24 |
| Both vs. wider averaging | 0.0120% | 24/24 |

- I projected the map errors onto the same source weights after each fit. The absolute projection fell in six of eight scenarios. It grew for Cen A and NGC 4151. On the Crab it fell from 0.228% to 0.125% of nominal flux. Each map used the same fitted spectrum.
- Median time to estimate the margins went from 5.31 s to 7.00 s on one CPU thread. These splits reuse the same simulated observation.
- To use the graph with your own counts, include `keys` and `nside` from [detector_groups.py](detector_groups.py) in the metadata. Each row in `keys` gives the sector and pointing pixel. I use one sector here.

```bash
python estimate_detector.py counts.npy unit_source.npy groups.npz new_graph_map --first 3 --variant both
for stage in splits diagnostics review
do
  bash run_graph.sh "$stage" "$cache" "$pointing_cache" results/graph
done
python plot_graph.py results/graph/review results/graph/figures
```

### Does it work on the full simulated sky?

- I fit all 14 DC4 weeks. The pointing integral brought the Crab’s 300–1,000 keV error from +11.36% to +0.89% with three free bands and ten templates.
- Adding the MAXI light curve lowered held-out count deviance in all 15 paired map comparisons. Cygnus X-3 still came back negative in all three fixed-shape fits.
- [Full comparison, source diagnostics and rerun steps](MOCK.md)
