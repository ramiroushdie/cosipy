# Testing continuum background estimates on the DC3 Crab

I started with the DC3 Crab tutorial because it includes a simulated background on its own. That gives me a way to check the counts under the source mask and see what happens to the fitted Crab spectrum when I change the background estimate.

## Run the comparison

Use Python 3.12 or newer with COSIPY installed. The GCN runner needs the COSIPY ML extras. Run interpolation with `--fetch` to download and check the four public files in `inputs/`. The scripts write the estimates and scores to `results/`.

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

To run the corrected self-supervised GCN, use this fork with `python run_nn_baseline.py --epochs 20 --seed 0`. For the original GCN, use upstream commit `742e316430d457219796eaed71f0f5e3fb16ceb5` with the same settings and a separate output directory. I ran both on CPU with PyTorch `2.7.0+cpu` and PyTorch Geometric `2.7.0`. One epoch is enough to check that the pipeline starts.

## What I found

I used 0.6 containment for every method, which masks 75,410 cells. The flux column compares each fitted 300–1,000 keV Crab flux against the fit with the simulated background.

| Background | Masked count bias | MAE per masked cell | Fitted flux shift |
| --- | ---: | ---: | ---: |
| DC3 interpolation | −0.30% | 66.76 | +7.95% |
| HEALPix harmonic | −2.45% | 62.84 | −33.95% |
| Poisson graph, strength 0.03 | −3.09% | 67.35 | −38.79% |
| Poisson graph, strength 0.003 | −3.07% | 66.70 | −38.18% |
| Original GCN, 20 epochs per plane | −29.42% | 539.35 | — |
| Corrected GCN, 20 epochs per plane | −70.00% | 793.39 | — |

The harmonic fill had the smallest error per cell, but the Crab flux from the interpolation fit was closer to the reference. The Poisson fit picked its smoothing strength using connected holdouts outside the source mask. When I tried weaker smoothing, the fitted flux was still about 38% low.

For the spectrum comparison I folded a single power law through the precomputed response and fit it with a free background multiplier in the masked cells. The GCN results come from one seed and 20 epochs per plane. Fixing what the model sees and which cells enter the loss passed the regression test and increased the error on that run.

See the [COSIPY continuum tutorial](https://cositools-cosipy.readthedocs.io/en/latest/tutorials/background_estimation/continuum_estimation/BG_estimationNN_example.html) for the input files and the full spectral fitting workflow.

## Check how the background moves the Crab flux

```bash
python diagnose_crab_flux.py
```

I scanned 40% to 90% response containment, using the precomputed response to fit the same power law inside the source mask and across all cells. The CSV and plot have both the fitted shifts and a first-order prediction from the derivatives of source normalization, photon index, and background normalization. To see how much of the error comes from the fill, I ran each method with just the simulated background. Then I ran it with the Crab added to see how much the fill changes due to leakage. For the two linear methods I also checked the result by filling the Crab-only counts directly.

For the tutorial fit I used the full detector response, spacecraft history, and Crab Band model from the notebook. I kept the Band shape fixed and fit the Crab amplitude and background normalization. The script reports the integrated flux over the same 300–1,000 keV band as the power-law fit.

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

I wanted to see how much of the Crab spectrum I could recover if I fit the source and background at the same time. I started with one angular pattern shared across the planes and then increased the number of patterns. With eight I got the lowest deviance on the counts I held out. When I fit the power law across all the cells, the flux shifted by +2.25% and the photon index shifted by +0.0026. With the Band shape fixed, I still got a +5.90% shift in flux. Every shift uses the simulated-background fit for that same response, shape and set of cells.

| Estimate | Masked power law | All-cell power law | ΔΓ | Fixed Γ = 2.2 | Tutorial Band |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interpolation | +7.95% | +18.63% | +0.031 | +21.04% | +20.81% |
| Residual GCN, median of 3 seeds | +7.33% | +12.99% | +0.045 | +16.33% | +16.22% |
| Joint, 1 pattern | — | +24.89% | +0.438 | +58.46% | +64.04% |
| Joint, 4 patterns | — | +0.48% | +0.124 | +5.84% | +10.16% |
| Joint, 6 patterns | — | −2.31% | +0.074 | +0.93% | +5.12% |
| Joint, 8 patterns | — | +2.25% | +0.003 | +2.44% | +5.90% |

The residual GCN shares two graph convolutions across the 300 planes. I rotate the real mask by quarter turns, remove the overlap from the targets, then recompute interpolation and normalization with both masks in place. I train on two rotations and reserve every fifth plane for a third rotation. A zero output gives interpolation exactly. The correction stays within 25% of the fill and leaves visible cells and zero baselines unchanged.

The joint Poisson fit uses every cell, including observed zeros. Each measured-energy and scatter-angle plane has its own level and coefficients for the shared directional patterns. I initialize those factors using an SVD of the centered counts divided by the estimated Poisson noise. The background is positive, with a quadratic penalty on both factors at strength 1. I fit the folded source and all the background parameters together. Changing rank changes how much structure the background can fit. The simulated background enters only the reference fits, scoring and injection generator.

### Rerun

Use the same input directory as above and the three tutorial files from the Band comparison. Install the ML extras for the residual GCN. The preparation step saves the folded Band counts and power-law response once. Leave the output directory on the compute host.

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

I used an 80/20 binomial split of the observed counts with seed 731. Rank 8 had the lowest held-out total-count deviance among these four ranks. I used seeds 104–106 to draw Poisson counts with the DC3 background simulation as the mean and add independent Band injections. Each method sees the same draws. One unit of injected flux is 0.00923970 photons cm⁻² s⁻¹ from 300 to 1,000 keV. The separate power-law injections use Γ = 2.2 and seeds 204–206.

With rank 8 I got a median Band scale of 0 when I ran the background on its own, 0.2804 when I injected 0.3 and 0.9804 when I injected 1. What concerns me is that the injected flux fell outside the nominal one-sigma interval all six times I added a source. I want to understand why we lose a larger fraction of the flux as the source gets dimmer. The profile check refits the background at the injected scale and compares twice the penalized objective change with 1. For fills, the reported errors condition on the estimated map. The files record the per-draw results, boundary behavior, times and changes in the background along the injected template.

The folding comparison also explains much of the harmonic result. In all cells, fixing Γ at 2.2 changes the harmonic flux shift from −1.79% to +65.91%. Using Band with the same precomputed response gives +68.72%. Switching to the full response then gives +68.43%. The free slope had shifted by +0.714.

### Does a spiking GCN recover more of the Crab spectrum?

I changed two things separately. First I kept the interpolation on the same HEALPix latitude ring wherever I had a visible pixel. I used the original circular search for the 152 masked cells on completely hidden rings. Then I replaced the first ReLU in the residual GCN with a leaky integrate-and-fire unit. I kept the graph, weights at initialization, training patches and 20 updates the same. The maps have one time bin, so each unit gets eight steps of constant input. I used a [surrogate gradient](https://arxiv.org/abs/1901.09948) to train through the threshold.

Here’s what I got at 60% containment. Each flux shift is relative to the fit with the simulated background in that column. The Band fit uses the saved full tutorial response and floats the source and background amplitudes. The GCN rows give the median across seeds 0, 1 and 2.

| Fill and correction | Masked power law | All-cell power law | All-cell ΔΓ | All-cell Band |
| --- | ---: | ---: | ---: | ---: |
| DC3 interpolation | +7.95% | +18.63% | +0.031 | +20.81% |
| DC3 + continuous GCN | +7.33% | +12.99% | +0.045 | +16.22% |
| DC3 + spiking GCN | +6.94% | +13.56% | +0.043 | +16.63% |
| Latitude ring | +6.22% | +17.12% | +0.026 | +18.90% |
| Ring + continuous GCN | +5.77% | +13.69% | +0.035 | +16.11% |
| Ring + spiking GCN | +4.84% | +13.33% | +0.034 | +15.82% |
| Four shared angular patterns | −0.72% | −4.60% | +0.066 | −0.26% |

What concerned me was how much Crab I got back when I left the source out. I drew three backgrounds with the DC3 simulation as the Poisson mean and used model seed 0. The ring GCNs gave me 0.376 Crab with continuous units and 0.377 with spikes. For the spiking GCN, keeping just the fill error inside the mask gave me 0.377. Keeping just the observed counts outside the mask gave me 0.00023. I used the simulated background in the complementary region for each of those diagnostic refits. The two fits each have their own background normalization.

I also tried completing the mask with patterns shared across the 300 planes. I looked at the original Crab fits before picking rank 4 for the injections. It still gave me 0.176 Crab on the null. Ranks 2, 6 and 8 shifted the original Band flux by +31.17%, +22.59% and +56.74%. Rank 2 had the lowest deviance on two of three rotated patches. I wouldn't pick a rank from the bright Crab fit.

Use the prepared directory from the previous section. The injection script uses latitude rings for interpolation and both GCNs, and rank 4 for the separate pattern fill.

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

I used DC4 week one to predict the total counts from 300 to 1,000 keV in the next 15 seconds. I used the previous two minutes in three energy bands and discarded windows crossing livetime gaps or split boundaries. I trained on days 1–4, chose the epoch on day 5 and scored 9,288 windows on days 6–7. The mean Poisson deviance was 1.124 for an eight-bin average, 1.067 for Poisson regression, 1.041 for continuous units and 1.036 for spikes. The last two are medians over the same three seeds. This check measures how well I can predict the total rate. I still need injections to see whether timing helps separate a source from the background.

```bash
python bin_week.py --events /path/to/week-one-filtered-events.fits.gz \
  --orientation /path/to/15s-spacecraft-history.fits --output "$run"
python temporal_counts.py "$run"
python -m pytest -q test_residual_recovery.py test_masked_patterns.py test_temporal_counts.py
```
