# COSIPY continuum background benchmarks

These scripts compare data-driven background estimators on the public DC3 Crab example. They verify the four tutorial file checksums and score recovery in the cells selected by the same point-source response mask. Background simulation truth is used for scoring.

## Reproduce the benchmarks

Use Python 3.12 or newer with COSIPY and its dependencies installed. The neural runner also needs the COSIPY ML extras. The tools read the public tutorial files into `inputs/` and write outputs to `results/`.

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

For the corrected self-supervised GCN pilot, use this fork's implementation with `python run_nn_baseline.py --epochs 20 --seed 0`. The original GCN was run at upstream commit `742e316430d457219796eaed71f0f5e3fb16ceb5`, using the same settings and a separate output directory. CPU runs used PyTorch 2.7.0+cpu and PyTorch Geometric 2.7.0. One epoch is enough for a smoke test.

## DC3 Crab results

Containment was 0.6 and 75,410 cells were masked. Flux shifts compare the 300–1,000 keV flux fitted with each background against the fit with simulated background truth.

| Background | Masked count bias | MAE per masked cell | Fitted flux shift |
| --- | ---: | ---: | ---: |
| DC3 interpolation | −0.30% | 66.76 | +7.95% |
| HEALPix harmonic | −2.45% | 62.84 | −33.95% |
| Poisson graph, strength 0.03 | −3.09% | 67.35 | −38.79% |
| Poisson graph, strength 0.003 | −3.07% | 66.70 | −38.18% |
| Original GCN, 20 epochs per plane | −29.42% | 539.35 | — |
| Corrected GCN, 20 epochs per plane | −70.00% | 793.39 | — |

The Poisson fits choose smoothing strength using the deviance on connected holdouts outside the permanent source mask. The spectral diagnostic uses a response-folded single power law and a free background multiplier on the masked cells. It measures sensitivity to the estimated background under that fit setup. The neural comparison uses one seed and a short training schedule.

See the [COSIPY continuum tutorial](https://cositools-cosipy.readthedocs.io/en/latest/tutorials/background_estimation/continuum_estimation/BG_estimationNN_example.html) for the example inputs and the full spectral fitting workflow.
