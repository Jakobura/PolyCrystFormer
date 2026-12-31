# PolyCrystFormer v0.1 — Physics-informed Transformer for polymer crystal growth

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25817631.svg)](https://doi.org/10.5281/zenodo.25817631)

Research prototype for Dr. John Onyango Agumba. First application: P3HT.
This is an implemented and tested **research prototype**, not a validated universal polymer model or a claim of state-of-the-art performance.

## Scientific formulation

The target is characteristic crystal **length**, not bulk crystallinity. Use normalized coordinates
\(s=t/(24\,h),\ y=L/(50\,\mu m),\ \vartheta=(T_{\rm C}-60)/20\).
Each interval token contains elapsed time, temperature, effective maximum hazard,
optimum temperature, thermal width, effective limiting length, relaxation time,
and measured initial length. Nominal hazard is
\(h_0=k_{\max}\exp[-(\vartheta-\vartheta_* )^2/(2w^2)]\).
This is a phenomenological temperature-window model, **not** a measured Lauritzen–Hoffman law.
The growth ODE is \(dy/ds=h(s)(c-y)\) with capacity \(c\).

Two encoder blocks (width 32, four attention heads) use
\(A=\mathrm{softmax}(QK^T/\sqrt{8}-\alpha|\Delta\vartheta|-\beta|\Delta s|+M)\),
where all future keys are masked by \(M\), and learned positive head-specific
\(\alpha,\beta\) are softplus transforms. The network outputs a bounded log-hazard
correction \(h=h_0\exp(1.5\tanh g_\theta)\). Exact integration of the piecewise constant
hazard yields \(y_i=c-(c-y_0)\exp[-\sum_{j\le i}h_j\Delta s_j]\).
For constant capacity and fixed initial state with 0 <= y0 < c, nonnegative rate,
monotonicity, and boundedness follow by construction. The soft prior regularizer
is \(\mathcal L=\mathrm{MSE}(y,\hat y)+\lambda\mathrm{MSE}(h,h_0)\) with lambda 0.01.
The growth ODE is satisfied in the decoder; the regularizer penalizes departures
from the approximate nominal kinetics rather than a separate exact PDE residual.
The model is conditional on known temperature programs; it does not predict temperature.
It is an integral-form physics-informed Transformer, not a spatial phase-field PDE solver.

## Synthetic benchmark

Independent trajectories: 192 training (seed 101), 48 model-selection validation
(seed 202), 64 ID holdout (303), 64 OOD holdout (404). The OOD split deliberately
changes rate, relaxation time, and thermal-program distributions. There are 24
equal-time intervals. Truth includes a hidden mobility variable:
dz/ds=(z_eq-z)/tau, z_eq=0.2+0.8q, q=exp(-0.5*((T-opt)/width)^2),
h_truth=k*q*(0.35+0.65*z), z(0)=0.35. Exact interval-average z and exact integrated
growth produce deterministic simulation labels. These are illustrative synthetic
materials, not generated measurements of P3HT or named polymers.
The nominal prior omits this history dependence. Test trajectories are never
used for training or selection. Each learned model has three initialization
seeds (17,42,73), 45 epochs, AdamW, batch 48; best checkpoint by validation MSE.
Comparisons: nominal kinetic prior, pointwise physics-informed MLP, causal Transformer
with a positive hazard and hard decoder (no prior), prior-centered Transformer,
full PolyCrystFormer, removal of attention bias, and removal of prior regularizer.
Models are not parameter-count matched. All Transformer variants share the hard decoder.
Report mean and sample standard deviation over seeds, not confidence intervals.
The synthetic micrometer-equivalent unit is a chosen scaling, not a real measurement.

## Experimental benchmark

Input is the user's existing digitized Figure 4.31 (Agumba, 2016, DOI
10.6094/UNIFR/10598, printed p.90). Original saved CSV: P3HT-Thesis-Figure-4.31-Growth-Data.csv.
The bundled compact CSV preserves the 12 time/temperature/length values and provenance.
These are rounded visual estimates (approximate to 1 µm), not raw measurements;
there are no replicates or measurement uncertainties. Data from 54 and 66 °C:
first point at 3 h anchors each curve, calibration uses 6, 9, 12 h (six values),
forecast holdout 18 and 24 h (four values). No test labels are used for fitting.
A frozen synthetic-trained network is adapted by optimizing only three nuisance
parameters: one shared effective capacity and two temperature-specific rate scales.
Unknown optimum, width and relaxation are fixed at illustrative values (60 °C,
20 °C, 4.32 h) rather than inferred. The comparison uses the same anchor and
split for nominal saturation kinetics and an anchored linear regression.
The ensemble mean of three full-model seeds is reported; min/max bands only
show spread across seeds and are **not calibrated uncertainty intervals**.
No independent experiment, unseen-temperature test, raw-data validation, or
transfer to a second real polymer is established. Reusing the two temperatures
means this is a limited within-condition time extrapolation. Capacity and rates
are nuisance fits, not identifiable intrinsic material constants.

## Reproduce locally

Use Python 3.10+ (tested here with Python 3.12 and PyTorch 2.16 CPU).
Unzip and then open a terminal in the PolyCrystFormer folder.

    python -m pip install -r requirements.txt
    python -m unittest -v test_polycryst
    python train.py --epochs 45
    python figures.py

Open PolyCrystFormer-Executed.ipynb in JupyterLab or VS Code. Notebook uses the
included modules, results and checkpoints and can rerun training in its optional
cell. Training is CPU compatible; no GPU required. Exact numeric reproducibility
across different hardware and library versions is not guaranteed.
The checkpoint files contain model tensors and settings, not arbitrary Python code.
The synthetic dataset is generated deterministically by polycryst.make_synthetic;
the archive includes all learned model checkpoint files and result CSVs.

## API

Use train.load_model("PolyCrystFormer",42) and polycryst.predict_schedule().
Specify strictly increasing elapsed interval-end times (hours), piecewise-constant
temperatures (°C), measured initial length, conditioning capacity and effective
kinetic descriptors. The model was trained only over the demonstrated synthetic
ranges and time horizon (24 h); out-of-range inputs are permitted but unsupported.
Do not use the monotone model in dissolution, melting, fragmentation or decreasing
length regimes. Thermal bias is phenomenological rather than a derived microscopic
thermodynamic kernel. No crystal morphology, degree of crystallinity, phase-field
or thermodynamic free-energy inference is implemented in v0.1.

## Files

- polycryst.py: model, simulator, loss and forecast API
- train.py: reproducible training, evaluation and experimental calibration
- test_polycryst.py: automated invariants, causality, gradients and reproducibility
- figures.py: generate three plots
- data/p3ht_growth.csv: digitized experimental observations
- checkpoints/: trained model weights for every seed and model
- results/: full metrics, prediction members, calibration parameters, logs and plots
- PolyCrystFormer-Executed.ipynb: stepwise notebook with actual executed outputs

## Relevant architectural literature

Zhao, Ding & Prakash, PINNsFormer, ICLR 2024:
https://proceedings.iclr.cc/paper_files/paper/2024/hash/a6f2763089c0bd8f56006c42f09ee24c-Abstract-Conference.html

PINTO, Computer Physics Communications (2025):
https://doi.org/10.1016/j.cpc.2025.109702

Holzschuh et al., PDE-Transformer, ICML 2025:
https://proceedings.mlr.press/v267/holzschuh25a.html

These works motivate the use of Transformers in scientific learning; the package
does not implement their exact architectures or claim head-to-head superiority.

## Executed results

Synthetic holdout RMSE (mean across seeds; µm equivalent):

| Model | ID | OOD |
|---|---:|---:|
| Nominal kinetics | 3.346 | 5.971 |
| PointwisePINN | 0.905 | 2.232 |
| PolyCrystFormer | 0.987 | 2.668 |
| Poly_no_bias | 0.990 | 2.681 |
| Poly_no_residual | 0.930 | 1.937 |
| PriorTransformer | 0.933 | 1.936 |
| Transformer | 1.234 | 3.283 |

P3HT time-holdout RMSE (four points):

| Model | RMSE (µm) | MAE (µm) |
|---|---:|---:|
| Anchored linear | 11.323 | 7.964 |
| Nominal kinetics | 2.423 | 2.144 |
| PolyCrystFormer | 1.834 | 1.557 |

The nominal-prior/no-residual Transformer gives the best synthetic OOD result by a very small margin over the physics-biased/no-residual variant. The pointwise MLP is best on ID. Full PolyCrystFormer improves on nominal kinetics and prior-free Transformer but does not beat either simpler learned comparison on all splits. The ablation suggests an inaccurate prior penalty can be counterproductive. Experimental P3HT calibration compares only the prespecified full model and two classical baselines; learned variants were not tested experimentally. No variant was tuned on the holdout.

Notebook cells were executed sequentially in-process using IPython because the hosted environment disallows Jupyter TCP transport. No training results are fabricated; training was run by the Python CLI.

## LinkedIn portfolio

**Project title:** PolyCrystFormer — Physics-Informed Transformer for Polymer Crystal Growth

Listed in the Projects section of [John Onyango Agumba’s LinkedIn profile](https://www.linkedin.com/in/john-agumba-jakobura/).


## Research collaboration and reuse

- [Research profile and related projects](https://github.com/Jakobura) · [ORCID](https://orcid.org/0000-0003-1990-9137)
- [Contributing and research collaboration](CONTRIBUTING.md)
- [Data access, provenance and limitations](DATA.md)
- [Machine-readable citation](CITATION.cff)


## Reproducibility and examples

See [reproducible examples and verification guidance](examples/README.md). These demonstrate the documented workflow and do not establish independent scientific validation.


## Research pre-release and collaboration

- Versioned source archive: [v0.1.0](https://github.com/Jakobura/PolyCrystFormer/releases/tag/v0.1.0).
- Independent reproducibility and collaboration: [open research issue](https://github.com/Jakobura/PolyCrystFormer/issues/1).

This is a research pre-release, not a production-ready or independently validated release. Existing licensing terms remain unchanged.

## Archived software citation

The exact GitHub release [v0.1.0](https://github.com/Jakobura/PolyCrystFormer/releases/tag/v0.1.0) is archived on Zenodo: **[10.5281/zenodo.25817631](https://doi.org/10.5281/zenodo.25817631)**. Cite this DOI when using that specific software archive.
