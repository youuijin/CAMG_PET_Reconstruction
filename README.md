# Count-Adaptive Measurement Guidance for Flow-Based PET Reconstruction

Reproduction package for Euijin You's Fall 2026 Signal Processing mini-project.
The report PDF is distributed separately.

The study compares MLEM, Constant-DPS, unconditional FM + CAMG, and conditional FM
with zero, full, or quarter-strength guidance. All methods use the same synthetic
PET measurements within a case.

## Quick start

Use Python 3.10–3.12. From the repository root:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python reproduce.py --suite archive
    python reproduce.py --suite smoke --device cpu

The archive command recomputes the report statistics from original per-case
metrics. It does not load PyTorch or rerun the neural reconstructions. For
archive-only use, installing NumPy and Matplotlib at the versions in
[requirements.txt](requirements.txt) is sufficient.

The smoke command performs real reconstruction on the 25k-count test example
(subject 43, z=60, seed 101). It runs MLEM, both unconditional guidance policies,
and all three CFM variants. It writes per-case metrics, representative arrays,
and a side-by-side PDF. No dataset or checkpoint download is required once this
folder is present.

## Reproduce the experiments

For model reruns on a compatible NVIDIA GPU, use a CUDA-enabled PyTorch 2.5.1
installation and run:

    python reproduce.py --suite test --device cuda
    python reproduce.py --suite validation --device cuda
    python reproduce.py --suite random --device cuda

| Suite | Runs | Main outputs |
| --- | --- | --- |
| archive | Reaggregation of recorded per-case results | Tables 1–2 (CSV), fixed-strength timing (CSV), random-coincidence summary (CSV), regenerated Figure 2 |
| smoke | One 25k test sinogram, all six reconstruction methods, one FM seed | Per-case metrics, reconstructions, visual comparison |
| test | 27 test sinograms, three FM seeds, six methods, MLEM iteration sweep, fixed-strength timing control | Tables 1–2, newly rendered Figures 1–2, case metrics and example arrays |
| validation | 27 validation sinograms; two schedules, five strengths, three seeds; separate MLEM iteration sweep | Validation-only rankings for the constant and early schedules, suggested count-specific policy, and selected MLEM iterations |
| random | Nine saved 25k-emission sinograms with 0%, 10%, or 20% uniform random coincidences | Known-background MLEM, Constant-DPS, CAMG with the background modeled and omitted, and subject-aggregated metrics |

Each command writes to a separate directory under `runs/`. Use
`--out /path/to/new-directory` to run it again without overwriting an earlier run.
Use `--threads` to set PyTorch's CPU thread count. Test and random suites use the
frozen settings from the course report. The validation suite reports its
selections separately and does not change those settings.

The original test runs used an RTX A6000. CPU and CUDA generators produce
different initial noise tensors for the same numeric seed, and GPU systems may
also differ numerically. Use the archive suite for the original report numbers.
A reconstruction rerun, especially on CPU, can produce different FM metrics.
The package reproduces inference and validation from frozen weights. It does not
train the original models from scratch or reproduce the benchmark numbers of
the papers cited in the report.

## Expected report results

The archive suite reproduces the five methods in Table 1:

| Expected counts | MLEM | Constant-DPS | FM + CAMG | CFM only | CFM + CAMG |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500k | 19.137 | 18.163 | 18.163 | 17.756 | 19.269 |
| 100k | 17.041 | 16.405 | 16.562 | 15.911 | 16.585 |
| 25k | 15.220 | 14.850 | 15.050 | 14.632 | 14.962 |
| Equal-count mean | 17.133 | 16.473 | 16.592 | 16.100 | 16.939 |

Values are mean PSNR in dB. Slices and FM noise seeds are averaged within each
subject before subjects are weighted equally. The CFM quarter-strength ablation
and SSIM, NMSE, signed high-uptake bias, and sinogram residual RMSE are in the
appendix CSV. The trade-off figure uses the mean of per-case absolute ROI biases.

## Assets and provenance

- `assets/measurements/` contains the 54 frozen simulated measurement cases for
  the validation and test cohorts. The source phantoms are BrainWeb-derived
  2D PET simulations. Validation subjects are 18, 51, and 54. Test subjects
  are 43, 50, and 52. Each subject contributes axial slices 55, 60, and 65.
- `assets/random/` contains nine additional frozen uniform-background cases.
  The true emission expectation is fixed at 25k. The quoted random fraction is
  the background share of the **combined** count expectation.
- `assets/projector.npz` is the original 60-angle sparse Radon projector with
  192 detector bins. Measurements include the count scale and pixel size needed
  to apply it. The primary forward model omits attenuation, scatter, and randoms.
- `assets/models/` contains the exact selected parameter tensors without
  optimizer buffers: the unconditional EMA at step 15000 and the CFM
  checkpoint at step 4000. Original checkpoint hashes and keys are recorded in
  [reference/checkpoint_provenance.json](reference/checkpoint_provenance.json).
- `reference/` contains the case records and validation selections used
  by the archive suite. To regenerate the comparison in Figure 1, use the test
  suite to produce fresh reconstructions. The archive suite regenerates Figure 2.
- Check the immutable inputs with `sha256sum -c assets/SHA256SUMS` on Linux.

The simulated count scale is calibrated from the ground truth, and the count
category is known at inference. The subjects and seeds are those of the course
experiment. These are descriptive simulation results on a small, previously
explored cohort.

The anatomical phantom source is [BrainWeb's 20 normal anatomical models](https://brainweb.bic.mni.mcgill.ca/anatomic_normal_20.html).
See the [McGill BrainWeb documentation](https://www.mcgill.ca/bic/software/brainweb-mri-simulator)
and cite Aubert-Broche et al., *Twenty new digital brain phantoms for creation
of validation image data bases* (IEEE TMI, 2006) and *A new improved version
of the realistic digital brain phantom* (NeuroImage, 2006).
The distributed inputs are the course project's simulated PET arrays and
measurements. The folder contains no original 3D BrainWeb anatomy files.

## Local verification

This package was copied outside the development checkout and run there with
Python 3.10 and PyTorch 2.5.1 CPU. The asset hashes passed, archived Table 1
matched the submitted report at its displayed precision, and all 75
metric means in Table 2 agreed with the original aggregate CSV. The six-method
25k smoke run completed. A check on the 20% random-background case reproduced
the archived MLEM PSNR within 0.001 dB and ran both CAMG variants, with and
without the background in the sampling model. The complete CUDA sweeps were
not rerun in this environment.

## Train FM and CFM, then benchmark sampling

The commands below prepare the same 14/3/3 subject split as the report
(574/123/123 slices at z=40–80). Training writes new checkpoints under
`runs/`, while the supplied reproduction checkpoints remain under `assets/models/`.

### 1. Prepare the training data

From the repository root, in the Python environment used above:

    python -m pip install -r requirements-training.txt
    python prepare_training_data.py

This fetches the 20 public anatomical phantoms from BrainWeb over HTTPS, uses the
pinned BrainWeb simulator to generate FDG PET and attenuation maps, and prepares
the 128×128 slices. The local cache is under `data/` and is excluded from Git.
Use `python prepare_training_data.py --download-only` to fetch only the raw
phantoms. Data preparation times are written to `data/prepared/setup_timing.json`.

If the upstream project is available on the same machine, the following command
copies its already prepared slices and skips downloading and simulation:

    python prepare_training_data.py --from-prepared ../DDNM_for_PET/results/flow_matching_128_central/dataset

Use `python prepare_training_data.py --raw-dir /path/to/brainweb_original` for
already downloaded phantoms, or `--nifti-dir /path/to/brainweb_simulated` for
existing paired PET and attenuation volumes. Reusing prepared slices does not
require the optional BrainWeb package. Request a separate `--out` to prepare
a different dataset copy.

### 2. Train the models

The report recipe uses an unconditional FM training run followed by CFM
initialized from its selected EMA checkpoint. Commands for a CUDA machine:

    python train_fm.py --device cuda --steps 15000 --output-dir runs/train_fm
    python -m camg.train_cfm --device cuda --steps 15000 --init-checkpoint runs/train_fm/best.pt --output-dir runs/train_cfm

The default batch sizes are 32 for FM and 8 for CFM, as in the original recipe.
FM uses CUDA mixed precision and EMA. CFM uses float32 and includes on-the-fly
Poisson draws and backprojection in batch preparation. Both report
`training_steps.csv` with synchronized batch and optimizer timings and
`report.json` with setup time and training wall time. Training wall time also
includes validation and checkpoint writes. For a same-batch-size comparison,
pass the same `--batch-size` to both commands and compare optimizer time separately
from batch preparation. The timings describe the runs on your machine.

For a two-step pipeline check with a tiny validation subset, use separate
output directories. The CPU mode is useful when CUDA is unavailable:

    python train_fm.py --device cpu --steps 2 --batch-size 2 --validation-limit 2 --output-dir runs/fm_quick
    python -m camg.train_cfm --device cpu --steps 2 --batch-size 2 --train-limit 8 --validation-limit 2 --init-checkpoint runs/fm_quick/best.pt --output-dir runs/cfm_quick

Quick-check checkpoints only exercise the pipeline. Use the full recipe for
meaningful validation and the default datasets for comparisons with the report.

### 3. Time 30-step sampling

    python benchmark_sampling.py --device cuda --count 25k --warmup 2 --repeats 10 \
      --fm-checkpoint runs/train_fm/best.pt --cfm-checkpoint runs/train_cfm/best.pt \
      --out runs/sampling_trained

To time the bundled report checkpoints directly:

    python benchmark_sampling.py --device cuda --count 25k --warmup 2 --repeats 10 --out runs/sampling_report

Use `--device cpu` and the two `runs/*_quick/best.pt` files for a quick CPU
pipeline check. `sampling_times.csv` records each timed repeat. `summary.json`
reports the median sampling and end-to-end times for FM only, FM + CAMG,
CFM only, CFM + CAMG, and CFM + 25% guidance. For CFM, the script separately times
condition construction. Checkpoint loading and warm-up runs are excluded from
the medians. GPU runs synchronize at timing boundaries.

These training and timing commands extend the original reproduction package.
The HTTPS download endpoint was checked on subject 04 against the original
phantom's SHA-256. Training and sampling timings should be collected when you
execute the commands above.
