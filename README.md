# DAFF-SNN on CHB-MIT (CPU)

The code is tested on synthetic EDFs only. It contains **no CHB-MIT results**; they appear after you run it.

## Setup (Windows PowerShell, Python 3.11)
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt

## Data
Put `chb01\ ... chb23\` (EDF + chbXX-summary.txt) in `data\chbmit\`, or point to them:
`--set paths.raw_dir=D:/datasets/chbmit`
`prepare` writes a float16 cache almost as large as the EDFs you include: check free disk space first.
If you move the data folder for `prepare`, use the same `paths.*` settings for later commands.

## Run
    pytest -q
    python main.py prepare
    python main.py summary --config config/cpu_config.yaml
    python main.py benchmark --config config/cpu_config.yaml
    python main.py figure data/chbmit/chb01/chb01_03.edf

First real run (one unseen patient):

    python main.py train --config config/cpu_config.yaml --folds chb01 --name lopo_main

Resume after Ctrl+C or a reboot: run the same command with the same `--name`.
Continue to other patients: `--folds chb01 chb02 chb03` (finished folds are skipped).
All LOPO folds: omit `--folds`.

Patient-specific chb01 (label it as such; it is not patient-independent):

    python main.py train --config config/cpu_config.yaml --set split.mode=patient_specific --name chb01_specific

Experiments (use a few folds; keep the same folds for all):

    python main.py experiment imbalance --config config/cpu_config.yaml --folds chb01 chb03 chb05
    python main.py experiment encoder   --config config/cpu_config.yaml --folds chb01 chb03 chb05
    python main.py experiment attention --config config/cpu_config.yaml --folds chb01 chb03 chb05
    python main.py experiment fusion    --config config/cpu_config.yaml --folds chb01 chb03 chb05
    python main.py experiment timesteps --config config/cpu_config.yaml --folds chb01 chb03 chb05
    python main.py report

Choose a strategy from the `*_selected.json` file (validation PR-AUC), never from test columns.
Ablations use the strategy in config.yaml (`combined`) unless you `--set imbalance.strategy=...`.

## Outputs
- `data/processed/`: processed_dataset.npz (window index), signals/, preprocessing_summary.json, channel_information.json
- `results/csv/`, `results/figures/`, `results/reports/`
- `results/runs/<name>/<fold>/`: history, metrics, predictions, confusion matrix, event metrics, curves, log
- `checkpoints/<name>/<fold>/`: best_model.pth, last_checkpoint.pth

## Choices not specified by the paper
BatchNorm before attention LIFs and on attention scores; filtering keeps zeros in place (C'=C);
temporal scores are applied by matrix product (eq. 11 is shape-incompatible); 24 maps for 4 heads;
conv widths 32/64, dense 200/100 (about 309k parameters; paper Fig. 10 shows about 286k); beta 0.5;
surrogate alpha 2; filter order 4; 50 % overlap label rule; augmentation on training seizure windows
only (watch for the model learning augmentation artefacts: compare with strategy `undersample`).

RMSC is not computed (undefined in the paper). SNR is residual-based, not true denoising SNR.


## Three-way preprocessing comparison (Contaminated / TVD / Existing)
Same folds, seed, model and training; only `data.preprocessing` changes (`contaminated` = raw EDF, `tvd` = Total
Variation Denoising only, `bandpass` = the existing 0.1-50 Hz filter). Each experiment has its own cache and results folder.

    pip install numba            # TVD is only fast with numba
    .\run_three_way.ps1 -Folds chb01,chb03,chb05      # or leave -Folds out for all LOPO folds
    python main.py compare                              # rebuild the tables from finished folds

Or by hand for one experiment:

    python main.py prepare --config config/cpu_config.yaml config/exp_tvd.yaml
    python main.py train   --config config/cpu_config.yaml config/exp_tvd.yaml --folds chb01 --name tvd

Outputs in `results/comparison/`: `classification_comparison.csv` (Split column = Validation/Test),
`..._test.csv`, `..._validation.csv`, `..._per_fold.csv`, `classification_comparison.xlsx`, `classification_comparison_table.md`.
An experiment that has not been run shows `NOT RUN`; nothing is filled in. Use the same `--folds` for all three.

TVD choices not fixed by any spec: lambda = `data.tvd.lambda_scale` x robust noise sigma per channel (default 1.0),
`data.tvd.mode` direct (TVD output is the signal) or baseline (signal minus TVD). Tune lambda on validation only:
`--set data.tvd.lambda_scale=2.0`.

`Contaminated_Data.mat` (54 simulated 19-channel signals) has no seizure labels, so it cannot be fed to the classifier.
`python experiments/tvd_check_mat.py Contaminated_Data.mat` only shows what TVD does to those signals.

## MATLAB TVD denoising (Contaminated_Data.mat)
Put the file at `data\contaminated_mat\Contaminated_Data.mat`, then:

    python experiments/denoise_mat.py                       # add --fs 200 only if you know the sampling rate
    python experiments/denoise_mat.py --clean Clean.mat     # only if you have sim<N>_clean variables

Writes `results/denoised_mat/Denoised_Data_TVD.mat` and `results/denoising_metrics/` (overall, simulation-wise, channel-wise CSV + xlsx, plots).
