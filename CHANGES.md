# What changed (v2)

New files
- preprocessing/tvd.py: exact 1-D Total Variation Denoising (Condat 2013), per-channel lambda = lambda_scale x noise sigma
- preprocessing/pipeline.py: switch contaminated / tvd / bandpass
- evaluation/comparison.py: pooled Accuracy(%), Recall, Precision, F1 (seizure = positive) for validation and test, CSV + Excel + Markdown
- config/exp_contaminated.yaml, exp_tvd.yaml, exp_existing.yaml; run_three_way.ps1
- experiments/tvd_check_mat.py: TVD sanity check on Contaminated_Data.mat
- tests/test_tvd.py, tests/test_comparison.py

Edited files (small)
- preprocessing/prepare_dataset.py: one line, bandpass(...) -> apply_preprocessing(...)
- config/config.yaml: data.preprocessing (default bandpass = old behaviour) and data.tvd
- utils/common.py: --config accepts several files
- main.py: new `compare` command, --config takes several files
- README.md: new section

Unchanged: model, training loop, splits, losses, balancing, existing evaluation. Default behaviour is identical to v1.

# v2.1 additions (nothing existing was removed; the DAFF-SNN model code is untouched)
- evaluation/denoising_metrics.py, experiments/denoise_mat.py: TVD on sim1_con..sim54_con -> results/denoised_mat/Denoised_Data_TVD.mat
  (sim1_denoised..sim54_denoised), metrics + Excel/CSV + plots in results/denoising_metrics/
- evaluation/comparison.py: adds Confusion Matrix column, Markdown matrices and an Excel "Confusion matrices" sheet
- tests/test_denoising_metrics.py
- RMS-C is not computed (no exact definition given). RRMSE / true SNR only with --clean <mat with sim<N>_clean>.
- Contaminated_Data.mat has no labels, patient IDs, metadata or sampling rate: classification_readiness.json records that.
