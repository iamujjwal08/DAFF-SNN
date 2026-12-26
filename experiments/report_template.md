# DAFF-SNN on CHB-MIT: reimplementation report

Tables marked "Not run yet" have no result. Numbers labelled **paper** are from Zhang et al.; all other numbers are computed by this code.

## 1. Introduction
Automatic seizure detection classifies short EEG windows as ictal or non-ictal. DAFF-SNN (Zhang et al., 2026) uses a spiking network with channel and temporal attention and an adaptive spiking fusion module.

## 2. Research objectives
Reimplement the architecture on CHB-MIT, handle the class imbalance without touching validation or test distributions, evaluate on unseen patients, and compare honestly with the paper.

## 3. Original methodology (paper)
DS-Encoder, parallel channel- and temporal-attention SNN blocks, ASFM, two Conv-SNN blocks, dense block and classifier; T=32, Adam 1e-3, batch 64, 200 epochs, dropout 0.2, LIF threshold 1.0, reset 0.

## 4. Dataset
CHB-MIT scalp EEG, 256 Hz, paediatric subjects with intractable seizures. 22 bipolar channels are used; recordings lacking any of them are excluded and listed in preprocessing_summary.json. chb21 is the same person as chb01 and is kept on the same side of every split.

## 5. Class imbalance analysis
{{class_distribution}}

{{patient_distribution}}

## 6. Preprocessing
Zero-phase 4th-order Butterworth band-pass 0.1-50 Hz (second-order sections; order chosen here) on whole recordings; 10 s non-overlapping windows; a window is ictal if at least 50 % lies inside an annotation; per-channel z-score fitted on training windows only.

## 7. Signal quality (RMS, MSE, SNR, RMSC)
{{signal}}

No clean reference exists: MSE/RMSE are raw-to-filtered differences and SNR is a residual-based estimate. RMSC is not defined in the paper and is not computed.

## 8. Equations
- LIF: U[t] = H[t-1] + X[t]; S[t] = Hea(U[t] - u_th); H[t] = V_rest S[t] + beta U[t] (1 - S[t])
- Surrogate: g'(x) = a / (2 (1 + (pi a x / 2)^2))
- Weighted BCE: -[w y log s(z) + (1-y) log(1 - s(z))], w = N_neg / N_pos (training)
- Focal: -a_t (1 - p_t)^g log p_t
- Balanced accuracy = (sens + spec)/2; MCC = (TP TN - FP FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
- Average spike probability = spikes / (neurons x T)

## 9. Architecture
[B,32,22,80] -> encoder [B,32,22,80] -> CA and TA [B,32,22,80] -> ASFM [B,32,22,80] -> [B,32,32,40] -> [B,32,64,20] -> [B,32,200] -> [B,32,100] -> logit, averaged over T. Channel widths and dense units are not reported by the paper.

## 10. DS-Encoder
Depthwise Conv1d(3) -> pointwise Conv1d(1) -> BatchNorm -> LIF; 594 parameters for 22 channels, matching the paper's figure.

## 11. LIF neuron
State runs over the 32 time steps and resets for each window; leak beta=0.5 (not reported).

## 12. Channel attention
Binary mask LIF(BN(Conv(x))) multiplied with x, then 1x1 convolution and BatchNorm.

## 13. Temporal attention
Spiking Q, K, V (kernel 7, 4 heads); LIF(BN(Q K^T)) over time steps applied to V. No softmax.

## 14. ASFM
omega = LIF(BN(Linear(Conv(cat(F_C, F_T))))); W = F_C omega + F_T (1 - omega). Complementary selection does not guarantee a non-zero result, because either input can itself be zero.

## 15. Conv-SNN
Two blocks: MaxPool(2) -> Conv1d(3) -> BatchNorm -> LIF.

## 16. Dense classifier
Two Linear-LIF layers and a linear read-out giving one logit.

## 17. Class-imbalance solutions
Weighted BCE, focal loss, balanced batches, per-epoch undersampling of negatives (optional hard-negative mining), augmentation of training seizure windows, and a combined strategy. Comparison:

{{imbalance_comparison}}

## 18. Training configuration
See config/config.yaml and config/cpu_config.yaml. CPU settings differ from the paper's GPU settings. Checkpoints are chosen by validation PR-AUC, and the decision threshold is chosen on validation.

## 19. Evaluation metrics
Accuracy, precision, recall, F1, specificity, balanced accuracy, MCC, FPR, FNR, ROC-AUC, PR-AUC, spike probability, event sensitivity, false alarms per hour and detection delay.

## 20-23. Curves, confusion matrices, patient-wise and event-based results
{{runs}}

## 24. Ablation experiments
### Encoder
{{encoder_comparison}}

### Attention
{{attention_ablation}}

### Fusion
{{fusion_comparison}}

### Time steps
For T=24 and 48, 16 trailing samples per window are dropped because 2560 is not divisible by T.

{{timestep_comparison}}

## 25. Comparison with the original paper
**Paper** (not reproduced here): CHB-MIT average accuracy 98.2 %, recall 0.9765, precision 0.9845, F1 0.9763 (Table III); chb01 accuracy 99.3 %; leave-one-out accuracy 97.8 % (Table IV). The paper describes "adjusted preictal/interictal segments" without stating class counts or the split unit, so its numbers are not directly comparable with natural-distribution, unseen-patient results.

Differences and ambiguities: 23 channels in the text vs 22 in Table II; eq. 20 is not the derivative of eq. 21; eq. 9 (matrix product) and eq. 11 (element-wise) are shape-incompatible; widths, leak, surrogate slope, filter order and labelling rule are unreported.

## 26. Computational limitations
CPU-only training with 8 GB RAM restricts the number of folds, epochs and ablations. State which folds and settings were actually run.

## 27. Discussion
*To be written from the measured results above.*

## 28. Conclusion
*To be written from the measured results above.*

## 29. References
1. T. Zhang, L. He, D. Zhang, M. Li, Z. Chang, "DAFF-SNN...", IEEE J. Biomed. Health Informat., vol. 30, no. 1, pp. 315-327, 2026. doi:10.1109/JBHI.2025.3589392
2. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet", Circulation, vol. 101, pp. e215-e220, 2000.
3. A. Shoeb, "Application of machine learning to epileptic seizure onset detection and treatment", PhD thesis, MIT, 2009.
4. W. Fang et al., "SpikingJelly", Sci. Adv., vol. 9, eadi1480, 2023.
5. T.-Y. Lin et al., "Focal loss for dense object detection", ICCV, 2017.
