# Interpretable EEG-Based Alzheimer's Disease Classification
CSC 4850 Machine Learning, Fall 2026, Group 8: Debosmita Mallick & Nameera Afrose

Binary classification of Alzheimer's disease (AD) vs cognitively normal (CN) participants
from resting-state, eyes-closed EEG, using regularized logistic regression (L1, L2) as the
main model, compared with SVM, Random Forest, a neural network (MLP) and two baselines.

## Data
- **Main dataset:** OpenNeuro ds004504 (Miltiadous et al., 2023). 36 AD + 29 CN = 65
  participants (FTD excluded), 19 channels, 500 Hz, already preprocessed by the dataset
  authors (0.5-45 Hz filter, re-referencing, ASR, ICA).
  Download: `openneuro-py download --dataset ds004504 --target-dir ds004504 --include participants.tsv --include derivatives`
- **External test set:** Cejnek et al. (2021), figshare 5450293. 57 AD + 102 CN = 159
  participants from a different hospital. Used for testing only; its labels are never
  used for training.

## Install
    pip install -r requirements.txt

## Run (in this order)
    ./run_all.sh
or one by one:

| Step | Command | What it does |
|---|---|---|
| 1 | `python3 run_final.py --root ds004504 --out final_results` | Feature extraction (228 features per person), EDA plots, 80/20 held-out split, nested CV for all models + baselines, held-out test, L1 coefficients |
| 2 | `python3 compare_models.py --features final_results/features.csv --out comparison_results` | Adds the neural network; accuracy, precision, recall, F1, AUC for every model; ROC curves; confusion matrices; held-out results for every model |
| 3 | `python3 model_visuals.py --features final_results/features.csv --out model_visuals` | Model-specific figures: ROC (4 models), decision boundaries (LR vs SVM), Random Forest importance, training vs validation accuracy (overfitting check), L1 feature selection frequency |
| 4 | `python3 check_features.py --features final_results/features.csv --out feature_checks` | Leakage check (single-feature AUC) and effect of removing highly correlated features |
| 5 | `python3 inspect_external.py --root dataset` | Optional: prints the external dataset's folder and file format |
| 6 | `python3 external_test.py --features final_results/features.csv --ext dataset --out external_results --loose-fs 128` | Extracts 7 electrode-averaged features from the external set; trains on ds004504, tests once on the 159 external participants |
| 7 | `python3 external_compare.py --out external_compare_results` | Same external test for all models |

Add `--repeats 2` to steps 1-3 for a quick test run. `python3 run_final.py --demo` runs on
synthetic signals to check the code only (demo numbers are not results).

## Method summary
1. **Features:** 2-s epochs, 50% overlap; noisy epochs removed (robust z-score > 5 on
   peak-to-peak amplitude); Welch PSD (2-s windows, 0.5 Hz resolution); five bands
   (delta 0.5-4, theta 4-8, alpha 8-13, beta 13-25, gamma 25-45 Hz). Per channel:
   5 log absolute powers, 5 relative powers, theta/alpha ratio, slow/fast ratio = 12;
   12 x 19 channels = 228 features. Epoch features are averaged so each participant is one row.
2. **Split:** stratified 80/20. 52 development participants (29 AD / 23 CN) and 13 held-out
   participants (7 AD / 6 CN), used once at the end.
3. **Validation:** nested cross-validation on the 52 development participants.
   Outer loop: repeated stratified 5-fold CV, 10 repeats (50 rounds). Inner loop: stratified
   5-fold CV to tune hyperparameters (e.g. logistic regression C over 11 values from 10^-3 to 10^2).
   Standardization and tuning are fitted inside training folds only (no leakage).
   Balanced class weights.
4. **Models:** logistic regression L1 and L2 (main), linear and RBF SVM, Random Forest,
   neural network (MLP), plus kNN, decision tree and gradient boosting. Baselines: always-AD
   and age only.
5. **Metrics:** accuracy, precision, recall, F1, ROC-AUC (mean +/- SD over the 50 rounds).
6. **Overfitting check:** training-fold vs validation-fold accuracy for each model, recorded
   in the same 5-fold x 10-repeat nested CV (`model_visuals/4_train_vs_validation.png`).
7. **Interpretation:** how often L1 keeps each feature across the 50 training rounds, and
   the sign of its coefficient.
8. **External validation:** 7 electrode-averaged, scale-free features (5 relative powers +
   2 ratios), because the external files have no channel names and use 128/256 Hz.
   Models are trained on ds004504 and tested once, frozen, on the 159 external participants.

All random seeds are fixed (`SEED = 0`), so re-running gives the same numbers.

## Output folders
- `final_results/`: features.csv, eda_mean_psd.png, eda_boxplots.png, eda_summary.csv, cv_results_all_models.csv, model_comparison_auc.png, heldout_results.csv, confusion_heldout_best.png, coef_l1.png, loss_vs_C.png
- `comparison_results/`: cv_metrics_all_models.csv (accuracy, precision, recall, F1, AUC), heldout_all_models.csv, model_comparison_auc.png, model_comparison_accuracy.png, roc_curves.png, confusion_matrices_all.png
- `model_visuals/`: 1_roc_4models.png, 2_boundaries_lr_svm.png, 3_rf_importance.png, 4_train_vs_validation.png (+ .csv), 5_lr_what_it_learned.png, numbers.txt
- `feature_checks/`: single_feature_check.csv, drop_redundant_features.csv
- `external_results/`: external_features.csv, group_means.csv, external_results.csv, external_confusion.png, external_auc.png
- `external_compare_results/`: external_all_models.csv, external_all_models.png

## References
- Miltiadous, A. et al. (2023). A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects from routine EEG. *Data*, 8(6), 95.
- Cejnek, M., Vysata, O., Valis, M., Bukovsky, I. (2021). Novelty detection-based approach for Alzheimer's disease and mild cognitive impairment diagnosis from EEG. *Medical & Biological Engineering & Computing*, 59, 2287-2296.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825-2830.
