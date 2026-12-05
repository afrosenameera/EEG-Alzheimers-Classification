# EEG-based interpretable Alzheimer's classification

CSC 4850 Machine Learning, Fall 2026. Group 8 members: Debosmita Mallick and Nameera Afrose.

Classify individuals as either suffering from Alzheimer's disease (AD) or being cognitively normal (CN), based on resting state, eyes closed EEG. Regularised logistic regression (L1 and L2) is utilised as its parameters are easily interpreted. These are benchmarked against an SVM, k-NN, decision tree, random forest, gradient boosting and neural network (MLP). Participant-level evaluation is conducted.

## Contents

- [Key results](#key-results)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Method](#method)
- [Interpretation](#interpretation)
- [Limitations](#limitations)
- [Future work](#future-work)
- [References](#references)

## Key results

| Model / analysis | Result |
|---|---|
| L1 logistic regression. Nested cross-validation (5x10=50 iterations). | AUC = 0.85, accuracy = 78% |
| L1 logistic regression. Hold-out set, comprising 13 participants that were never part of the parameter optimisation. | 11/13 (85%) correct. |
| Baseline (always predict AD) | AUC = 0.50 |
| Baseline (age only) | AUC = 0.60 |
| External validation using 159 participants from another hospital. Random forest | AUC = 0.81 |
| External validation. Logistic regression (L1) | AUC = 0.76 |
| External validation. Neural network | AUC = 0.66 |
| External validation. SVM (RBF) | AUC = 0.65 |

External AUC values were obtained following centre-ing of the external data using the mean and standard deviation (SD) of the external set – no external labels are utilised. Without this centre-ing, logistic regression has an AUC value of around 0.70. For further detail, see `external_compare_results/external_all_models.csv`.

## Repository structure

Scripts should be executed sequentially. Each script generates output in its respective folder.

| Step | Script | Description | Output folder |
|---|---|---|---|
| 1 | `run_final.py` | Feature extraction. Generates EDA graphs. Separates hold-out set (n=13). Conducts nested cross-validation for all models and baselines. Evaluates hold-out set. Saves L1 parameters and a graph illustrating loss and C. | `final_results/` |
| 2 | `compare_models.py` | Integrates the neural network. For all models, determines accuracy, precision, recall, F1 and AUC. Additionally, creates ROC graphs, confusion matrices and hold-out set evaluation. | `comparison_results/` |
| 3 | `model_visuals.py` | Visualisations relating to models. Includes ROC graphs for 4 models, decision boundaries for logistic regression and SVM, importance for random forest, training and validation set accuracies (for overfitting assessment) and the frequency at which each feature is retained within L1. Also generates a file called `numbers.txt`. | `model_visuals/` |
| 4 | `check_features.py` | Assesses data leakage (individual features' AUCs) and the impact of excluding highly correlated features. | `feature_checks/` |
| 5 | `inspect_external.py` | (Optional) Displays information on the external data, including folder and file structure. | - |
| 6 | `external_test.py` | Extracts 7 averaged electrode features. Trains on ds004504 and evaluates once on the 159 external participants. Uses logistic regression. | `external_results/` |
| 7 | `external_compare.py` | Applies external validation to all models. | `external_compare_results/` |
| 8 | `report_figures.py` | Makes the extra figures and numbers used in the report: correlation matrix, L1/L2 confusion matrices, L1/L2 coefficients, Mann–Whitney tests, and epoch counts. |

`run_all.sh` executes scripts 1-4, 6 and 7 at once. `requirements.txt` lists required Python packages. Output directories are generated automatically.

## Data

Both data-sets are publicly available. Although substantial in size, they are not included in this repository. Therefore, prior to executing any scripts, users must download them.

**Primary dataset** OpenNeuro ds004504 (Greece). Contains 36 AD and 29 CN individuals (total n=65; the fronto-temporal dementia cohort is not analysed). 19 electrodes, 500Hz sampling rate. Eyes were closed during data collection. Pre-processing was already completed. This comprised band-pass filtering (0.5-45Hz), re-referencing and application of Artifact Subspace Reconstruction and ICA.

```bash
pip install openneuro-py
openneuro-py download --dataset ds004504 --target-dir ds004504 --include participants.tsv --include derivatives
```

**External dataset** Cejnek et al. (Czech Republic). Consists of 57 AD and 102 control individuals. This is solely for external validation. Its labels are never utilised for model training. To obtain this, visit https://doi.org/10.6084/m9.figshare.5450293. Decompress and relabel the main directory as 'dataset'.

Expected data structure:

```text
EEG-Alzheimers-Classification/
├── run_final.py
├── compare_models.py
├── model_visuals.py
├── ... (other scripts)
├── ds004504/      # primary dataset
└── dataset/       # external dataset
```

## Installation

Python 3.9 or newer is needed. Within the project directory:

```bash
pip install -r requirements.txt
```

Required Python packages: numpy, pandas, scipy, scikit-learn, matplotlib, mne and openneuro-py.

## Usage

Execute all scripts:

```bash
./run_all.sh
```

Or execute them individually:

```bash
python3 run_final.py        --root ds004504 --out final_results
python3 compare_models.py   --features final_results/features.csv --out comparison_results
python3 model_visuals.py    --features final_results/features.csv --out model_visuals
python3 check_features.py   --features final_results/features.csv --out feature_checks
python3 inspect_external.py --root dataset
python3 external_test.py    --features final_results/features.csv --ext dataset --out external_results --loose-fs 128
python3 external_compare.py --out external_compare_results
python3 report_figures.py   --features final_results/features.csv --out report_figures
```

### Options

- Include `--repeats 2` in scripts 1-3 for rapid execution with a reduced number of cross-validation iterations.
- Entering `python3 run_final.py --demo` enables code functionality to be assessed using simulated data. However, these are not analytical results.
- All processes are conducted with fixed random seeds (`SEED = 0`). Consequently, identical numerical outcomes will be achieved on re-execution. Some scripts are time-consuming as models are continually optimised and evaluated.

## Method

1. **Epoching.** Data is divided into 2 second epochs with 50% overlap. Noisy epochs (with robust z-scores >5 for peak-to-peak amplitudes) are discarded. Roughly 1.2% of epochs are removed in this way.
2. **Spectral analysis.** 0.5Hz frequency bins are used. Welch's technique is implemented.
3. **Bands.** Five bands fully cover the 0.5-45Hz range:

   | Band | Range | Notes |
   |---|---|---|
   | Delta | 0.5-4Hz | Extremely slow |
   | Theta | 4-8Hz | Slow |
   | Alpha | 8-13Hz | Relaxed state |
   | Beta | 13-25Hz | Faster |
   | Gamma | 25-45Hz | Extremely fast |

4. **Features.** For each channel, there are 12 features; 5 logarithmic absolute power values, 5 relative power values, a theta/alpha ratio and a slow/fast ratio. For 19 channels, this produces 228 features. Epoch features are averaged and therefore each individual corresponds to one data-row.
5. **Train/test division.** An 80/20 stratified division provides 52 train participants (29 AD, 23 CN) and 13 test participants (7 AD, 6 CN). The test set is only ever evaluated.
6. **Nested cross-validation.** This is performed on the 52 train participants. The outer loop is a 5-fold, 10-repetition stratified division (total 50 iterations). The inner stratified 5-fold loop is used to optimise hyper-parameters (e.g. C for logistic regression, which is varied across 11 powers of 10 between 10^-3 and 10^2). Standardisation and hyper-parameter optimisation are both undertaken on train-fold data. Class weights are equalised to prevent information leakage from the test set.
7. **Models.** L1 and L2 logistic regression (the main models), linear and RBF SVM, random forest, neural network (MLP), k-NN, decision tree and gradient boosting. Baseline models: always-AD and age only.
8. **Overfitting.** Train and test set accuracies for all models. This information is collated in the nested cross-validation process (see `model_visuals/4_train_vs_validation.png`).
9. **Interpretation.** For each feature, how frequently it is retained within L1 during the 50 train iterations. Alongside this, the associated parameter sign is analysed.
10. **Test set evaluation.** Models are evaluated once on the 13 test participants.
11. **External validation.** Seven averaged electrode, normalisation-insensitive features (5 relative powers and 2 ratios) are extracted as the external files do not contain channel identifiers. Furthermore, external data is sampled at 128 or 256Hz. As for external test set evaluation, models are trained on ds004504 and then evaluated, in a non-optimised manner, once on the 159 external participants.

Mean +/- SD values for the 50 iterations are:

| Metric | Definition |
|---|---|
| Accuracy | Proportion of correct model predictions. |
| Precision | Of those predicted to be AD, what proportion are actually AD? |
| Recall | Of those that are AD, what proportion were identified by the model? |
| F1 | Compromise between precision and recall. |
| ROC-AUC | How well the model discriminates between the two classes. 1.0 is flawless whereas 0.5 indicates random prediction. |

## Interpretation

AD individuals demonstrate increased theta (slow) power. Greater alpha and beta power is suggestive of good health. This aligns with previous studies analysing EEG data for Alzheimer's. Cross-validated model performance is comparable. Logistic regression is most readily interpreted, and also has the lowest train-test accuracy disparity. Thus it is least likely to over-learn train set information.

## Limitations

- Only 65 people are analysed in the primary dataset. Results differ by ~+/- 0.10 between cross-validation folds.
- Furthermore, the test set only contains 13 participants and thus may not be representative of the general population.
- Models display inferior performance on data from the second hospital.
- Whilst parameters identify relationships between brain wave data and AD, they do not establish causality.

## Future work

- Develop improved strategies for amalgamating data from multiple hospitals.
- Include fronto-temporal dementia (FTD) individuals.
- Investigate eyes-open data.
- Utilise larger, multi-hospital data-sets.

## References

1. Miltiadous, A. et al. (2023). A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects from routine EEG. *Data*, 8(6), 95.
2. Cejnek, M., Vysata, O., Valis, M., Bukovsky, I. (2021). Novelty detection-based approach for Alzheimer's disease and mild cognitive impairment diagnosis from EEG. *Medical & Biological Engineering & Computing*, 59, 2287-2296.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
4. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
