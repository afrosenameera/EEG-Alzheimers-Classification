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

Classification of Alzheimer’s using Brain waves (EEG)

CSC 4850 - Machine Learning - Fall 2026 - Group 8

Debosmita Mallick and Nameera Afrose

Introduction

Alzheimer’s is a disorder that can affect the brain. Often, patients will experience a slowing of their brain waves.

We analysed EEG data to analyse individuals’ brains and developed machine learning models to distinguish between:

- Alzheimer’s Disease (AD) patients

- Controls (CN)

EEG is a non-invasive method of analysing the brain which involves placing small electrodes on an individual’s head.

We focused on using Logistic Regression as it is easy to analyse. We also analysed our models alongside three additional machine learning models; Support Vector Machine, Random Forest and Neural Network.

Key Results

Below is a summary of key results produced.

Model / Analysis | Outcome

---|---

Logistic Regression (L1); 50-fold cross-validation | AUC = 0.85 and Accuracy = 78%

Final test – model tested on 13 new individuals | 11/13 individuals were correctly classified (85%)

Random Forest analysis – test on 159 new individuals from a further hospital | AUC = 0.81

Logistic Regression analysis – test on 159 new individuals from a further hospital | AUC = 0.76

Neural Network analysis – test on 159 new individuals from a further hospital | AUC = 0.66

Support Vector Machine (SVM) analysis – test on 159 new individuals from a further hospital | AUC = 0.65

Always predicting AD | AUC = 0.50

Age-only model | AUC = 0.60

Results analysis

Our models indicated that those with AD were more likely to demonstrate increased levels of theta brain waves (which correspond to slow brain waves). Conversely, greater alpha and beta brain waves were more highly correlated with healthy controls.

These results are consistent with previous Alzheimer’s research.

Whilst there were similarities in the outcomes produced by our various models, Logistic Regression was more easily analysed. In addition, it produced the smallest variance in outcomes between the training and testing phases, suggesting that it was also less prone to simply rote learning.

Project files

This project comprises various python files. These are ideally analysed in the order given below.

Main files

File | Description

---|---

1 | run_final.py | Loads in EEG data and analyses it. It also produces analysis graphs, and analyses and finally tests our models on 13 new individuals.

2 | compare_models.py | Introduces the Neural Network model and analyses models to determine their accuracy, precision, recall, F1-score and AUC. ROC and confusion matrices are also generated.

3 | model_visuals.py | Generates graphical outputs such as ROC and decision boundary graphs. It also analyses Random Forest feature importance and produces graphs comparing training and validation accuracy. L1 feature selection is analysed.

4 | check_features.py | Analyses features within our data and investigates the impact of removing highly similar ones. It also looks for data leakage.

5 | inspect_external.py | An optional file for analysing the structure of the external data set.

6 | external_test.py | Analyses our model using the second hospital’s data set.

7 | external_compare.py | Analyses all of our machine learning models using the second hospital’s data set.

Additional files

File | Description

---|---

run_all.sh | Enables all project files to be analysed with a single command.

requirements.txt | Lists the necessary python libraries.

Analysis output folders

Various analysis and graph files have been organised into folders.

Folder | Description

---|---

final_results/ | Holds feature analysis, graphs and outputs from analysing models and undertaking a final test. Additional files include L1 coefficients and a loss versus C graph.

comparison_results/ | Includes analysis of model accuracy, precision, recall, F1-score, AUC and graphs such as ROC and confusion matrices.

model_visuals/ | Graphical outputs are held in this folder. There is also a numbers.txt file which provides analysis results.

external_results/ | Contains outputs produced by analysing Logistic Regression on the second hospital’s data.

external_compare_results/ | Contains outputs produced by analysing all models on the second hospital’s data.

Data Sets

Two publicly available EEG data sets were analysed in this project. Due to their large size, these are not provided in this folder and must therefore be downloaded separately. Please download these before analysing the data.

1. Primary data set – OpenNeuro ds004504 (Greece)

There were a total of 65 individuals within this data set:

- 36 with AD

- 29 controls

There were 19 EEG electrodes. EEG was recorded at a sampling rate of 500 samples per second. Individuals’ eyes were closed during this analysis. Furthermore, the data had already been pre-processed by the data set originators.

Please first install the OpenNeuro software by typing:

```bash

pip install openneuro-py

```

Next, download the data set by entering:

```bash

openneuro-py download --dataset ds004504 --target-dir ds004504 --include participants.tsv --include derivatives

```

2. External data set – Cejnek et al. (Czech Republic)

There were 159 individuals within this data set:

- 57 with AD

- 102 controls

This data set was solely analysed and not used for model training.

Download: https://doi.org/10.6084/m9.figshare.5450293

Once downloaded, uncompress the files and re-name the primary folder ‘dataset’.

Expected folder structure

Following download, your folder structure should appear as follows:

```text

EEG-Alzheimers-Classification/

├── run_final.py

├── compare_models.py

├── model_visuals.py

├── ... (other Python files)

├── ds004504/      # Main dataset

└── dataset/       # External dataset

```

How to Analyse the Project

Installation

Ensure that you are using Python version 3.9 or above.

Within your project folder, open a terminal and enter:

```bash

pip install -r requirements.txt

```

Analysis

To analyse all project components, type:

```bash

./run_all.sh

```

Alternatively, the following can be used to analyse each project element:

```bash

python3 run_final.py        --root ds004504 --out final_results

python3 compare_models.py   --features final_results/features.csv --out comparison_results

python3 model_visuals.py    --features final_results/features.csv --out model_visuals

python3 check_features.py   --features final_results/features.csv --out feature_checks

python3 external_test.py    --features final_results/features.csv --ext dataset --out external_results --loose-fs 128

python3 external_compare.py --out external_compare_results

```

Notes

If time is limited then you can speed-up analysis by adding ‘--repeats 2’ to lines 1-3. This will decrease the number of analyses undertaken.

If you only wish to confirm that your code is functioning then enter ‘python3 run_final.py --demo’. This will utilise example data rather than actual EEG data. Outputs produced in demo mode should not however be regarded as project outputs.

To ensure that analyses can be replicated, we have set a seed value of ‘SEED = 0’.

Some analyses may take longer to complete as models are repeatedly analysed and tested.

This is to be expected.

Project Analysis

Below is a basic description of our data analysis and modelling processes.

1. Segmentation

EEG data was analysed in 2-second sections with 50% overlap. Particularly noisy data was excluded. Approximately 1.2% of data was discarded in this way.

2. Brain wave analysis

The Welch method was used to analyse the intensity of varying brain wave frequencies. An interval of 0.5Hz was used between frequencies.

3. Frequency band division

Brain waves were analysed and subsequently separated into 5 frequency bands.

Brain Wave | Frequency | Notes

---|---|---

Delta | 0.5-4Hz | Extremely slow

Theta | 4-8Hz | Slow

Alpha | 8-13Hz | Brain in a relaxed state

Beta | 13-25Hz | Faster brain waves

Gamma | 25-45Hz | Extremely fast

4. Feature production

Twelve feature values were produced for each EEG electrode. These comprised;

- Logarithmic values of each frequency band

- Percentages of each frequency band

- Theta/alpha ratio

- Slow/fast ratio

As there were 19 electrodes, 228 features were therefore analysed for each individual.

5. Participant separation

Of our 65 individuals, 52 were analysed to train and analyse our models. The remaining 13 were reserved for final testing.

6. Cross-validation

We undertook nested cross-validation to gain further insight regarding how well our models function when analysing new data.

- Outer cross-validation: 10 iterations of 5-folding to provide 50 analyses.

- Inner cross-validation: 5-folding was applied to establish ideal model parameters including C.

Only the training individuals within each cross-validation fold were analysed for data normalisation and model parameter optimisation to prevent data leakage.

7. Model comparison

Our models included Logistic Regression (both L1 and L2), SVM, Random Forest and Neural Network. Two additional baseline models were also analysed.

8. Overfitting investigation

By analysing training and validation accuracy we were able to assess whether or not our models were simply rote learning rather than effectively analysing data.

9. Final testing

Having analysed and refined our models, we then tested our chosen model on our 13 reserved individuals.

10. Further hospital data analysis

Finally, our models were analysed using the 159 individuals within the second data set. This enabled us to investigate how well our models functioned when analysing data from another hospital.

Model assessment

A number of measures were used to analyse our models.

Measure | Information

---|---

Accuracy | Percentage of correct model predictions.

Precision | Of those individuals that our model analysed as having AD, how many actually did?

Recall | Of those individuals that actually had AD, how many did our model identify?

F1-score | Compromise measure of precision and recall.

AUC | Demonstrates how well our model can differentiate between the two groups. A score of 1.0 indicates ideal differentiation, whereas 0.5 is broadly equivalent to random prediction.

Limitations

There are a number of points to consider regarding our analyses:

Our primary data set consists of a relatively limited number of individuals (just 65).

Outcomes can differ slightly between model analyses. We noted variations of approximately +/- 0.10.

Furthermore, there were only 13 individuals within our final test group. Consequently, our results may not fully reflect those of a wider population.

As mentioned previously, models performed less effectively when analysing data from the second hospital.

Although our analyses indicate trends and associations relating to brain waves, this does not confirm that these are causative in relation to AD.

Future Development

There are a number of areas in which our project could be further developed:

- Investigate improved methods for analysing data from EEG data sets obtained from different hospitals.

- Add a further group of individuals with a diagnosis of frontotemporal dementia (FTD).

- Analyse our models using EEG data obtained with individuals’s eyes open.

- Improve our analyses by using bigger data sets and drawing upon data from more hospitals.

References

1. Miltiadous, A et al. (2023) A dataset of scalp EEG recordings of Alzheimer’s disease, frontotemporal dementia and healthy subjects from routine EEG. Data, 8(6), 95.

2. Cejnek, M, Vysata, O, Valis, M, & Bukovsky, I. (2021) Novelty detection-based approach for Alzheimer’s disease and mild cognitive impairment diagnosis from EEG. Medical & Biological Engineering & Computing, 59, 2287-2296.

3. Pedregosa, F. et al. (2011) Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

4. Bishop, C.M. (2006) Pattern Recognition and Machine Learning. Springer.

Software and Libraries

This project utilised;

Python,

NumPy,

pandas,

SciPy,

scikit-learn,

matplotlib and

MNE.
