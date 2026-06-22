# Breast Cancer Diagnostic ML System: Technical Documentation

## 1. PROJECT METADATA
- **Title:** Breast Cancer Diagnostic ML System
- **Authors / Team Members:** 
  - Rajaf Dereje (ETS1123/15)
  - Rebira Oli (ETS1128/15)
  - Kidist Alemayehu (ETS0771/15)
  - Mikiyas Mechalo (ETS0944/15)
  - Paul Bereket (ETS1113/15)
  - Philipos Hailu (ETS1118/15)
- **University:** Addis Ababa Science and Technology University (AASTU)
- **Course:** Introduction to Machine Learning (SWEG4112)
- **Submission Date:** June 2026
- **Python Version:** 3.12.0
- **Key Library Versions:**
  - `numpy==2.4.2`
  - `pandas==3.0.1`
  - `matplotlib==3.10.8`
  - `seaborn==0.13.2`
  - `scikit-learn==1.8.0`
  - `joblib==1.5.3`
  - `jupyter==1.1.1`
  - `streamlit==1.57.0`

## 2. DATA SOURCE & PROVENANCE
- **Loading Method:** Extracted using `sklearn.datasets.load_breast_cancer()`
- **Original Source:** UCI Machine Learning Repository / Dr. William H. Wolberg, University of Wisconsin.
- *Note:* The same dataset is also distributed on Kaggle as "Breast Cancer Wisconsin (Diagnostic) Data Set" (uciml) in CSV form, but this project uses scikit-learn's built-in version to avoid external dependencies.
- **Total Samples:** 569
- **Features:** 30 numeric features
- **Classes:** Malignant (0) / Benign (1)
- **Exact Class Distribution:**
  - Benign: 357 samples
  - Malignant: 212 samples

## 3. DATA SPLITTING METHODOLOGY
- **Split Strategy:** Stratified 70/15/15 (Train/Validation/Test)
- **Random State:** `random_state=42`
- **Exact Sample Counts:**
  - Training set: 398 samples (69.9%)
  - Validation set: 85 samples (14.9%)
  - Test set: 86 samples (15.1%)
- **Stratification:** Stratification ensures that the original class ratio (Benign / Malignant ratio of ~1.68) is preserved across all three splits, preventing skewed training or validation.
- **Test Set Isolation:** The test set was strictly held out and untouched until Phase 3 to ensure final evaluations reflect completely unseen data, preventing data leakage and overfitting to the test set during the model iteration phase.

## 4. PREPROCESSING PIPELINE
- **Scaling:** Features were standardized using `StandardScaler` (zero mean, unit variance).
- **Leakage Prevention:** The scaler was fitted exclusively on the `X_train` data (`scaler.fit(X_train)`), and then applied to transform all splits (`X_train`, `X_val`, `X_test`). Fitting the scaler on the full dataset prior to splitting is a methodological error because it allows information about the global distribution (mean and variance) to leak into the training process.

## 5. MODEL INVENTORY

### Logistic Regression
- **Class:** `sklearn.linear_model.LogisticRegression`
- **Exact Hyperparameters:** `{'C': 1.0, 'class_weight': None, 'dual': False, 'fit_intercept': True, 'intercept_scaling': 1, 'l1_ratio': 0.0, 'max_iter': 1000, 'n_jobs': None, 'penalty': 'deprecated', 'random_state': 42, 'solver': 'lbfgs', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}`
- **Description:** Logistic Regression is a linear model that estimates the probability of a binary outcome using a logistic function. In this context, it assigns a coefficient (weight) to each feature, indicating its diagnostic importance.
- **Training Location:** `notebooks/phase2_model_training.ipynb`, Cell 4

### Naive Bayes
- **Class:** `sklearn.naive_bayes.GaussianNB`
- **Exact Hyperparameters:** `{'priors': None, 'var_smoothing': 1e-09}`
- **Description:** Gaussian Naive Bayes applies Bayes' theorem under the assumption that features are conditionally independent and normally distributed. It is computationally efficient and acts as a probabilistic baseline.
- **Training Location:** `notebooks/phase2_model_training.ipynb`, Cell 6

### Support Vector Machine (SVM)
- **Class:** `sklearn.svm.SVC`
- **Exact Hyperparameters:** `{'C': 1.0, 'break_ties': False, 'cache_size': 200, 'class_weight': None, 'coef0': 0.0, 'decision_function_shape': 'ovr', 'degree': 3, 'gamma': 'scale', 'kernel': 'rbf', 'max_iter': -1, 'probability': False, 'random_state': 42, 'shrinking': True, 'tol': 0.001, 'verbose': False}`
- **Description:** Uses the "kernel trick" (Radial Basis Function) to project data into a higher-dimensional space where classes become linearly separable, making it highly effective at handling non-linear decision boundaries.
- **Training Location:** `notebooks/phase2_model_training.ipynb`, Cell 8

### Neural Network (MLP)
- **Class:** `sklearn.neural_network.MLPClassifier`
- **Exact Hyperparameters:** `{'activation': 'relu', 'alpha': 0.0001, 'batch_size': 'auto', 'beta_1': 0.9, 'beta_2': 0.999, 'early_stopping': True, 'epsilon': 1e-08, 'hidden_layer_sizes': (64, 32), 'learning_rate': 'constant', 'learning_rate_init': 0.001, 'max_fun': 15000, 'max_iter': 1000, 'momentum': 0.9, 'n_iter_no_change': 10, 'nesterovs_momentum': True, 'power_t': 0.5, 'random_state': 42, 'shuffle': True, 'solver': 'adam', 'tol': 0.0001, 'validation_fraction': 0.1, 'verbose': False, 'warm_start': False}`
- **Description:** A Multi-Layer Perceptron (deep learning feedforward network). It learns complex, hierarchical feature interactions through its hidden layers, optimized via backpropagation.
- **Training Location:** `notebooks/phase2_model_training.ipynb`, Cell 10

### Decision Tree
- **Class:** `sklearn.tree.DecisionTreeClassifier`
- **Exact Hyperparameters:** `{'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': 5, 'max_features': None, 'max_leaf_nodes': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'random_state': 42, 'splitter': 'best'}`
- **Description:** Recursively partitions the data based on single-feature threshold tests that maximize information gain (minimize Gini impurity). The `max_depth=5` constraint was used to keep the model interpretable and avoid severe overfitting.
- **Training Location:** `notebooks/phase6_ensemble_and_cv.ipynb`, Cell 4

### Random Forest
- **Class:** `sklearn.ensemble.RandomForestClassifier`
- **Exact Hyperparameters:** `{'bootstrap': True, 'ccp_alpha': 0.0, 'class_weight': None, 'criterion': 'gini', 'max_depth': None, 'max_features': 'sqrt', 'max_leaf_nodes': None, 'max_samples': None, 'min_impurity_decrease': 0.0, 'min_samples_leaf': 1, 'min_samples_split': 2, 'min_weight_fraction_leaf': 0.0, 'n_estimators': 100, 'n_jobs': None, 'oob_score': False, 'random_state': 42, 'verbose': 0, 'warm_start': False}`
- **Description:** An ensemble learning method leveraging Bagging (Bootstrap Aggregating). It trains 100 distinct decision trees on random subsets of data and features, combining their outputs by majority vote. This reduces the inherently high variance of a single decision tree.
- **Training Location:** `notebooks/phase6_ensemble_and_cv.ipynb`, Cell 7

## 6. EVALUATION METHODOLOGY

**Metric Conventions:**
In this project, metrics such as Recall are reported primarily for the **Malignant** class (`pos_label=0`), representing Sensitivity. This convention diverges from the scikit-learn default (`pos_label=1` / Benign). The shift is necessary because in medical diagnostics, a False Negative (misclassifying a malignant tumor as benign) carries extreme clinical risk compared to a False Positive. Malignant Recall specifically measures the model's ability to catch true cancer cases.

**Metrics Defined:**
- **Accuracy:** The ratio of correctly predicted samples (true positives + true negatives) over the total number of samples.
- **Precision:** The proportion of predicted positive cases that are actually positive (minimizes false alarms).
- **Recall (Sensitivity):** The proportion of actual positive cases that the model correctly identifies (minimizes missed diagnoses).
- **F1-Score:** The harmonic mean of Precision and Recall, representing a balanced metric.
- **AUC-ROC:** The Area Under the Receiver Operating Characteristic Curve. Represents the probability that the model ranks a random positive instance higher than a random negative instance, across all classification thresholds.

**Cross-Validation:**
Phase 7 employed a 5-fold Stratified Cross-Validation on the combined training and validation sets (483 samples total). `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` was used. The scoring metric explicitly evaluated Malignant Recall using `make_scorer(recall_score, pos_label=0)`.

## 7. FINAL RESULTS TABLE
*Sourced directly from `reports/phase7_verified_results.csv` on the held-out test set.*

| Model | Accuracy | Precision | Recall (Benign, pos=1) | Recall (Malignant, pos=0) | F1-Score | AUC | CV Recall Mean (pos=0) | CV Recall Std (pos=0) |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Logistic Regression | 0.988372 | 0.981818 | 1.000000 | 0.96875 | 0.990826 | 0.995370 | 0.955556 | 0.037680 |
| SVM (RBF) | 0.976744 | 0.964286 | 1.000000 | 0.93750 | 0.981818 | 0.995949 | 0.955556 | 0.045134 |
| Neural Network (MLP) | 0.941860 | 0.929825 | 0.981481 | 0.87500 | 0.954955 | 0.989583 | 0.938889 | 0.040825 |
| Decision Tree | 0.930233 | 0.913793 | 0.981481 | 0.84375 | 0.946429 | 0.949363 | 0.938889 | 0.036851 |
| Naive Bayes | 0.906977 | 0.896552 | 0.962963 | 0.81250 | 0.928571 | 0.978009 | 0.916667 | 0.049690 |
| Random Forest | 0.883721 | 0.892857 | 0.925926 | 0.81250 | 0.909091 | 0.980903 | 0.966667 | 0.020787 |

## 8. FILE-BY-FILE PROJECT MANIFEST

| File Path | Description |
|:---|:---|
| `notebooks/phase1_data_exploration.ipynb` | Loads data, handles EDA, correlations, train/val/test splits, and scaler logic. |
| `notebooks/phase2_model_training.ipynb` | Initializes and trains the 4 baseline models (LR, NB, SVM, MLP). |
| `notebooks/phase3_evaluation.ipynb` | Evaluates the 4 baseline models on the test set, plots ROC and learning curves. |
| `notebooks/phase6_ensemble_and_cv.ipynb` | Expands to Decision Tree and Random Forest models, performs 5-fold CV. |
| `notebooks/phase7_verification_and_fix.ipynb` | Re-runs end-to-end evaluation with explicit label definitions (pos_label). |
| `data/X_train.npy` (and others) | Pre-scaled dataset subsets ensuring identical data availability across phases. |
| `models/*.pkl` | Serialized model objects and data scalers for persistence. |
| `plots/*.png` | Various visual outputs summarizing metric evaluations and data characteristics. |
| `reports/phase7_verified_results.csv` | Master sheet containing the verified test and cross-validation metrics. |
| `streamlit_app/app.py` | Front-end web dashboard allowing interactive ML diagnostics using Streamlit. |
| `requirements.txt` | Dependency specifications with exact versions. |
| `README.md` | Primary portfolio-facing documentation and project overview. |

## 9. HOW TO REPRODUCE
To completely rebuild the system from scratch:
1. `git clone https://github.com/rebiraolin/breast-cancer-diagnostic-ml.git`
2. `cd breast-cancer-diagnostic-ml`
3. `pip install -r requirements.txt`
4. Run Jupyter Notebooks in the following order:
   - `notebooks/phase1_data_exploration.ipynb`
   - `notebooks/phase2_model_training.ipynb`
   - `notebooks/phase3_evaluation.ipynb`
   - `notebooks/phase6_ensemble_and_cv.ipynb`
   - `notebooks/phase7_verification_and_fix.ipynb`
5. To test the dashboard interactively:
   - `streamlit run streamlit_app/app.py`

## 10. KNOWN LIMITATIONS
- **Single dataset/domain:** The project leverages only the Wisconsin Breast Cancer Dataset, limiting geographical and population transferability.
- **No hyperparameter tuning:** Grid/Random search methods were not strictly implemented; the models leverage default or manually selected hyperparameters.
- **Streamlit app limits:** The UI only uses 10 out of the 30 available diagnostic features for the user input sliders, with remaining values inferred from dataset means.
- **Small Dataset Size:** The total volume of 569 samples is low. The limited dataset scale manifests particularly in the wider cross-validation standard deviations for several models.
