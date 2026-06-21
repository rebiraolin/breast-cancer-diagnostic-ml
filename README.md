<div align="center">

# 🎗️ Breast Cancer Diagnostic System

### A Multi-Model Machine Learning System for Tumor Classification

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

</div>

---

## 📖 Overview

Breast cancer is one of the most prevalent cancers worldwide, and early detection dramatically improves survival rates. This project implements a **complete, end-to-end machine learning pipeline** — from raw data exploration through model evaluation to an interactive diagnostic dashboard — that classifies breast tumors as **Malignant** or **Benign** using six distinct classification algorithms spanning linear models, probabilistic methods, kernel machines, neural networks, and ensemble learning.

Motivated by the need for accessible diagnostic tools, this project explores whether classical ML models can assist in early cancer detection. The project was developed as part of the **Introduction to Machine Learning course (SWEG4112)** at **Addis Ababa Science and Technology University**.

The system is trained on the **Wisconsin Breast Cancer (Diagnostic) Dataset**, a well-established benchmark containing **569 patient samples** and **30 numeric features** computed from digitized images of fine-needle aspirates (FNA) of breast masses. Features describe characteristics of cell nuclei such as radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, and fractal dimension.

---

## 📁 Project Structure

```
breast-cancer-diagnostic-ml/
├── notebooks/
│   ├── phase1_data_exploration.ipynb   # Data loading, EDA, preprocessing
│   ├── phase2_model_training.ipynb     # Training 4 classification models
│   ├── phase3_evaluation.ipynb         # Test evaluation, ROC, confusion matrices
│   └── phase6_ensemble_and_cv.ipynb    # Decision Tree, Random Forest, 5-fold CV
├── data/                               # Processed .npy train/val/test splits
├── models/                             # Saved .pkl model & scaler files (6 models + scaler)
├── plots/                              # All generated visualizations
├── reports/                            # Project reports & documentation
├── streamlit_app/
│   └── app.py                          # Interactive diagnostic dashboard (6 models)
├── requirements.txt
└── README.md
```

---

## 🏆 Models & Results

All six models were evaluated on a **held-out test set (15%)** that was never seen during training or validation:

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|:------|:--------:|:---------:|:------:|:--------:|:---:|
| **Logistic Regression** | **98.8%** | 98.2% | **100%** | **99.1%** | **0.9954** |
| SVM (RBF) | 97.7% | 96.4% | 100% | 98.2% | 0.9959 |
| Neural Network (MLP) | 94.2% | 93.0% | 98.1% | 95.5% | 0.9896 |
| Decision Tree | 93.0% | 91.4% | 98.1% | 94.6% | 0.9494 |
| Naive Bayes | 90.7% | 89.7% | 96.3% | 92.9% | 0.9780 |
| Random Forest | 88.4% | 89.3% | 92.6% | 90.9% | 0.9809 |

**Logistic Regression** was selected as the recommended model for deployment. In a medical diagnostic context, **Recall** (sensitivity) is prioritized over accuracy because a **False Negative** — telling a cancer patient they are healthy — carries far greater consequences than a False Positive. Logistic Regression achieved **perfect Recall (100%)** on the test set, meaning **zero missed cancer cases** out of 85 test samples. Its AUC of **0.9954** confirms excellent discriminative power across all classification thresholds, and its interpretable coefficients allow clinicians to understand *why* a prediction was made.

---

## 🔄 Cross-Validation

5-fold cross-validation was performed on all 6 models using the combined train+validation set, scoring on **Recall**. This provides a more reliable estimate of model performance than a single train/test split by evaluating each model across 5 different data partitions.

All models demonstrated **stable Recall** across folds, with Logistic Regression and SVM showing the lowest standard deviation — confirming they generalize consistently to unseen patient data regardless of the specific train/test composition.

---

## 🌲 Ensemble Learning

Phase 6 introduced two tree-based models to explore interpretable and ensemble approaches:

- **Decision Tree** — A single tree with `max_depth=5` that makes predictions via a series of if/else rules on feature thresholds. Highly interpretable but prone to high variance.
- **Random Forest** — An ensemble of 100 Decision Trees trained via **Bagging** (Bootstrap Aggregating). Each tree sees a random subset of data and features, and predictions are aggregated by majority vote.

**Bagging vs Boosting:** Bagging (used in Random Forest) reduces **variance** by averaging independent trees. Boosting (AdaBoost, Gradient Boosting) reduces **bias** by training trees sequentially, each correcting the previous tree's errors. We chose Bagging because our base learner already has low bias but high variance, and our small dataset (569 samples) makes Boosting's sequential error-correction prone to overfitting.

---

## 📊 Key Visualizations

| Plot | Description |
|:-----|:------------|
| `class_distribution.png` | Bar chart showing the Malignant vs Benign class balance (357 Benign, 212 Malignant) |
| `correlation_heatmap.png` | 30×30 Pearson correlation matrix revealing feature relationships and multicollinearity |
| `model_comparison_v2.png` | Grouped bar chart comparing all 4 metrics across all 6 models |
| `confusion_matrices_v2.png` | 2×3 grid of confusion matrices for all 6 models on the test set |
| `learning_curves.png` | Training vs cross-validation accuracy as training size increases — reveals overfitting patterns |
| `roc_curves_v2.png` | ROC curves with AUC scores for all 6 models on a single plot |
| `feature_importance.png` | Top 10 features ranked by Logistic Regression coefficients |
| `decision_tree.png` | Visual representation of the trained Decision Tree (depth 0–3) |
| `rf_feature_importance.png` | Top 10 features ranked by Random Forest Gini importance |
| `cross_validation_scores.png` | Box plot showing 5-fold CV Recall score distributions for all 6 models |

---

## 🚀 How to Run

### Prerequisites
- Python 3.10+
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/rebiraolin/breast-cancer-diagnostic-ml.git
cd breast-cancer-diagnostic-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebooks in order
#    Open Jupyter and execute each notebook sequentially:
#    Phase 1 → Phase 2 → Phase 3 → Phase 6
jupyter notebook

# 4. Launch the Streamlit diagnostic dashboard
streamlit run streamlit_app/app.py
```

The dashboard will open at `http://localhost:8501` where you can adjust patient feature sliders and see real-time predictions from all 6 models.

---

## 🎓 Course Alignment

This project directly maps to the topics covered in the **SWEG4112 — Introduction to Machine Learning** syllabus:

| Topic | Covered In |
|:------|:-----------|
| Supervised Learning | All Phases |
| Data Preprocessing & Feature Engineering | Phase 1 |
| Logistic Regression | Phase 2 |
| Naive Bayes (Bayes' Theorem) | Phase 2 |
| Support Vector Machines (Kernel Trick) | Phase 2 |
| Neural Networks / MLP (Backpropagation) | Phase 2 |
| Overfitting & Underfitting (Learning Curves) | Phase 3 |
| Precision, Recall & F1-Score | Phase 3 |
| Bias-Variance Tradeoff | Phase 3 |
| Decision Trees (Entropy & Gini Index) | Phase 6 |
| Random Forest & Ensemble Learning (Bagging) | Phase 6 |
| K-Fold Cross-Validation | Phase 6 |

---

## ⚠️ Limitations & Future Work

The models were trained exclusively on the **Wisconsin Breast Cancer Dataset**, which was collected from patients in the United States. This may limit generalizability to populations with different demographic and clinical profiles. Future work could involve **collecting and incorporating Ethiopian clinical data** to build a locally relevant, culturally sensitive diagnostic tool that better serves East African healthcare systems. Additionally, the current Streamlit dashboard exposes **10 of the 30 available features** for usability; future versions could include all 30 features with guided input forms, integrate SHAP-based explainability for individual predictions, and explore deep learning architectures for improved performance on larger datasets.

---

## 👨‍💻 Author

**Rebira Olin**

- 🏫 **University:** Addis Ababa Science and Technology University (AASTU)
- 📚 **Course:** Introduction to Machine Learning (SWEG4112)
- 🔗 **GitHub:** [github.com/rebiraolin](https://github.com/rebiraolin)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Built with ❤️ for advancing accessible healthcare through Machine Learning</sub>
</div>
