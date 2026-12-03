# Calibrated Probability Scoring Model

An end-to-end, reproducible machine learning project focused on **probabilistic risk estimation and probability calibration** using Python and Scikit-learn on the Breast Cancer Wisconsin (Diagnostic) Dataset.

> **Core Concept:** *"Calibration is the bridge between ranking and risk assessment."*

---

## Project Overview

In high-stakes domains such as healthcare triage, credit underwriting, and fraud detection, binary predictions (`0` or `1`) hide uncertainty and prevent cost-sensitive decision-making. This project trains and compares **Logistic Regression** and **Random Forest** classifiers alongside **Platt Scaling (Sigmoid)** and **Isotonic Regression** probability calibration across six total model configurations:

1. Logistic Regression – Uncalibrated
2. Logistic Regression – Sigmoid Calibrated
3. Logistic Regression – Isotonic Calibrated
4. Random Forest – Uncalibrated
5. Random Forest – Sigmoid Calibrated
6. Random Forest – Isotonic Calibrated

All preprocessing and cross-validated calibration are executed strictly on the training set (`80%`), keeping the stratified test set (`20%`) completely isolated until final evaluation.

---

## Key Features

- **Explicit Clinical Target Mapping:** Remaps Scikit-learn's original encoding (`0 = malignant, 1 = benign`) so **`1 = Malignant`** and **`0 = Benign`**, meaning `predict_proba(X)[:, 1]` directly estimates the probability of malignancy.
- **Leakage-Free Pipelines:** Uses `SimpleImputer(strategy="median")` and `StandardScaler` inside Scikit-learn `Pipeline` objects fitted exclusively on training folds.
- **Two Calibration Techniques:** Compares parametric Platt Scaling (`CalibratedClassifierCV(..., method="sigmoid")`) and non-parametric Isotonic Regression (`method="isotonic"`) using 5-fold `StratifiedKFold(random_state=42)` on training data only.
- **Manual ECE Implementation:** Computes 10-bin **Expected Calibration Error (ECE)** from scratch with explicit handling of empty bins and the upper boundary `p = 1.0`.
- **Comprehensive Evaluation & Artifacts:** Computes Accuracy, Precision, Recall, F1-score, ROC-AUC, Brier Score, Log Loss, and ECE; exports comparison metrics to CSV, saves all six trained pipelines via `joblib`, generates 11 publication-quality charts, and documents empirical results in a formal Microsoft Word report (`.docx`) plus supplementary Markdown documentation.

---

## Technology Stack

- **Language:** Python 3.12
- **Notebook Environment:** Jupyter Notebook / VS Code with Jupyter Extension
- **Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, SciPy, Joblib

---

## Dataset Information

- **Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset (`sklearn.datasets.load_breast_cancer`)
- **Samples:** `569` (`357` Benign / `62.74%`, `212` Malignant / `37.26%`)
- **Features:** `30` continuous nuclear morphology features (`mean`, `error`, and `worst` statistics for 10 base measurements)
- **Data Quality:** `0` missing values, `0` duplicate rows

---

## Project Structure

```text
Calibrated-Probability-Scoring-Model/
├── notebooks/
│   └── Calibrated_Probability_Scoring_Model.ipynb   # Primary end-to-end executable implementation
├── data/
│   └── README.md                                    # Dataset & target-mapping documentation
├── models/
│   ├── README.md                                    # Saved Joblib model inventory
│   └── *.joblib                                     # 6 serialized model pipelines/calibrators
├── reports/
│   ├── Calibrated_Probability_Scoring_Model_Report.docx  # Primary formatted Word report
│   ├── Final_Project_Report.md                           # Supplementary Markdown report
│   ├── Model_Comparison.csv                              # Consolidated evaluation metrics table
│   └── figures/                                          # 11 exported EDA & calibration visualizations
├── src/
│   └── README.md                                    # Architectural note on notebook-first design
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation and Environment Setup

### Windows PowerShell

```powershell
# 1. Navigate to the project root directory
cd C:\Users\krish\Desktop\Gourav\Edquest\ml_task1

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux (bash/zsh)

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Launch and Execute the Project

### Option 1: Interactive Jupyter Notebook (or VS Code)

In Windows PowerShell:

```powershell
python -m jupyter notebook notebooks\Calibrated_Probability_Scoring_Model.ipynb
```

Or open `notebooks/Calibrated_Probability_Scoring_Model.ipynb` directly in **VS Code** with the Jupyter extension and select **Run All**.

### Option 2: Headless End-to-End Execution via PowerShell

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\Calibrated_Probability_Scoring_Model.ipynb --ExecutePreprocessor.timeout=180
```

---

## Explanation of Evaluation Metrics

- **Accuracy / Precision / Recall / F1-Score:** Classification metrics evaluated at the standard `0.50` probability cutoff.
- **ROC-AUC:** Threshold-independent ranking metric measuring how well malignant cases rank above benign cases (higher is better).
- **Brier Score:** Mean squared error of predicted probabilities vs. binary outcomes; captures both calibration and refinement (lower is better).
- **Log Loss:** Cross-entropy proper scoring rule that heavily penalizes confident wrong predictions (lower is better).
- **Expected Calibration Error (ECE):** Weighted average absolute difference between empirical positive frequency and mean predicted probability across 10 uniform bins (lower is better).

---

## Observed Outputs Summary

Executing `notebooks/Calibrated_Probability_Scoring_Model.ipynb` produces:
- `reports/Model_Comparison.csv` with all six configurations evaluated on the `114`-sample stratified test split:
  - **Best Overall Calibration & Probability Accuracy:** `Logistic Regression – Isotonic Calibrated` (`Accuracy = 0.9737`, `Brier Score = 0.0178`, `Log Loss = 0.0762`, `ECE = 0.0287`).
  - **Highest ROC-AUC:** `Logistic Regression – Sigmoid Calibrated` (`ROC-AUC = 0.9964`), though Sigmoid calibration increased LR's `ECE` (`0.0302` $\rightarrow$ `0.0712`) and `Brier Score` (`0.0213` $\rightarrow$ `0.0313`).
  - **Random Forest Calibration:** Isotonic calibration reduced Random Forest `ECE` (`0.0445` $\rightarrow$ `0.0355`) and `Brier Score` (`0.0323` $\rightarrow$ `0.0308`).
- `reports/figures/*.png` (4 EDA figures + 7 calibration & model comparison figures).
- `models/*.joblib` (all 6 trained model artifacts).
- `reports/Calibrated_Probability_Scoring_Model_Report.docx` (primary formatted Microsoft Word project report with embedded figures, tables, and updateable TOC).
- `reports/Final_Project_Report.md` (supplementary Markdown report referencing actual results).

---

## Limitations & Disclaimer

- **Educational Purpose Only:** This dataset (`569` historical FNA records) and model are strictly for **educational and methodological demonstration**. They **must not** be used for medical diagnosis or clinical decision-making.
- **Sample Size:** With `114` test samples divided into `10` probability bins, intermediate ECE bins are sparsely populated and exhibit finite-sample variance.
- **Single Split & Cohort:** Results reflect a single stratified `80:20` split (`random_state=42`) on one benchmark cohort without external validation.
