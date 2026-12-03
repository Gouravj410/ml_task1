# Data Directory

This directory is reserved for dataset documentation and any exported dataset snapshots if needed.

## Dataset Used

- **Name**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source**: `sklearn.datasets.load_breast_cancer()` (originally from UCI Machine Learning Repository / Dr. William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian)
- **Instances**: 569 samples (357 benign, 212 malignant)
- **Features**: 30 numeric continuous features computed from digitized images of a fine needle aspirate (FNA) of a breast mass (10 base nuclear characteristics × 3 summary statistics: mean, standard error, and worst/largest).

## Target Label Mapping Convention

In Scikit-learn's `load_breast_cancer()`:
- Original `0` = `malignant`
- Original `1` = `benign`

In this project, the target is **explicitly remapped** so that the positive class (`1`) represents **malignant** and `0` represents **benign**:
- `1` = Malignant (positive class; clinical event of interest)
- `0` = Benign (negative class)

Accordingly, `predict_proba(X)[:, 1]` directly represents the **estimated probability of malignancy**.
