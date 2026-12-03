# Models Directory

This directory stores serialized Scikit-learn pipelines and calibrated estimators generated during notebook execution using `joblib`.

## Expected Artifacts

After executing `notebooks/Calibrated_Probability_Scoring_Model.ipynb`, the following trained model files are saved here:

1. `logistic_regression_uncalibrated.joblib` — Uncalibrated Logistic Regression pipeline (`SimpleImputer` + `StandardScaler` + `LogisticRegression`)
2. `logistic_regression_sigmoid.joblib` — Platt-scaled (Sigmoid) `CalibratedClassifierCV` wrapping the Logistic Regression pipeline
3. `logistic_regression_isotonic.joblib` — Isotonic Regression `CalibratedClassifierCV` wrapping the Logistic Regression pipeline
4. `random_forest_uncalibrated.joblib` — Uncalibrated Random Forest pipeline (`SimpleImputer` + `RandomForestClassifier`)
5. `random_forest_sigmoid.joblib` — Platt-scaled (Sigmoid) `CalibratedClassifierCV` wrapping the Random Forest pipeline
6. `random_forest_isotonic.joblib` — Isotonic Regression `CalibratedClassifierCV` wrapping the Random Forest pipeline

> **Note**: All preprocessing and calibration steps are fit exclusively on the 80% training split (`random_state=42`) to prevent data leakage.
