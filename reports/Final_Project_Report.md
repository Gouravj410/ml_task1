# Final Project Report: Calibrated Probability Scoring Model

---

## 1. Project Title

**Calibrated Probability Scoring Model: An End-to-End Machine Learning System for Probabilistic Risk Estimation and Calibration**

---

## 2. Abstract

Standard supervised classification pipelines frequently optimize decision boundaries or rank-ordering metrics (such as Accuracy and ROC-AUC) without verifying whether the emitted probability scores correspond to true empirical event frequencies. Using the Breast Cancer Wisconsin (Diagnostic) Dataset ($N = 569$ instances, $30$ continuous nuclear features, explicitly encoded with `1 = Malignant` and `0 = Benign`), this project designs and evaluates a reproducible, leakage-free machine learning pipeline comparing **Logistic Regression** and **Random Forest** classifiers before and after **Platt Scaling (Sigmoid Calibration)** and **Isotonic Regression**. Calibration is performed exclusively via 5-fold stratified cross-validation on the $80\%$ training split ($n = 455$), while final discrimination and probability quality are evaluated on the untouched $20\%$ stratified test split ($n = 114$) using Accuracy, Precision, Recall, F1-score, ROC-AUC, Brier Score, Log Loss, and a manually implemented 10-bin Expected Calibration Error (ECE). Experimental results demonstrate that **Logistic Regression – Isotonic Calibrated** achieves the strongest overall probabilistic and classification performance on the test set (Accuracy = `0.9737`, Brier Score = `0.0178`, Log Loss = `0.0762`, ECE = `0.0287`), whereas **Logistic Regression – Sigmoid Calibrated** achieves the highest ROC-AUC (`0.9964`) but degrades calibration quality (ECE = `0.0712`, Brier Score = `0.0313`), underscoring that post-hoc calibration does not automatically improve every metric for every base model and must be validated empirically.

---

## 3. Introduction

In real-world risk-sensitive domains—including medical triage, credit scoring, and fraud prevention—binary decisions (`0` or `1`) hide critical uncertainty. Predicting that a biopsy has a $52\%$ probability of malignancy versus a $99\%$ probability of malignancy yields the same hard label under a default $0.50$ cutoff, yet demands very different downstream actions.

> **Central Principle:** *"Calibration is the bridge between ranking and risk assessment."*

While ranking metrics such as ROC-AUC evaluate whether positive cases score higher than negative cases, **probability calibration** measures whether a predicted probability $p$ faithfully reflects the observed frequency of positives among instances assigned score $p$. This project builds a complete, self-contained, and reproducible implementation of calibrated probability scoring in Python and Scikit-learn.

---

## 4. Problem Statement

Machine learning classifiers trained for accuracy or margin separation often emit miscalibrated probabilities:

1. **Threshold-dependent hard labels (`predict()`):** Collapsing continuous scores into `{0, 1}` destroys risk granularity and prevents cost-sensitive decision thresholds.
2. **Algorithmic miscalibration:** Variance-reducing tree ensembles (such as Random Forest) often compress predicted probabilities away from `0` and `1` toward intermediate values, whereas secondary parametric calibration on already log-loss-optimal models can introduce underconfidence on small datasets.
3. **Blind spots in standard metrics:** Accuracy and ROC-AUC are insensitive to systematic calibration shifts; a model can maintain near-perfect ROC-AUC while severely under- or over-estimating absolute risk.

To address these gaps, we build a controlled comparative framework that isolates calibration effects from data leakage and evaluates both discrimination and probability reliability.

---

## 5. Objectives

1. Load and explore the Breast Cancer Wisconsin (Diagnostic) Dataset, explicitly remapping labels so `1 = Malignant` and `0 = Benign` so `predict_proba()[:, 1]` measures malignancy risk.
2. Construct leakage-free Scikit-learn preprocessing pipelines with stratified `80:20` train-test splitting (`random_state=42`), median imputation, and training-only feature scaling.
3. Train two contrasting classifiers: **Logistic Regression** (linear parametric log-odds model) and **Random Forest** (`200`-tree non-parametric ensemble).
4. Apply **Platt Scaling (`method="sigmoid"`)** and **Isotonic Regression (`method="isotonic"`)** via `CalibratedClassifierCV` using 5-fold stratified cross-validation strictly inside the training set.
5. Implement **10-bin Expected Calibration Error (ECE)** manually and evaluate all six model configurations across classification metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC) and probability metrics (Brier Score, Log Loss, ECE).
6. Generate six publication-ready visualizations and interpret empirical findings and real-world healthcare decision implications without fabricating or overstating results.

---

## 6. Dataset Description

- **Source:** `sklearn.datasets.load_breast_cancer()` (Wisconsin Diagnostic Breast Cancer dataset; Street, Wolberg, & Mangasarian, 1993).
- **Dimensions:** $569$ samples $\times$ $30$ continuous numeric features (plus remapped target `malignant` and readable `diagnosis` label).
- **Feature Groups:** Ten nuclear morphology measurements (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal dimension`), each summarized by `mean`, `error` (standard error), and `worst` (mean of three largest values).
- **Data Quality Audit:**
  - Missing values: `0`
  - Exact duplicate rows: `0`
  - Class distribution: `357` Benign (`62.74%`) and `212` Malignant (`37.26%`).
- **Explicit Target Remapping:** Scikit-learn natively encodes `0 = malignant` and `1 = benign`. In this project, targets were explicitly inverted (`(target == 0).astype(int)`) so **`1 = Malignant`** and **`0 = Benign`**, ensuring predicted probabilities correspond directly to malignancy probability.

---

## 7. Technologies Used

| Component | Tool / Library | Verified Version | Purpose |
|---|---|---|---|
| Language | Python | `3.12.10` | Core implementation |
| Notebook Environment | Jupyter / nbconvert | `7.5.7` / `7.17.1` | Interactive development & execution |
| Numerical & Tabular | NumPy, Pandas | `2.4.6`, `3.0.3` | Data structures and array math |
| Machine Learning | Scikit-learn | `1.9.0` | Pipelines, classifiers, `CalibratedClassifierCV`, metrics |
| Scientific Computing | SciPy | `1.17.1` | Underlying numerical routines |
| Visualization | Matplotlib, Seaborn | `3.11.0`, `0.13.2` | Publication-quality statistical and calibration plots |
| Serialization | Joblib | `1.5.3` | Saving trained uncalibrated and calibrated pipelines |

---

## 8. Methodology

The end-to-end experimental workflow enforces strict separation between training/calibration data and final evaluation data:

1. **Stratified Split (`80:20`, `random_state=42`):**
   - Training set: `455` samples (`285` Benign, `170` Malignant; `37.36%` positive rate).
   - Testing set: `114` samples (`72` Benign, `42` Malignant; `36.84%` positive rate).
2. **Base Pipelines:**
   - **Logistic Regression:** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()` $\rightarrow$ `LogisticRegression(C=1.0, max_iter=1000, random_state=42)`.
   - **Random Forest:** `SimpleImputer(strategy="median")` $\rightarrow$ `RandomForestClassifier(n_estimators=200, random_state=42)`.
3. **Training-Only Calibration:**
   - Each base pipeline is wrapped in `CalibratedClassifierCV(estimator=..., method=..., cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))` for both `method="sigmoid"` and `method="isotonic"`, fit exclusively on `(X_train, y_train)`.
4. **Uniform Test Evaluation:**
   - All six models predict probabilities on the exact same held-out test set `X_test` (`n = 114`), and all metrics are computed against `y_test` with automated assertions checking finiteness and `[0, 1]` bounds.

---

## 9. Data Preprocessing

Preprocessing addresses three structural properties identified during data understanding:

1. **Defensive Imputation:** Although the Wisconsin dataset has zero missing values, `SimpleImputer(strategy="median")` inside each `Pipeline` ensures unseen inference inputs with missing values are imputed using training-fold medians only.
2. **Feature Standardization:** Predictor scales vary over orders of magnitude (e.g., `mean smoothness` vs. `worst area` up to `4254.0`). `StandardScaler()` standardizes features inside the Logistic Regression pipeline (fit only on training folds), while Random Forest remains invariant to monotonic feature scaling.
3. **Leakage Prevention:** Because `SimpleImputer` and `StandardScaler` reside inside the `Pipeline` passed to `CalibratedClassifierCV`, every cross-validation fold computes its own imputation medians and scaling statistics strictly on its fold-training subset.

---

## 10. Exploratory Data Analysis

Exploratory analysis confirmed strong nuclear morphological separation between benign and malignant tumors alongside high feature multicollinearity:

- **Top Linearly Correlated Features with Malignancy (Pearson $|r|$):** `worst concave points` (`0.7936`), `worst perimeter` (`0.7829`), `mean concave points` (`0.7766`), `worst radius` (`0.7765`), `mean perimeter` (`0.7426`), `worst area` (`0.7338`), `mean radius` (`0.7300`), and `mean area` (`0.7090`).
- **Multicollinearity:** Geometric size variables (`mean radius`, `mean perimeter`, `mean area`) correlate at $r \ge 0.99$, motivating L2-regularized Logistic Regression and feature-subsampled Random Forests.

![Target Class Distribution](figures/01_target_class_distribution.png)

![Feature Distributions by Diagnosis](figures/02_feature_distributions_by_class.png)

![Correlation Heatmap](figures/03_correlation_heatmap.png)

![Feature Boxplots by Class](figures/04_feature_boxplots_by_class.png)

---

## 11. Model Development

Six total model configurations were trained and serialized in `models/`:

1. **Logistic Regression – Uncalibrated** (`logistic_regression_uncalibrated.joblib`)
2. **Logistic Regression – Sigmoid Calibrated** (`logistic_regression_sigmoid.joblib`)
3. **Logistic Regression – Isotonic Calibrated** (`logistic_regression_isotonic.joblib`)
4. **Random Forest – Uncalibrated** (`random_forest_uncalibrated.joblib`)
5. **Random Forest – Sigmoid Calibrated** (`random_forest_sigmoid.joblib`)
6. **Random Forest – Isotonic Calibrated** (`random_forest_isotonic.joblib`)

Throughout the project, `predict_proba(X)[:, 1]` serves as the primary output rather than `predict(X)`, preserving continuous risk estimates required for proper scoring rules and cost-sensitive thresholding.

---

## 12. Probability Calibration Techniques

### Platt Scaling (Sigmoid Calibration)
Platt Scaling (`method="sigmoid"`) fits a 2-parameter logistic regression curve $P(y=1 \mid f) = \frac{1}{1 + \exp(Af + B)}$ on out-of-fold classifier scores $f$. Because it estimates only two scalar parameters, it is resistant to overfitting on smaller datasets and is well suited when miscalibration has a symmetric S-shaped distortion.

### Isotonic Regression
Isotonic Regression (`method="isotonic"`) fits a non-parametric, monotonically non-decreasing step function minimizing squared error against binary outcomes. It can correct arbitrary monotonic distortions without assuming a sigmoidal shape, though on smaller calibration folds ($n \approx 91$ per fold in 5-fold CV of `455` samples) its step function can introduce piecewise ties or sharp probability jumps.

---

## 13. Evaluation Metrics

- **Accuracy, Precision, Recall, F1-score:** Computed at the standard $0.50$ probability threshold to track hard-decision performance.
- **ROC-AUC:** Measures threshold-independent ranking separation between malignant and benign cases (higher is better).
- **Brier Score:** $\frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$, a proper scoring rule combining calibration and refinement (lower is better).
- **Log Loss:** $-\frac{1}{N}\sum_{i=1}^N [y_i \log(p_i) + (1-y_i)\log(1-p_i)]$, heavily penalizing confident errors (lower is better).
- **Expected Calibration Error (ECE):** Computed manually across $B = 10$ uniform bins $[0.0, 0.1), \dots, [0.9, 1.0]$ as $\sum_{b=1}^{10} \frac{n_b}{N} |\text{accuracy}(b) - \text{confidence}(b)|$, explicitly handling empty bins and boundary value $p = 1.0$ (lower is better).

---

## 14. Experimental Results

All six configurations were evaluated on the exact same $N = 114$ test samples (`72` Benign, `42` Malignant), exported to [Model_Comparison.csv](Model_Comparison.csv):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier Score | Log Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression – Uncalibrated | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 | 0.0213 | 0.0773 | 0.0302 |
| Logistic Regression – Sigmoid Calibrated | 0.9649 | 1.0000 | 0.9048 | 0.9500 | **0.9964** | 0.0313 | 0.1208 | 0.0712 |
| Logistic Regression – Isotonic Calibrated | **0.9737** | 0.9756 | **0.9524** | **0.9639** | 0.9934 | **0.0178** | **0.0762** | **0.0287** |
| Random Forest – Uncalibrated | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9942 | 0.0323 | 0.1154 | 0.0445 |
| Random Forest – Sigmoid Calibrated | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9944 | 0.0306 | 0.1198 | 0.0515 |
| Random Forest – Isotonic Calibrated | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9911 | 0.0308 | 0.1157 | 0.0355 |

### Calibration Deltas Relative to Uncalibrated Baselines

- **Logistic Regression – Sigmoid vs. Uncalibrated:** $\Delta\text{Acc} = 0.0000$, $\Delta\text{AUC} = +0.0003$, $\Delta\text{Brier} = +0.0100$ (worse), $\Delta\text{LogLoss} = +0.0435$ (worse), $\Delta\text{ECE} = +0.0410$ (worse).
- **Logistic Regression – Isotonic vs. Uncalibrated:** $\Delta\text{Acc} = +0.0088$ (better), $\Delta\text{AUC} = -0.0026$, $\Delta\text{Brier} = -0.0035$ (better), $\Delta\text{LogLoss} = -0.0011$ (better), $\Delta\text{ECE} = -0.0015$ (better).
- **Random Forest – Sigmoid vs. Uncalibrated:** $\Delta\text{Acc} = 0.0000$, $\Delta\text{AUC} = +0.0002$, $\Delta\text{Brier} = -0.0017$ (better), $\Delta\text{LogLoss} = +0.0044$ (worse), $\Delta\text{ECE} = +0.0070$ (worse).
- **Random Forest – Isotonic vs. Uncalibrated:** $\Delta\text{Acc} = 0.0000$, $\Delta\text{AUC} = -0.0031$, $\Delta\text{Brier} = -0.0015$ (better), $\Delta\text{LogLoss} = +0.0003$, $\Delta\text{ECE} = -0.0091$ (better).

---

## 15. Visualization Analysis

### Reliability Diagrams
![Reliability Diagrams](figures/05_reliability_diagram.png)

In the reliability diagrams, **Logistic Regression – Isotonic Calibrated** (`ECE = 0.0287`) tracks closest to the ideal $y = x$ diagonal, whereas **Logistic Regression – Sigmoid Calibrated** (`ECE = 0.0712`) shifts noticeably above the diagonal in mid-to-high confidence regions (underconfidence). On Random Forest, **Isotonic Calibration** (`ECE = 0.0355`) pulls intermediate probability bins closer to empirical frequencies compared with uncalibrated Random Forest (`ECE = 0.0445`). Because $N_{\text{test}} = 114$, intermediate bins contain between `1` and `10` samples, producing visible bin-level step variation.

### Brier Score and ECE Comparisons
![Brier Score Comparison](figures/06_brier_score_comparison.png)

![ECE Comparison](figures/07_ece_comparison.png)

Both bar charts confirm that **Logistic Regression – Isotonic Calibrated** achieves the lowest Brier Score (`0.0178`) and lowest ECE (`0.0287`), while **Logistic Regression – Sigmoid Calibrated** records the highest ECE (`0.0712`) among all six variants. For Random Forest, both calibration methods improve Brier Score (`0.0323` $\rightarrow$ `0.0306` / `0.0308`), and Isotonic lowers ECE (`0.0445` $\rightarrow$ `0.0355`).

### ROC Curves and Probability Distributions
![ROC Curves](figures/08_roc_curves.png)

![Predicted Probability Distributions](figures/09_probability_distributions.png)

All models exhibit strong ranking discrimination (`ROC-AUC` from `0.9911` to `0.9964`). The probability distribution histograms visually explain why Sigmoid calibration degraded Logistic Regression: raw Logistic Regression already concentrates benign probabilities near `0.0` and malignant probabilities near `1.0`, whereas Sigmoid rescaling pulls several predictions inward toward `0.10–0.85`, creating underconfidence. Conversely, both Sigmoid and Isotonic calibration sharpen Random Forest's inward-spread tree vote probabilities toward `0.0` and `1.0`.

### Sample-Level Probability Comparison
![Sample-Level Probability Comparison](figures/10_sample_probability_comparison.png)

Inspecting individual held-out test records highlights practical differences on borderline cases:
- **Test Index 128 (`Benign = 0`):** Uncalibrated Random Forest assigns `0.4800` (dangerously close to a `0.50` malignant trigger), whereas Sigmoid shifts it to `0.3973` and Isotonic shifts it to `0.3100`; Logistic Regression variants remain lower (`0.0937` uncalibrated, `0.0577` isotonic).
- **Test Index 385 (`Malignant = 1`):** Uncalibrated Logistic Regression predicts `0.8523`, Sigmoid lowers it to `0.6222`, and Isotonic lifts it to `0.9878` (while Random Forest underpredicts this case at `0.1850` uncalibrated / `0.0483` isotonic).

---

## 16. Model Comparison

| Dimension | Best Performing Model | Observed Value | Key Insight |
|---|---|---|---|
| **Classification Accuracy** | Logistic Regression – Isotonic | `0.9737` | Correctly classifies `111/114` test cases (`Recall = 0.9524`) |
| **Ranking Performance (ROC-AUC)** | Logistic Regression – Sigmoid | `0.9964` | Marginal `+0.0003` gain over uncalibrated LR (`0.9960`) |
| **Overall Probability Accuracy (Brier)** | Logistic Regression – Isotonic | `0.0178` | Lowest mean squared probability error |
| **Proper Log-Likelihood (Log Loss)** | Logistic Regression – Isotonic | `0.0762` | Slightly improves on uncalibrated LR (`0.0773`) |
| **Calibration Alignment (ECE)** | Logistic Regression – Isotonic | `0.0287` | Best alignment between predicted risk and empirical rate |

**Answers to Core Analytical Questions:**
1. *Best classification model:* **Logistic Regression – Isotonic Calibrated** (`Accuracy = 0.9737`, `F1 = 0.9639`), closely followed by Logistic Regression – Uncalibrated (`Accuracy = 0.9649`, `F1 = 0.9512`).
2. *Best calibrated model:* **Logistic Regression – Isotonic Calibrated** (`ECE = 0.0287`, `Brier = 0.0178`, `Log Loss = 0.0762`).
3. *Better calibration technique in this experiment:* **Isotonic Regression** outperformed Sigmoid calibration for *both* Logistic Regression (lowering ECE `0.0302` $\rightarrow$ `0.0287` and Brier `0.0213` $\rightarrow$ `0.0178`) and Random Forest (lowering ECE `0.0445` $\rightarrow$ `0.0355` and Brier `0.0323` $\rightarrow$ `0.0308`).
4. *Did calibration always improve Brier Score and ECE?* **No.** Platt Scaling on Logistic Regression worsened both Brier Score (`0.0213` $\rightarrow$ `0.0313`) and ECE (`0.0302` $\rightarrow$ `0.0712`), and Platt Scaling on Random Forest slightly worsened ECE (`0.0445` $\rightarrow$ `0.0515`) and Log Loss (`0.1154` $\rightarrow$ `0.1198`) even while improving Brier Score (`0.0323` $\rightarrow$ `0.0306`).
5. *Did calibration affect ROC-AUC?* Only slightly: Sigmoid yielded tiny increases (`+0.0002` to `+0.0003`) from 5-fold CV ensembling, while Isotonic yielded slight decreases (`-0.0026` to `-0.0031`) due to step-function ties.

---

## 17. Real-World Applications

- **Healthcare Risk Triage (Primary Example):** If a calibrated model predicts a $70\%$ probability of malignancy across a representative patient cohort, approximately $70\%$ of those patients are expected to have malignancy over the long run. Clinicians can define asymmetric action tiers—for example, immediate biopsy for $p \ge 0.20$, short-interval follow-up imaging for $0.05 \le p < 0.20$, and routine monitoring for $p < 0.05$—which is impossible with raw `{0, 1}` labels.
- **Finance & Credit Underwriting:** Lenders require calibrated Probability of Default (PD) estimates to compute expected credit losses and risk-adjusted interest rates.
- **Fraud Detection:** Payment platforms combine calibrated fraud probabilities with transaction values to choose between frictionless approval, step-up authentication, or automatic blocking.
- **Marketing & Churn Retention:** Retention campaigns target users based on calibrated churn probability multiplied by customer lifetime value uplift.

> **Important Clinical Caveat:** A low ECE on a benchmark dataset does **not** make a model clinically reliable. Real clinical deployment requires external multi-hospital validation, subgroup fairness/calibration checks (across age, ethnicity, and imaging hardware), integration of clinical history, and prospective clinical trials. **This model and dataset are strictly for educational demonstration and must not be used for medical diagnosis.**

---

## 18. Limitations

1. **Modest Test Sample Size ($N_{\text{test}} = 114$):** Across 10 uniform probability bins, intermediate bins contain very few test samples (1–4 observations in several Random Forest bins), making ECE sensitive to individual borderline predictions.
2. **Single Stratified Split:** Metrics reflect one `80:20` split (`random_state=42`) rather than repeated nested cross-validation across multiple outer splits.
3. **Uniform Binning Artifacts:** Equal-width 10-bin ECE can become noisy when most predictions cluster near `0.0` and `1.0`.
4. **No External Generalization Testing:** All samples come from a single historical Wisconsin FNA cohort.

---

## 19. Future Improvements

1. Evaluate **repeated nested cross-validation** to quantify variance across splits for Brier Score, Log Loss, and ECE.
2. Compare **quantile (equal-mass) binning** and **Adaptive Calibration Error (ACE)** alongside uniform 10-bin ECE.
3. Benchmark additional classifiers prone to stronger miscalibration (e.g., Linear/RBF SVMs, Gaussian Naive Bayes, Gradient Boosted Trees) and compare **Venn-Abers calibration** or **Temperature Scaling**.
4. Perform **Decision Curve Analysis (DCA)** to quantify net clinical benefit across risk thresholds.

---

## 20. Conclusion

This project delivered a complete, verified end-to-end implementation of a **Calibrated Probability Scoring Model**. By keeping preprocessing and 5-fold calibration strictly isolated from the held-out test set and evaluating proper scoring rules alongside manual ECE and visual reliability diagrams, the study confirmed two foundational lessons of applied probability calibration:
1. Ranking performance (ROC-AUC) and probability reliability (Brier Score, Log Loss, ECE) are distinct dimensions—high AUC does not guarantee calibrated risks.
2. Post-hoc calibration is not uniformly beneficial across all model-calibrator pairings; empirical verification on held-out data is essential to select the genuinely best-calibrated scoring pipeline (**Logistic Regression – Isotonic Calibrated** in this study).

---

## 21. References

1. Platt, J. C. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers, MIT Press.
2. Zadrozny, B., & Elkan, C. (2002). *Transforming Classifier Scores into Accurate Multiclass Probability Estimates*. KDD 2002.
3. Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. ICML 2005.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017.
5. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). *Nuclear Feature Extraction for Breast Tumor Diagnosis*. IS&T/SPIE International Symposium on Electronic Imaging.
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
