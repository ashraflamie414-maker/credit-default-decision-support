# Credit Default Decision Support

An end-to-end, explainable, human-in-the-loop Machine Learning system for estimating application-time credit default risk on the [Home Credit Default Risk](https://www.google.com/search?q=https%3A%2F%2Fwww.kaggle.com%2Fc%2Fhome-credit-default-risk) dataset (`307,511` loan applications).

**Live Application:** [https://credit-default-decision-support.streamlit.app](https://www.google.com/search?q=https%3A%2F%2Fcredit-default-decision-support.streamlit.app)

> **Decision-Support Governance Notice:** This system estimates calibrated application-time default probability and provides individual SHAP reason codes to assist human underwriting review. It is **not** an automated lending approval or rejection engine. Reviewers must evaluate reason codes alongside full applicant documentation and institutional lending policy before any credit decision.

## Key Results at a Glance

| Metric / Audit Dimension | Untouched Holdout Test (`n = 61,503`) | Notes | 
| ----- | ----- | ----- | 
| **Selected Model** | `LightGBM (Tuned)` | Outperformed tuned Random Forest and Logistic Regression in 5-Fold Stratified CV | 
| **Test ROC-AUC** | `0.7701` | Consistent ranking power (`0.7649` 5-Fold CV) | 
| **Test PR-AUC** | `0.2597` | `3.2x` lift over the `8.07%` default base rate | 
| **Brier Score / Calibration ECE** | `0.06699` / `0.00091` | Raw LightGBM outperformed OOF-fitted Platt (`0.0014`) and Isotonic (`0.0026`) | 
| **OOF Max-F1 Threshold (`0.160`)** | Recall `41.31%` · Precision `26.02%` · F1 `0.3193` | Flags `12.82%` of applications for enhanced review | 
| **OOF High-Recall Threshold (`0.085`)** | Recall `67.09%` · Precision `17.73%` · F1 `0.2805` | Flags `30.55%` of applications for enhanced review | 
| **Top Global SHAP Driver** | `EXT_SOURCE_MEAN` (`0.4594` mean abs SHAP) | Followed by `CREDIT_TERM` (`0.1513`) and `EXT_SOURCE_3` (`0.1175`) | 

## Project Architecture & Pipeline Stages

The project is organized into three reproducible notebooks and a production-ready bilingual Streamlit application:

1. **Data Understanding, Cleaning & EDA (`notebooks/01_credit_default_ml.ipynb`)**

   * Audited `307,511` rows × `122` raw columns (`65` float64, `41` int64, `16` categorical; `0` duplicates; `0` constant columns; `67/122` columns containing missing values).

   * Quantified severe class imbalance: `282,686` repaid (`91.93%`) vs. `24,825` default (`8.07%`, ratio `11.39 : 1`).

   * Cleaned domain anomalies: dropped identifier `SK_ID_CURR`, resolved the `DAYS_EMPLOYED == 365243` sentinel (`55,374` rows, `18.01%`, default rate `5.40%` vs. `8.66%` non-anomalous) into `NaN` plus an explicit `DAYS_EMPLOYED_ANOM` indicator, normalized sentinel categories (`CODE_GENDER == 'XNA'`, `NAME_FAMILY_STATUS == 'Unknown'`) to `NaN`, and converted negative day offsets into `5` positive `*_YEARS` features (`df_clean`: `307,511 × 127`).

   * Documented structural risks: single-row extreme income outlier (`AMT_INCOME_TOTAL = 117,000,000`, `p99 = 472,500`), `94` collinear feature pairs (`|r| >= 0.85`), severe multicollinearity (`VIF`: `AMT_GOODS_PRICE = 37.49`, `AMT_CREDIT = 37.02`), and rare categories (`< 0.5%`) in `6/16` categorical features.

2. **Leakage-Free Preprocessing, Feature Engineering & Modeling (`notebooks/02_preprocessing_and_modeling.ipynb`)**

   * Created a stratified 80/20 split before any fitting: `246,008` training rows (`8.0729%` default) and `61,503` untouched holdout test rows (`8.0728%` default).

   * Dropped `5` redundant raw `DAYS_*` columns and engineered `9` underwriting domain features (`130` total features: `114` numeric + `16` categorical), wrapped inside a leak-free `ColumnTransformer` + `Pipeline`.

   * **Feature Engineering Ablation (3-Fold Stratified CV, LightGBM):** Adding the `9` domain features improved ROC-AUC from `0.7525` to **`0.7582`** (`+0.0056`) and PR-AUC from `0.2330` to **`0.2396`** (`+0.0066`), with `8` of `9` engineered features ranking in the top 20 importances (`#1 CREDIT_TERM`).

   * **Class Imbalance Strategy:** Evaluated `class_weight="balanced"` (lifted Recall@0.50 from `0.0208` to `0.6669`), but retained unweighted tuned LightGBM to preserve native probability calibration and achieve target recall via OOF threshold selection.

3. **Holdout Evaluation, Calibration, Fairness Audit & SHAP (`notebooks/03_evaluation_fairness_and_xai.ipynb`)**

   * Performed one-time evaluation on the untouched `61,503`-row holdout set, audited probability reliability (Raw LightGBM vs. OOF-fitted Platt and Isotonic calibration), analyzed False Negatives and False Positives across confusion quadrants, audited subgroup disparities across `CODE_GENDER`, `AGE_GROUP`, and `NAME_EDUCATION_TYPE`, and exported global/local SHAP explanations and deployment artifacts.

4. **Interactive Decision-Support Application (`app.py`)**

   * Enterprise financial dashboard built with Streamlit featuring a Deep Navy / Teal visual hierarchy, full **English / Arabic (RTL)** interface switching, interactive threshold controls with OOF presets, live applicant profile editing, local SHAP reason-code decomposition (with explicit log-odds documentation), and an integrated Model Card & Fairness Audit view.

## Model Comparison (5-Fold Stratified CV)

| Model | Default CV ROC-AUC | Tuned CV ROC-AUC | Tuned CV PR-AUC | Train–Val Gap (Tuned) | Selection Outcome | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **LightGBM** | `0.7613` | **`0.7649`** | **`0.2492`** | `0.0811` | **Selected** (highest discrimination & native calibration) | 
| **Random Forest** | `0.7186` | `0.7491` | `0.2306` | `0.0922` | Tuning cut overfitting gap by 67% (`0.2814 -> 0.0922`) | 
| **Logistic Regression** | `0.7485` | `0.7485` | `0.2279` | `0.0021` | Strong linear baseline; lowest variance | 

Key tuned LightGBM hyperparameters: `n_estimators=350`, `learning_rate=0.05`, `num_leaves=63`, `max_depth=7`, `min_child_samples=30`, `subsample=0.9`, `reg_alpha=0.5`, `reg_lambda=10.0`.

## Operating Threshold Trade-Offs (Untouched Holdout Test)

All thresholds were selected strictly on training Out-of-Fold (OOF) predictions and evaluated once on the `61,503`-row holdout test set:

| Operating Point | Threshold | Accuracy | Precision | Recall (TPR) | F1-Score | FPR | Flag Rate | TP | FP | FN | TN | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Default** | `0.500` | `0.9196` | `0.5446` | `0.0234` | `0.0448` | `0.0017` | `0.35%` | `116` | `97` | `4,849` | `56,441` | 
| **OOF Max-F1** | `0.160` | `0.8578` | `0.2602` | `0.4131` | `0.3193` | `0.1032` | `12.82%` | `2,051` | `5,832` | `2,914` | `50,706` | 
| **OOF High-Recall** | `0.085` | `0.7221` | `0.1773` | `0.6709` | `0.2805` | `0.2734` | `30.55%` | `3,331` | `15,456` | `1,634` | `41,082` | 

At the default `0.500` cutoff, the model misses `4,849` of `4,965` actual defaults (`Recall = 2.34%`) despite `91.96%` accuracy. Lowering the review cutoff to `0.160` or `0.085` shifts the model into an actionable risk-triage tool aligned with underwriting review capacity.

## Explainability & Subgroup Fairness Audit

### Top 5 Global SHAP Drivers

| Rank | Feature | Mean Abs SHAP (Log-Odds) | Domain Interpretation | 
| ----- | ----- | ----- | ----- | 
| 1 | `EXT_SOURCE_MEAN` | `0.4594` | Composite external credit bureau score (strongest protective signal) | 
| 2 | `CREDIT_TERM` | `0.1513` | Engineered `AMT_ANNUITY / AMT_CREDIT` repayment schedule intensity | 
| 3 | `EXT_SOURCE_3` | `0.1175` | Individual bureau score capturing historical repayment reliability | 
| 4 | `CREDIT_TO_GOODS_RATIO` | `0.1168` | Engineered `AMT_CREDIT / AMT_GOODS_PRICE` financing leverage | 
| 5 | `CODE_GENDER_F` | `0.0872` | Protected attribute signal requiring strict fairness monitoring | 

### Subgroup Disparity Summary (at `0.160` Review Cutoff)

| Attribute | Subgroups Evaluated | ROC-AUC Range | TPR (Recall) Gap | FPR Gap | Review Flag Rate Gap | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`CODE_GENDER`** | Female (`n=40,561`) vs. Male (`n=20,940`) | `0.7629 – 0.7705` | `0.1665` | `0.0746` | `9.24%` (`9.67%` vs. `18.91%`) | 
| **`AGE_GROUP`** | `18–25` through `65+` | `0.7317 – 0.7730` | `0.5738` | `0.2196` | `26.18%` (`26.97%` vs. `0.79%`) | 
| **`NAME_EDUCATION_TYPE`** | Higher ed through Lower secondary (`n >= 100`) | `0.7514 – 0.7651` | — | — | `12.11%` (`5.46%` vs. `17.57%`) | 

While ranking performance (`ROC-AUC`) remains relatively stable across groups, a single global threshold yields higher review flag rates and false positive rates for Male applicants and younger age cohorts. Because no single metric can conclusively certify fairness or prove bias, these findings mandate human-in-the-loop underwriting review and periodic subgroup calibration audits.

## Repository Structure

```
credit-default-decision-support/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── best_model_pipeline.joblib
│   ├── demo_samples.joblib
│   ├── eval_summary.joblib
│   └── feature_schema.json
├── notebooks/
│   ├── 01_credit_default_ml.ipynb
│   ├── 02_preprocessing_and_modeling.ipynb
│   └── 03_evaluation_fairness_and_xai.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md

```

## Quickstart

### 1. Run the Streamlit Decision-Support App Locally

The repository includes the lightweight deployment artifacts under `artifacts/`, so the web application can be launched immediately without downloading the raw Kaggle dataset:

```
git clone https://github.com/ashraflamie414-maker/credit-default-decision-support.git
cd credit-default-decision-support
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

```

On macOS or Linux, activate the virtual environment with `source .venv/bin/activate`.

### 2. Reproduce the Full Training & Evaluation Pipeline

To re-run all three notebooks from raw data:

1. Download `application_train.csv` from the [Home Credit Default Risk](https://www.google.com/search?q=https%3A%2F%2Fwww.kaggle.com%2Fc%2Fhome-credit-default-risk) competition on Kaggle.

2. Place the file at `data/raw/application_train.csv`.

3. Execute the notebooks in sequential order:

   * `notebooks/01_credit_default_ml.ipynb`

   * `notebooks/02_preprocessing_and_modeling.ipynb`

   * `notebooks/03_evaluation_fairness_and_xai.ipynb`

Large raw datasets (`data/raw/*.csv`) and intermediate training dumps (`artifacts/df_clean.joblib`, `artifacts/split_data.joblib`) are excluded via `.gitignore` to keep the repository lightweight and within GitHub's file-size limits.

## Limitations & Responsible Use

* **Application-Time Scope Only:** Predictions rely strictly on information available at loan application time and cannot foresee post-origination macroeconomic or personal income shocks (reflected in False Negatives with strong application-time profiles, median `EXT_SOURCE_MEAN = 0.478`).

* **Missing Macroeconomic Timestamps:** The dataset lacks origination calendar dates, preventing temporal out-of-time validation or macroeconomic stress testing.

* **External Bureau Dependency:** Thin-file applicants missing one or more `EXT_SOURCE_*` scores exhibit higher prediction uncertainty and should receive careful manual documentation review.

* **Protected Attribute Governance:** `CODE_GENDER` and `AGE_YEARS` carry measurable predictive signal in historical data; deployment in regulated jurisdictions requires legal compliance review and fairness-constrained policy oversight.

## Project Team & Academic Supervision

* **Institution:** Egyptian Chinese University (ECU)

* **Course Instructor:** Dr. Noha

* **Teaching Assistant:** Eng. Alaa Taha

| Name | Role | 
| ----- | ----- | 
| **Ashraf Khalil Lamie** | Team Leader | 
| **Armya Abdelshahed** | Team Member | 
| **Ghazi Shaat** | Team Member | 
| **Amir Baha** | Team Member | 
| **Ahmed Ayman Ismail** | Team Member | 
