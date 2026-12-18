# Telecom Customer Churn Prediction

## 1. Project Overview

An end-to-end machine learning project focused on predicting customer churn in the telecommunications industry, identifying potential churn drivers, and investigating the underlying reasons for customer attrition.

The project implements two classification tasks:

- **Binary Classification:** Predict whether an existing customer is likely to churn.
- **Multiclass Classification:** Predict the potential churn category among customers who have churned.

The project covers the complete machine learning lifecycle, from data acquisition and exploratory data analysis to model development, hyperparameter optimization, evaluation, interpretability, and business recommendations.

The eight research notebooks are retained alongside an eleven-module Python source package, a prediction API and CLI, and 21 verification scripts. The source package separates configuration, data preparation, training, evaluation and inference.

## 2. Business Problem

Customer churn represents a significant challenge for telecommunications companies, affecting revenue, customer lifetime value, and long-term business sustainability.

The objectives of this project are to:

- Identify customers at risk of churn.
- Investigate factors associated with customer attrition.
- Evaluate different machine learning algorithms.
- Explore the feasibility of predicting customer churn categories.
- Support data-driven customer retention strategies.

## 3. Dataset Description

The project uses the IBM Telco Customer Churn sample dataset, consisting of five interconnected Excel files.

| Dataset | Description |
|---|---|
| Demographics | Customer demographic and household information |
| Location | Customer geographical information |
| Population | Population information associated with customer locations |
| Services | Subscriptions, service usage, contracts, and billing information |
| Status | Customer status, churn labels, categories, and reasons |

### Dataset Summary

| Attribute | Value |
|---|---:|
| Total customer records | 7,043 |
| Master dataset columns | 53 |
| Selected model features | 29 |
| Numerical features | 7 |
| Categorical features | 22 |
| Binary classification records | 6,589 |
| Multiclass classification records | 1,869 |

### Binary Target Distribution

Newly joined customers were excluded from binary model development to focus on existing customers.

| Customer Status | Records |
|---|---:|
| Stayed | 4,720 |
| Churned | 1,869 |
| Total | 6,589 |

### Multiclass Target Distribution

The multiclass classification task focuses exclusively on customers who have churned.

| Churn Category | Records |
|---|---:|
| Competitor | 841 |
| Attitude | 314 |
| Dissatisfaction | 303 |
| Price | 211 |
| Other | 200 |
| Total | 1,869 |

The dataset exhibits class imbalance in both classification tasks, particularly in the multiclass problem.

## 4. Project Structure

```text
Telecom-Customer-Churn-Prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── model_splits/
│
├── docs/
│
├── models/
│
├── notebooks/
│   ├── 01_dataset_verification.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_binary_classification.ipynb
│   ├── 05_multiclass_classification.ipynb
│   ├── 06_model_comparison.ipynb
│   ├── 07_model_optimization.ipynb
│   └── 08_final_evaluation.ipynb
│
├── results/
│   ├── binary_model_comparison.csv
│   ├── multiclass_model_comparison.csv
│   ├── binary_xgboost_optimization.csv
│   ├── binary_random_forest_optimization.csv
│   ├── multiclass_random_forest_optimization.csv
│   ├── multiclass_xgboost_optimization.csv
│   ├── optimization_summary.csv
│   ├── eda/
│   │   └── figures/
│   ├── predictions/ (local, ignored)
│   └── final_evaluation/
│       └── figures/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_ingestion.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── binary_classification.py
│   ├── multiclass_classification.py
│   ├── model_comparison.py
│   ├── model_optimization.py
│   ├── evaluation.py
│   └── prediction.py
│
├── scripts/
│   ├── verify_binary_classification.py
│   ├── verify_binary_exports.py
│   ├── verify_data_ingestion.py
│   ├── verify_evaluation.py
│   ├── verify_evaluation_exports.py
│   ├── verify_feature_importance.py
│   ├── verify_models.py
│   ├── verify_model_comparison.py
│   ├── verify_model_comparison_exports.py
│   ├── verify_model_optimization.py
│   ├── verify_model_optimization_exports.py
│   ├── verify_multiclass_classification.py
│   ├── verify_multiclass_exports.py
│   ├── verify_performance.py
│   ├── verify_prediction.py
│   ├── verify_prediction_exports.py
│   ├── verify_prediction_validation.py
│   ├── verify_preprocessing.py
│   ├── verify_smotenc.py
│   ├── verify_source_integration.py
│   └── verify_source_portability.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

The structure includes locally generated directories; empty directories may not exist in a fresh clone. Customer-level prediction exports, virtual environments and Python caches are also ignored. Raw datasets, processed datasets, reserved test sets, and serialized model artifacts are excluded from the current tracked repository and are generated through notebook execution.

## 5. Machine Learning Workflow

```mermaid
flowchart TD
    A[Data Acquisition] --> B[Dataset Verification and Integration]
    B --> C[Exploratory Data Analysis]
    C --> D[Data Preprocessing]
    D --> E[Binary Classification]
    D --> F[Multiclass Classification]
    E --> G[Model Comparison]
    F --> G
    G --> H[Hyperparameter Optimization]
    H --> I[Final Model Evaluation]
    I --> J[Permutation Feature Importance]
    J --> K[Business Recommendations]
```

### Notebook Workflow

| Notebook | Purpose |
|---|---|
| 01 - Dataset Verification | Data acquisition, inspection, integration, and validation |
| 02 - Exploratory Data Analysis | Statistical analysis, visualization, and customer behavior exploration |
| 03 - Data Preprocessing | Feature selection, target preparation, data splitting, and preprocessing |
| 04 - Binary Classification | Binary model training and performance evaluation |
| 05 - Multiclass Classification | Churn category prediction and imbalance handling |
| 06 - Model Comparison | Comparative evaluation of candidate models |
| 07 - Model Optimization | Hyperparameter tuning and model serialization |
| 08 - Final Evaluation | Reserved test-set evaluation, feature importance, and conclusions |

### Source package architecture

| Module | Responsibility |
|---|---|
| `__init__.py` | Package initialization |
| `config.py` | Project-relative paths, random seeds and class mappings |
| `data_ingestion.py` | Download, validate and merge source tables |
| `eda.py` | Statistical analysis and visualization |
| `preprocessing.py` | Shared feature schema, target preparation and preprocessing |
| `binary_classification.py` | Binary baseline and candidate model training |
| `multiclass_classification.py` | Multiclass experiments with weighting and SMOTENC |
| `model_comparison.py` | Rank and compare recorded experiments |
| `model_optimization.py` | Reserved splits and randomized hyperparameter search |
| `evaluation.py` | Evaluate fitted models and optionally export metrics and importance |
| `prediction.py` | Validated single-customer and batch inference |

Configuration and preprocessing are shared across the training and inference modules. Evaluation and prediction consume fitted pipelines rather than fitting transformations again.

## 6. Exploratory Data Analysis

Exploratory data analysis was conducted to investigate customer characteristics, service subscriptions, billing behavior, contract types, customer tenure, and churn distributions.

The analysis included:

- Dataset structure and missing-value inspection.
- Numerical and categorical feature distributions.
- Customer churn distribution.
- Customer demographics and subscription characteristics.
- Contract and payment behavior.
- Customer tenure and monthly charges.
- Churn category distribution.
- Class imbalance assessment.

The analysis supported subsequent feature selection and model development.

### Exported EDA figures

- [Churn Distribution](results/eda/figures/churn_distribution.png)
- [Churn By Contract](results/eda/figures/churn_by_contract.png)
- [Churn By Internet Type](results/eda/figures/churn_by_internet_type.png)
- [Churn By Payment Method](results/eda/figures/churn_by_payment_method.png)
- [Tenure By Churn](results/eda/figures/tenure_by_churn.png)
- [Monthly Charge By Churn](results/eda/figures/monthly_charge_by_churn.png)
- [Age By Churn](results/eda/figures/age_by_churn.png)
- [Churn Category Distribution](results/eda/figures/churn_category_distribution.png)
- [Customer Status Distribution](results/eda/figures/customer_status_distribution.png)
- [Numerical Correlation Matrix](results/eda/figures/numerical_correlation_matrix.png)

## 7. Data Preprocessing

The preprocessing stage was designed to prepare consistent model inputs while reducing target leakage.

The main preprocessing operations included:

- Integration of the five source datasets.
- Removal of customer identifiers and unnecessary constant features.
- Exclusion of target-derived and potentially leakage-prone variables.
- Selection of 29 input features.
- Numerical and categorical missing-value imputation.
- Categorical feature encoding.
- Numerical feature scaling where appropriate.
- Stratified training and testing splits.
- Class weighting and oversampling experiments.
- Pipeline-based preprocessing and classification.

Preprocessing transformations were incorporated into model pipelines to maintain consistency between training and prediction.

SMOTENC was applied within the relevant training pipelines rather than to the reserved test sets.

## 8. Machine Learning Models

Four classification algorithms were investigated.

| Algorithm | Description |
|---|---|
| Logistic Regression | Interpretable linear classification baseline |
| Support Vector Machine | Margin-based classification algorithm |
| Random Forest | Ensemble of decision trees using bagging |
| XGBoost | Gradient-boosted decision tree ensemble |

The models were compared using evaluation metrics appropriate to each classification task.

### Binary Classification Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Balanced Accuracy

### Multiclass Classification Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Balanced Accuracy

Macro F1-score was emphasized for multiclass model selection because it assigns equal importance to each churn category regardless of class frequency.

### Source implementation notes

The modular SVM implementation places calibration around the complete preprocessing and classification pipeline, including resampling within calibration training folds for SMOTENC. This corrects the original internal calibration-fold contamination risk. Historical notebook results are retained rather than silently overwritten.

Binary baseline reproduction matched 28/28 recorded metrics within an absolute tolerance of 0.0001. Multiclass reproduction matched 66/72 metrics; six differences in the SMOTENC SVM experiment were reviewed as expected consequences of the corrected architecture. Its macro F1 changed from 0.227190 to 0.123985. These are not new optimized model results. Historical comparison CSVs remain the default inputs to the comparison module. The original SMOTENC numerical scaling order is retained for comparability; scaling after neighbor selection can affect distance-based sampling.

## 9. Hyperparameter Optimization

Random Forest and XGBoost were selected for further hyperparameter optimization.

RandomizedSearchCV with five-fold cross-validation was used to investigate different hyperparameter configurations.

### Optimization Results

| Classification Task | Model | Best Cross-Validation Score |
|---|---|---:|
| Binary | XGBoost | 0.7738 |
| Binary | Random Forest | 0.7648 |
| Multiclass | XGBoost + SMOTENC | 0.2617 |
| Multiclass | Random Forest + SMOTENC | 0.2365 |

Binary models were optimized using F1-score, while multiclass models were optimized using Macro F1-score.

XGBoost achieved the highest cross-validation score for both classification tasks.

## 10. Final Model Evaluation

Optimized models were evaluated on separately reserved test splits that were not used during hyperparameter optimization.

The binary test set contained 1,318 customers, while the multiclass test set contained 374 customers.

### 10.1 Binary Classification Results

| Metric | XGBoost | Random Forest |
|---|---:|---:|
| Accuracy | **0.8839** | 0.8672 |
| Precision | **0.8421** | 0.7584 |
| Recall | 0.7273 | **0.7807** |
| F1-score | **0.7805** | 0.7694 |
| ROC-AUC | **0.9412** | 0.9344 |
| Average Precision | **0.8854** | 0.8745 |
| Balanced Accuracy | 0.8366 | **0.8411** |

**Preferred binary model: XGBoost**

XGBoost achieved the strongest F1-score, ROC-AUC, precision, and overall accuracy.

Random Forest achieved higher recall, making it a potential alternative when identifying more at-risk customers is prioritized over minimizing false-positive alerts.

### ROC Curve Comparison

![Binary ROC Curves](results/final_evaluation/figures/binary_roc_curves.png)

### Precision-Recall Curve Comparison

![Binary Precision Recall Curves](results/final_evaluation/figures/binary_precision_recall_curves.png)

### XGBoost Confusion Matrix

![XGBoost Binary Confusion Matrix](results/final_evaluation/figures/binary_xgboost_confusion_matrix.png)

### Random Forest Confusion Matrix

![Random Forest Binary Confusion Matrix](results/final_evaluation/figures/binary_random_forest_confusion_matrix.png)

### 10.2 Multiclass Classification Results

| Metric | Random Forest + SMOTENC | XGBoost + SMOTENC |
|---|---:|---:|
| Accuracy | **0.3342** | 0.3075 |
| Macro Precision | **0.2463** | 0.2118 |
| Macro Recall | **0.2463** | 0.2150 |
| Macro F1-score | **0.2440** | 0.2124 |
| Weighted F1-score | **0.3241** | 0.2966 |
| Balanced Accuracy | **0.2463** | 0.2150 |

Random Forest achieved the strongest observed performance on the reserved multiclass test set, although XGBoost achieved the higher cross-validation score during optimization.

Both models achieved accuracy below the majority-class baseline of approximately 44.92%.

The results suggest that the available customer features provide limited predictive information for distinguishing between specific churn categories.

Neither multiclass model is recommended for production deployment.

### Multiclass Random Forest Confusion Matrix

![Multiclass Random Forest](results/final_evaluation/figures/multiclass_random_forest_confusion_matrix.png)

### Multiclass XGBoost Confusion Matrix

![Multiclass XGBoost](results/final_evaluation/figures/multiclass_xgboost_confusion_matrix.png)

## 11. Model Interpretability

Permutation feature importance was used to investigate the relative predictive importance of customer characteristics in the optimized binary classification models.

The analysis identified several influential features, including:

| Feature | Business Relevance |
|---|---|
| Contract | Customer commitment and subscription arrangements |
| Tenure in Months | Duration of the customer relationship |
| Number of Referrals | Customer engagement and referral behavior |
| Monthly Charge | Subscription cost and billing characteristics |
| Number of Dependents | Household characteristics |

Contract, customer tenure, and number of referrals were among the three most important features in both optimized binary models.

### Comparative Feature Importance

![Comparative Feature Importance](results/final_evaluation/figures/comparative_feature_importance.png)

Permutation importance measures predictive contribution rather than causal relationships. Results may also be affected by correlated features.

## 12. Business Recommendations

Based on the observed predictive patterns, telecommunications companies could investigate the following customer retention strategies:

| Area | Potential Strategy |
|---|---|
| Customer retention | Prioritize customers with elevated predicted churn risk |
| Contract management | Evaluate flexible contract renewal and loyalty incentives |
| Customer tenure | Develop targeted onboarding and early-stage retention programs |
| Pricing | Investigate personalized pricing and subscription alternatives |
| Customer engagement | Explore referral programs and loyalty initiatives |
| Customer experience | Collect additional service quality and customer support information |

These recommendations represent hypotheses for business investigation and should be validated through controlled experiments before implementation.

## 13. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| SciPy | Statistical computing and optimization distributions |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing, machine learning, and evaluation |
| Imbalanced-learn | Class imbalance handling |
| XGBoost | Gradient boosting classification |
| Joblib | Model serialization |
| OpenPyXL | Excel dataset processing |
| Requests | Dataset acquisition |
| Jupyter Notebook | Interactive development environment |
| Pillow | Exported image integrity checks |
| Git and GitHub | Version control and collaboration |

## 14. Installation and Setup

### Prerequisites

- Python 3.14.6 (reference development environment)
- Git
- Internet access for dataset acquisition and dependency installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/zeinamagdyelmassry-byte/Telecom-Customer-Churn-Prediction.git
cd Telecom-Customer-Churn-Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```cmd
.venv\Scripts\activate
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Launch Jupyter Notebook

```bash
python -m notebook
```

Launch Jupyter from the project root directory. The notebook path configuration supports execution from the project root or the notebooks directory.

The requirements file contains 14 pinned project dependencies. The original 13 were installed in a separate Python 3.14.6 virtual environment on Windows; Pillow was subsequently explicitly pinned at its already installed version (13.0.0). All 14 installed versions and dependency consistency were verified. This environment was created on the same computer with Anaconda active underneath; it is not an independent cross-platform test.

### Reproducibility Verification

After executing all notebooks and generating the trained model artifacts, run the following commands from the project root:

```bash
python scripts/verify_models.py
python scripts/verify_performance.py
```

- `verify_models.py`: Verifies model deserialization, preprocessing pipeline compatibility, and prediction generation.
- `verify_performance.py`: Recalculates binary and multiclass evaluation metrics using the reserved test datasets.

Both scripts operate on existing trained models without retraining or modifying saved evaluation results.

## 15. Running the Project

Execute the notebooks in the following order:

1. `01_dataset_verification.ipynb`

2. `02_exploratory_data_analysis.ipynb`

3. `03_data_preprocessing.ipynb`

4. `04_binary_classification.ipynb`

5. `05_multiclass_classification.ipynb`

6. `06_model_comparison.ipynb`

7. `07_model_optimization.ipynb`

8. `08_final_evaluation.ipynb`

Notebook 01 attempts to acquire the original Excel datasets from IBM's public data repository and generates the processed master dataset.

Notebook 07 performs hyperparameter optimization, generates reserved test datasets, and saves the optimized model artifacts.

Notebook 08 loads the optimized models and reserved test datasets to generate final evaluation results and visualizations.

Hyperparameter optimization may require significant execution time depending on available computational resources.

### Alternative workflow: Python source modules

Run commands from the repository root after installing dependencies. The notebooks remain the reference research workflow.

```bash
python -m src.data_ingestion --save
python -m src.eda
python -m src.preprocessing
python -m src.binary_classification
python -m src.multiclass_classification
python -m src.model_comparison
python -m src.model_optimization
python -m src.evaluation
```

Ingestion may download missing raw files; `--save` writes the master dataset and refuses an existing output by default. The classification modules train candidate models without exporting results by default. Model comparison reads existing comparison CSVs. Optimization defaults to validation only, and evaluation requires existing optimized models and reserved splits.

To generate optimized artifacts in a fresh local workspace:

```bash
python -m src.model_optimization --smoke-test --n-jobs 1
python -m src.model_optimization --run-search --save-models --save-splits --n-jobs 1
python -m src.evaluation --feature-importance --n-jobs 1
```

The smoke test uses a reduced search and must not replace historical optimized artifacts. The full search involves 600 cross-validation fits plus four refits. Add `--save-results` to the full search only when intending to export optimization results; the repository already includes historical results. Use `--help` for available options. Existing outputs are protected by default in training, optimization, evaluation and prediction exports. EDA figure exports can overwrite same-name figures. Do not use `--overwrite` unless deliberately replacing reviewed outputs.

### Customer prediction API

Input must contain the 29 raw model features, with no target or customer identifier columns. Fitted pipelines perform their own preprocessing.

```python
import pandas as pd
from src.preprocessing import FEATURE_COLUMNS
from src.prediction import predict_customer, predict_customers

customers = pd.read_csv("customer_input.csv")
# customer_input.csv must contain exactly the required features.
batch = predict_customers(customers)
single = predict_customer(customers.iloc[0].to_dict())
print(batch.head())
print(single)
```

Use `FEATURE_COLUMNS` to inspect the required schema. Missing values are handled by the fitted pipelines; unknown categorical values are accepted. Invalid numerical types, negative values and invalid column sets are rejected. Domain and cross-feature consistency checks are not exhaustive.

### Batch prediction CLI

```bash
python -m src.prediction --input customer_input.csv
python -m src.prediction --input customer_input.csv --save-csv
python -m src.prediction --input customer_input.csv --include-multiclass
python -m src.prediction --input customer_input.csv --binary-model binary_random_forest --include-multiclass --multiclass-model multiclass_xgboost
```

The default binary model is XGBoost. Optional multiclass inference defaults to Random Forest and is performed only for customers predicted to churn. The seven output columns are Churn Prediction, Churn Probability, Binary Model, Churn Category Prediction, Category Probability, Multiclass Model and Category Status.

The default export is `results/predictions/customer_predictions.csv`, excluded from Git. Use `--output` with `--save-csv` for a custom path; existing outputs require explicit `--overwrite`. Exports preserve row order but do not include customer IDs. Category probabilities are conditional model estimates, not joint churn probabilities. The combined workflow is experimental and has not been validated end-to-end for predictive accuracy. Probabilities are not independently calibrated.

## 16. Model Artifacts

The optimization notebook generates the following serialized model files locally:

```text
models/
├── binary_xgboost_optimized.pkl
├── binary_random_forest_optimized.pkl
├── multiclass_random_forest_optimized.pkl
└── multiclass_xgboost_optimized.pkl
```

These files are excluded from the current tracked repository and can be regenerated by executing the optimization notebook.

Serialized models should only be loaded from trusted sources and within compatible Python and package environments.

### Model Portability and Evaluation Reproducibility

The project was tested in a newly created isolated Python environment to verify dependency compatibility and model portability.

| Verification | Result |
|---|---|
| Clean dependency installation | Passed |
| Dependency consistency check | Passed |
| Project library imports | 13/13 passed |
| Optimized model deserialization | 4/4 passed |
| Model prediction generation | 4/4 passed |
| Evaluation metric reproduction | 26/26 matched to four decimal places |

All four optimized models successfully generated predictions using the reserved test datasets. The reproduced evaluation metrics matched the original reported results to four decimal places.

These checks establish inference and evaluation reproducibility within a separate Python environment on the same Windows computer. Full training reproducibility from raw data and independent cross-platform validation remain future verification objectives.

### Source package verification

| Check | Observed result |
|---|---|
| Source imports | 11/11 |
| Required artifact paths | 7/7 |
| Reserved split reconstruction | 2/2 |
| Model schema and class compatibility | 4/4 |
| Evaluation/prediction label equivalence | 3,384/3,384 |
| Binary probability equivalence | 2,636/2,636 |
| Protected artifacts unchanged in integration test | 28/28 |
| Python files audited | 32 |
| Pinned dependency versions | 14/14 |
| Unpinned static external imports | 0 |
| Matching hardcoded path literals | 0 |
| CLI help interfaces | 8/8 |

Run the read-only integration and portability checks from the project root:

```bash
python scripts/verify_source_integration.py
python scripts/verify_source_portability.py
python -m pip check
```

Additional scripts in `scripts/` cover ingestion, preprocessing, classification, SMOTENC, model comparison, optimization smoke tests, evaluation, feature importance, prediction validation and temporary exports. Some verification scripts train candidate models; consult their code before execution. Export tests use temporary locations to protect historical artifacts. These tests demonstrate software compatibility and reproduction of existing outputs, not independent predictive validation.

## 17. Project Limitations

The following limitations should be considered when interpreting the results:

- The project relies on a single sample telecommunications dataset.
- The models have not been validated on independent real-world telecommunications data.
- The available dataset does not provide sufficient temporal information for chronological validation.
- Class imbalance affects model development and evaluation.
- The multiclass models demonstrate limited predictive performance.
- Customer complaint history, network quality measurements, and detailed customer support interactions are not available.
- Earlier exploratory model comparisons reused test data, introducing potential model-selection bias.
- The reserved final test splits were created after earlier exploratory comparisons and are therefore not completely independent of project-wide modeling decisions.
- The observed multiclass test winner was identified after examining test results, so its reported performance should not be treated as an unbiased estimate for a preselected model.
- Permutation feature importance does not establish causality.
- Independent probability calibration, business cost optimization, fairness assessment, and production monitoring remain outside the current implementation.
- The optional two-stage inference workflow has not been validated end-to-end for predictive accuracy.
- Static import and path audits cannot detect every dynamic dependency or path. Full modular hyperparameter search and cross-platform execution remain unverified.
- Inference and evaluation reproducibility have been verified in an isolated Python environment on the same computer. Full end-to-end training reproducibility and independent cross-platform validation remain unverified.

## 18. Future Improvements

Potential extensions include:

- Acquisition of larger and more representative telecommunications datasets.
- Integration of customer support and complaint history.
- Integration of network performance and service quality metrics.
- Temporal and external model validation.
- Cost-sensitive classification.
- Probability calibration.
- Decision threshold optimization using validation data.
- Customer segmentation and personalized retention strategies.
- Model fairness and bias assessment.
- Development of an interactive prediction interface.
- Deployment through a machine learning API.
- Automated model monitoring and retraining.

## 19. Conclusion

This project demonstrates an end-to-end machine learning approach to telecommunications customer churn prediction.

The optimized XGBoost binary classification model achieved an accuracy of 88.39%, an F1-score of 0.7805, and a ROC-AUC of 0.9412 on the reserved test set.

These results demonstrate promising predictive performance within the available dataset, subject to the documented methodological limitations.

Multiclass churn category prediction remains a more challenging problem, with both evaluated models demonstrating limited generalization performance.

The modular Python package and verified inference interface provide a foundation for further research into customer retention analytics, predictive modeling, and machine learning deployment.

## 20. Data Source and Acknowledgments

The dataset originates from IBM's Telco Customer Churn sample data.

IBM public data repository:

https://public.dhe.ibm.com/software/data/sw-library/cognos/mobile/C11/data/

Dataset acquisition is implemented in the dataset verification notebook and the source ingestion module.

Dataset redistribution permissions have not been independently verified. The datasets are excluded from the current tracked repository, although previously committed copies may remain in Git history.

This project was developed for educational and machine learning research purposes as part of the NTI Machine Learning Course.
