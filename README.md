\# Telecom Customer Churn Prediction



\## 1. Project Overview



An end-to-end machine learning project focused on predicting customer churn in the telecommunications industry, identifying potential churn drivers, and investigating the underlying reasons for customer attrition.



The project implements two classification tasks:



\- \*\*Binary Classification:\*\* Predict whether an existing customer is likely to churn.

\- \*\*Multiclass Classification:\*\* Predict the potential churn category among customers who have churned.



The project covers the complete machine learning lifecycle, from data acquisition and exploratory data analysis to model development, hyperparameter optimization, evaluation, interpretability, and business recommendations.



\## 2. Business Problem



Customer churn represents a significant challenge for telecommunications companies, affecting revenue, customer lifetime value, and long-term business sustainability.



The objectives of this project are to:



\- Identify customers at risk of churn.

\- Investigate factors associated with customer attrition.

\- Evaluate different machine learning algorithms.

\- Explore the feasibility of predicting customer churn categories.

\- Support data-driven customer retention strategies.



\## 3. Dataset Description



The project uses the IBM Telco Customer Churn sample dataset, consisting of five interconnected Excel files.



| Dataset | Description |

|---|---|

| Demographics | Customer demographic and household information |

| Location | Customer geographical information |

| Population | Population information associated with customer locations |

| Services | Subscriptions, service usage, contracts, and billing information |

| Status | Customer status, churn labels, categories, and reasons |



\### Dataset Summary



| Attribute | Value |

|---|---:|

| Total customer records | 7,043 |

| Master dataset columns | 53 |

| Selected model features | 29 |

| Numerical features | 7 |

| Categorical features | 22 |

| Binary classification records | 6,589 |

| Multiclass classification records | 1,869 |



\### Binary Target Distribution



Newly joined customers were excluded from binary model development to focus on existing customers.



| Customer Status | Records |

|---|---:|

| Stayed | 4,720 |

| Churned | 1,869 |

| Total | 6,589 |



\### Multiclass Target Distribution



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



\## 4. Project Structure



```text

Telecom-Customer-Churn-Prediction/

│

├── data/

│   ├── raw/

│   ├── processed/

│   └── model\_splits/

│

├── docs/

│

├── models/

│

├── notebooks/

│   ├── 01\_dataset\_verification.ipynb

│   ├── 02\_exploratory\_data\_analysis.ipynb

│   ├── 03\_data\_preprocessing.ipynb

│   ├── 04\_binary\_classification.ipynb

│   ├── 05\_multiclass\_classification.ipynb

│   ├── 06\_model\_comparison.ipynb

│   ├── 07\_model\_optimization.ipynb

│   └── 08\_final\_evaluation.ipynb

│

├── results/

│   ├── binary\_model\_comparison.csv

│   ├── multiclass\_model\_comparison.csv

│   ├── binary\_xgboost\_optimization.csv

│   ├── binary\_random\_forest\_optimization.csv

│   ├── multiclass\_random\_forest\_optimization.csv

│   ├── multiclass\_xgboost\_optimization.csv

│   ├── optimization\_summary.csv

│   └── final\_evaluation/

│       └── figures/

├── scripts/
│   ├── verify_models.py
│   └── verify_performance.py
|

├── .gitignore

├── requirements.txt

└── README.md

```



The structure includes locally generated directories. Raw datasets, processed datasets, reserved test sets, and serialized model artifacts are excluded from the current tracked repository and are generated through notebook execution.



\## 5. Machine Learning Workflow



```mermaid

flowchart TD

&#x20;   A\[Data Acquisition] --> B\[Dataset Verification and Integration]

&#x20;   B --> C\[Exploratory Data Analysis]

&#x20;   C --> D\[Data Preprocessing]

&#x20;   D --> E\[Binary Classification]

&#x20;   D --> F\[Multiclass Classification]

&#x20;   E --> G\[Model Comparison]

&#x20;   F --> G

&#x20;   G --> H\[Hyperparameter Optimization]

&#x20;   H --> I\[Final Model Evaluation]

&#x20;   I --> J\[Permutation Feature Importance]

&#x20;   J --> K\[Business Recommendations]

```



\### Notebook Workflow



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



\## 6. Exploratory Data Analysis



Exploratory data analysis was conducted to investigate customer characteristics, service subscriptions, billing behavior, contract types, customer tenure, and churn distributions.



The analysis included:



\- Dataset structure and missing-value inspection.

\- Numerical and categorical feature distributions.

\- Customer churn distribution.

\- Customer demographics and subscription characteristics.

\- Contract and payment behavior.

\- Customer tenure and monthly charges.

\- Churn category distribution.

\- Class imbalance assessment.



The analysis supported subsequent feature selection and model development.



\## 7. Data Preprocessing



The preprocessing stage was designed to prepare consistent model inputs while reducing target leakage.



The main preprocessing operations included:



\- Integration of the five source datasets.

\- Removal of customer identifiers and unnecessary constant features.

\- Exclusion of target-derived and potentially leakage-prone variables.

\- Selection of 29 input features.

\- Numerical and categorical missing-value imputation.

\- Categorical feature encoding.

\- Numerical feature scaling where appropriate.

\- Stratified training and testing splits.

\- Class weighting and oversampling experiments.

\- Pipeline-based preprocessing and classification.



Preprocessing transformations were incorporated into model pipelines to maintain consistency between training and prediction.



SMOTENC was applied within the relevant training pipelines rather than to the reserved test sets.



\## 8. Machine Learning Models



Four classification algorithms were investigated.



| Algorithm | Description |

|---|---|

| Logistic Regression | Interpretable linear classification baseline |

| Support Vector Machine | Margin-based classification algorithm |

| Random Forest | Ensemble of decision trees using bagging |

| XGBoost | Gradient-boosted decision tree ensemble |



The models were compared using evaluation metrics appropriate to each classification task.



\### Binary Classification Metrics



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- ROC-AUC

\- Average Precision

\- Balanced Accuracy



\### Multiclass Classification Metrics



\- Accuracy

\- Macro Precision

\- Macro Recall

\- Macro F1-score

\- Weighted F1-score

\- Balanced Accuracy



Macro F1-score was emphasized for multiclass model selection because it assigns equal importance to each churn category regardless of class frequency.



\## 9. Hyperparameter Optimization



Random Forest and XGBoost were selected for further hyperparameter optimization.



RandomizedSearchCV with five-fold cross-validation was used to investigate different hyperparameter configurations.



\### Optimization Results



| Classification Task | Model | Best Cross-Validation Score |

|---|---|---:|

| Binary | XGBoost | 0.7738 |

| Binary | Random Forest | 0.7648 |

| Multiclass | XGBoost + SMOTENC | 0.2617 |

| Multiclass | Random Forest + SMOTENC | 0.2365 |



Binary models were optimized using F1-score, while multiclass models were optimized using Macro F1-score.



XGBoost achieved the highest cross-validation score for both classification tasks.



\## 10. Final Model Evaluation



Optimized models were evaluated on separately reserved test splits that were not used during hyperparameter optimization.



The binary test set contained 1,318 customers, while the multiclass test set contained 374 customers.



\### 10.1 Binary Classification Results



| Metric | XGBoost | Random Forest |

|---|---:|---:|

| Accuracy | \*\*0.8839\*\* | 0.8672 |

| Precision | \*\*0.8421\*\* | 0.7584 |

| Recall | 0.7273 | \*\*0.7807\*\* |

| F1-score | \*\*0.7805\*\* | 0.7694 |

| ROC-AUC | \*\*0.9412\*\* | 0.9344 |

| Average Precision | \*\*0.8854\*\* | 0.8745 |

| Balanced Accuracy | 0.8366 | \*\*0.8411\*\* |



\*\*Preferred binary model: XGBoost\*\*



XGBoost achieved the strongest F1-score, ROC-AUC, precision, and overall accuracy.



Random Forest achieved higher recall, making it a potential alternative when identifying more at-risk customers is prioritized over minimizing false-positive alerts.



\### ROC Curve Comparison



!\[Binary ROC Curves](results/final\_evaluation/figures/binary\_roc\_curves.png)



\### Precision-Recall Curve Comparison



!\[Binary Precision Recall Curves](results/final\_evaluation/figures/binary\_precision\_recall\_curves.png)



\### XGBoost Confusion Matrix



!\[XGBoost Binary Confusion Matrix](results/final\_evaluation/figures/binary\_xgboost\_confusion\_matrix.png)



\### Random Forest Confusion Matrix



!\[Random Forest Binary Confusion Matrix](results/final\_evaluation/figures/binary\_random\_forest\_confusion\_matrix.png)



\### 10.2 Multiclass Classification Results



| Metric | Random Forest + SMOTENC | XGBoost + SMOTENC |

|---|---:|---:|

| Accuracy | \*\*0.3342\*\* | 0.3075 |

| Macro Precision | \*\*0.2463\*\* | 0.2118 |

| Macro Recall | \*\*0.2463\*\* | 0.2150 |

| Macro F1-score | \*\*0.2440\*\* | 0.2124 |

| Weighted F1-score | \*\*0.3241\*\* | 0.2966 |

| Balanced Accuracy | \*\*0.2463\*\* | 0.2150 |



Random Forest achieved the strongest observed performance on the reserved multiclass test set, although XGBoost achieved the higher cross-validation score during optimization.



Both models achieved accuracy below the majority-class baseline of approximately 44.92%.



The results suggest that the available customer features provide limited predictive information for distinguishing between specific churn categories.



Neither multiclass model is recommended for production deployment.



\### Multiclass Random Forest Confusion Matrix



!\[Multiclass Random Forest](results/final\_evaluation/figures/multiclass\_random\_forest\_confusion\_matrix.png)



\### Multiclass XGBoost Confusion Matrix



!\[Multiclass XGBoost](results/final\_evaluation/figures/multiclass\_xgboost\_confusion\_matrix.png)



\## 11. Model Interpretability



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



\### Comparative Feature Importance



!\[Comparative Feature Importance](results/final\_evaluation/figures/comparative\_feature\_importance.png)



Permutation importance measures predictive contribution rather than causal relationships. Results may also be affected by correlated features.



\## 12. Business Recommendations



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



\## 13. Technologies Used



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

| Git and GitHub | Version control and collaboration |



\## 14. Installation and Setup



\### Prerequisites



\- Python 3.14.6 (reference development environment)

\- Git

\- Internet access for dataset acquisition and dependency installation



\### Step 1: Clone the Repository



```bash

git clone https://github.com/zeinamagdyelmassry-byte/Telecom-Customer-Churn-Prediction.git



cd Telecom-Customer-Churn-Prediction

```



\### Step 2: Create a Virtual Environment



```bash

python -m venv .venv

```



Activate the virtual environment on Windows:



```cmd

.venv\\Scripts\\activate

```



For Linux or macOS:



```bash

source .venv/bin/activate

```



\### Step 3: Install Dependencies



```bash

python -m pip install -r requirements.txt

```



\### Step 4: Launch Jupyter Notebook



```bash

python -m notebook

```



Launch Jupyter from the project root directory. The notebook path configuration supports execution from the project root or the notebooks directory.



The requirements file contains 13 pinned project dependencies. Successful installation, dependency consistency, and runtime compatibility were verified in a newly created isolated Python 3.14.6 virtual environment on Windows.


### Reproducibility Verification

After executing all notebooks and generating the trained model artifacts, run the following commands from the project root:

```bash
python scripts/verify_models.py
python scripts/verify_performance.py
```

- `verify_models.py`: Verifies model deserialization, preprocessing pipeline compatibility, and prediction generation.
- `verify_performance.py`: Recalculates binary and multiclass evaluation metrics using the reserved test datasets.

Both scripts operate on existing trained models without retraining or modifying saved evaluation results.


\## 15. Running the Project



Execute the notebooks in the following order:



1\. `01\_dataset\_verification.ipynb`

2\. `02\_exploratory\_data\_analysis.ipynb`

3\. `03\_data\_preprocessing.ipynb`

4\. `04\_binary\_classification.ipynb`

5\. `05\_multiclass\_classification.ipynb`

6\. `06\_model\_comparison.ipynb`

7\. `07\_model\_optimization.ipynb`

8\. `08\_final\_evaluation.ipynb`



Notebook 01 attempts to acquire the original Excel datasets from IBM's public data repository and generates the processed master dataset.



Notebook 07 performs hyperparameter optimization, generates reserved test datasets, and saves the optimized model artifacts.



Notebook 08 loads the optimized models and reserved test datasets to generate final evaluation results and visualizations.



Hyperparameter optimization may require significant execution time depending on available computational resources.



\## 16. Model Artifacts



The optimization notebook generates the following serialized model files locally:



```text

models/

├── binary\_xgboost\_optimized.pkl

├── binary\_random\_forest\_optimized.pkl

├── multiclass\_random\_forest\_optimized.pkl

└── multiclass\_xgboost\_optimized.pkl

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




\## 17. Project Limitations



The following limitations should be considered when interpreting the results:



\- The project relies on a single sample telecommunications dataset.

\- The models have not been validated on independent real-world telecommunications data.

\- The available dataset does not provide sufficient temporal information for chronological validation.

\- Class imbalance affects model development and evaluation.

\- The multiclass models demonstrate limited predictive performance.

\- Customer complaint history, network quality measurements, and detailed customer support interactions are not available.

\- Earlier exploratory model comparisons reused test data, introducing potential model-selection bias.

\- The reserved final test splits were created after earlier exploratory comparisons and are therefore not completely independent of project-wide modeling decisions.

\- The observed multiclass test winner was identified after examining test results, so its reported performance should not be treated as an unbiased estimate for a preselected model.

\- Permutation feature importance does not establish causality.

\- Probability calibration, business cost optimization, fairness assessment, and production monitoring remain outside the current implementation.

\- Inference and evaluation reproducibility have been verified in an isolated Python environment on the same computer. Full end-to-end training reproducibility and independent cross-platform validation remain unverified.


\## 18. Future Improvements



Potential extensions include:



\- Acquisition of larger and more representative telecommunications datasets.

\- Integration of customer support and complaint history.

\- Integration of network performance and service quality metrics.

\- Temporal and external model validation.

\- Cost-sensitive classification.

\- Probability calibration.

\- Decision threshold optimization using validation data.

\- Customer segmentation and personalized retention strategies.

\- Model fairness and bias assessment.

\- Development of an interactive prediction interface.

\- Deployment through a machine learning API.

\- Automated model monitoring and retraining.



\## 19. Conclusion



This project demonstrates an end-to-end machine learning approach to telecommunications customer churn prediction.



The optimized XGBoost binary classification model achieved an accuracy of 88.39%, an F1-score of 0.7805, and a ROC-AUC of 0.9412 on the reserved test set.



These results demonstrate promising predictive performance within the available dataset, subject to the documented methodological limitations.



Multiclass churn category prediction remains a more challenging problem, with both evaluated models demonstrating limited generalization performance.



The project provides a foundation for further research into customer retention analytics, predictive modeling, and machine learning deployment.



\## 20. Data Source and Acknowledgments



The dataset originates from IBM's Telco Customer Churn sample data.



IBM public data repository:



https://public.dhe.ibm.com/software/data/sw-library/cognos/mobile/C11/data/



Dataset acquisition is implemented in the dataset verification notebook.



Dataset redistribution permissions have not been independently verified. The datasets are excluded from the current tracked repository, although previously committed copies may remain in Git history.



This project was developed for educational and machine learning research purposes as part of the NTI Machine Learning Course.
