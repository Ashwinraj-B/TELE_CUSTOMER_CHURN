# Telco Customer Churn Prediction: End-to-End ML Project

This project predicts whether a telecom customer will leave the company (churn) using a complete machine learning workflow. It covers all 35 steps, from understanding the problem to deploying and monitoring the final model. Every step is done in its own Jupyter notebook.

## Dataset

- **Name:** Telco Customer Churn
- **Source:** [Kaggle: blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes/No), meaning the customer left within the last month
- **Problem type:** Binary classification

The dataset has demographic details (gender, senior citizen, partner, dependents), account details (tenure, contract, payment method, monthly and total charges), and subscribed services (phone, internet, streaming, tech support, etc.).

## Business Goal

Keeping an existing customer is cheaper than winning a new one. The goal is to identify customers likely to churn so the company can offer them retention deals. Recall on the churn class is therefore as important as overall accuracy.

## How This Project Works

Each notebook reads the CSV from the previous step, does its work, and saves an updated CSV for the next step.

```text
initial.csv -> step01 notebook -> updated csv -> step02 notebook -> updated csv -> step03 notebook -> ...
```

This lets me see how the data changed at every stage, re-run any step on its own, and keep the whole process reproducible.

## Project Structure

```text
telco-churn-project/
│
├── data/
│   ├── 00_initial.csv              # original Kaggle file, never edited
│   ├── 01_after_step08.csv         # updated CSV after each data-changing step
│   ├── 02_after_step09.csv
│   └── ...
│
├── notebooks/
│   ├── step01_problem_understanding.ipynb
│   ├── step02_problem_definition.ipynb
│   └── ... (one notebook per step, up to step35)
│
├── models/
│   └── final_model.pkl
│
├── reports/
│   ├── eda_report.html
│   └── model_evaluation_report.md
│
├── requirements.txt
└── README.md
```

## The 35 Steps

### Phase 1: Problem and Data Understanding

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 1 | Understand the business problem | Reduce customer churn |
| 2 | Define the ML problem | Binary classification on `Churn` |
| 3 | Collect the data | Download from Kaggle and save as `00_initial.csv` |
| 4 | Understand the data | Learn what each of the 21 columns means |
| 5 | Load and inspect | Check shape, preview rows, spot format issues |
| 6 | Data profiling | Unique values, ranges, data types, summary statistics |
| 7 | Exploratory Data Analysis | Churn by contract type, tenure, charges, and services |

### Phase 2: Data Cleaning

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 8 | Missing/null values | `TotalCharges` may contain blank values to find and handle |
| 9 | Duplicate handling | Check for duplicate rows; `customerID` should be unique |
| 10 | Incorrect/inconsistent data | Check categories such as "No internet service" vs "No" |
| 11 | Outlier handling | Check `tenure`, `MonthlyCharges`, and `TotalCharges` |
| 12 | Data-type conversion | Convert `TotalCharges` to numeric and `Churn` to 0/1 |
| 13 | Class imbalance | Churners are the minority class; use class weights or SMOTE |

### Phase 3: Feature Preparation

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 14 | Feature engineering | Tenure groups, number of services, average monthly spend |
| 15 | Feature transformation | Scale `tenure`, `MonthlyCharges`, and `TotalCharges` |
| 16 | Categorical encoding | One-hot encode contract, internet service, payment method, etc. |
| 17 | Feature selection | Drop `customerID` and highly correlated features |
| 18 | Train-test split | Stratified split to preserve the churn ratio |

### Phase 4: Model Building

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 19 | Model selection | Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost |
| 20 | Pipeline creation | Preprocessing and model in one scikit-learn pipeline |
| 21 | Baseline model | Logistic Regression as the reference score |
| 22 | Train multiple models | Train all candidate models on the same split |
| 23 | Cross-validation | Stratified k-fold |
| 24 | Hyperparameter tuning | Grid Search or Random Search on the best candidates |

### Phase 5: Evaluation and Improvement

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 25 | Model evaluation | Accuracy, precision, recall, F1, ROC-AUC |
| 26 | Model comparison | Compare all models in one table |
| 27 | Overfitting/underfitting check | Training vs validation scores, learning curves |
| 28 | Boosting and ensembles | Gradient Boosting, XGBoost, LightGBM, CatBoost, stacking |
| 29 | Final validation | One evaluation on the untouched test set |
| 30 | Model verification | Confusion matrix, error analysis, threshold tuning |
| 31 | Model interpretation | Feature importance and SHAP: why do customers churn? |

### Phase 6: Delivery

| Step | Task | Notes for this dataset |
| --- | --- | --- |
| 32 | Finalize and document | Save the pipeline as `final_model.pkl` with metrics and limitations |
| 33 | Deployment | Simple API or Streamlit app that scores a customer |
| 34 | Monitoring | Watch for drift in contract mix, charges, and churn rate |
| 35 | Retraining | Retrain when new customer data arrives or performance drops |

## Rules I Follow

- The initial CSV is never modified.
- Every notebook starts by loading the previous step's CSV.
- Every data-changing notebook ends by saving a new updated CSV.
- Scalers, encoders, and imputers are fit on training data only, to avoid leakage.
- The test set is used only once, for final validation.

## Tools and Libraries

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Imbalanced-learn, XGBoost, LightGBM, CatBoost, SHAP, Joblib, Jupyter Notebook.

## How to Run

```bash
git clone <repository_url>
cd telco-churn-project
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

Download the dataset from Kaggle, save it as `data/00_initial.csv`, then run the notebooks in order from `step01` to `step35`.

## Expected Outcome

- A cleaned dataset with a saved CSV at every stage
- Insights into why customers churn
- A tuned and validated churn model, with comparison and error analysis
- A deployment-ready pipeline and a monitoring plan
