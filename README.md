# Credit Risk Prediction Model

A machine learning and deep learning project built to predict loan default risk (`loan_status`) using borrower demographics, financial profiles, and historical credit data.

##  Overview

Assessing credit risk is critical for financial institutions to minimize default losses while expanding access to credit. This repository contains an end-to-end exploratory data analysis (EDA) and modeling pipeline implemented in Google Colab using **XGBoost** and **PyTorch**.

## Dataset

The dataset contains **32,581+ borrower records** with demographic, loan, and credit history attributes:

| Feature | Description |
| :--- | :--- |
| `person_age` | Age of the borrower |
| `person_income` | Annual income of the borrower |
| `person_home_ownership` | Home ownership status (`RENT`, `MORTGAGE`, `OWN`, `OTHER`) |
| `person_emp_length` | Employment length (in years) |
| `loan_intent` | Purpose of the loan (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION`) |
| `loan_grade` | Assigned loan grade (`A` – `G`) |
| `loan_amnt` | Total loan amount requested |
| `loan_int_rate` | Interest rate on the loan |
| `loan_status` | **Target Variable:** Loan default status (`0` = Non-default, `1` = Default) |
| `loan_percent_income` | Ratio of loan amount to annual income |
| `cb_person_default_on_file` | Historical default flag (`Y` / `N`) |
| `cb_person_cred_hist_length` | Length of borrower's credit history (in years) |

## 🛠️ Tech Stack

* **Data Manipulation & EDA:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Machine Learning & Deep Learning:** `scikit-learn`, `xgboost`, `torch` (PyTorch with CUDA GPU support)
* **Model Serialization:** `joblib`
* **Environment:** Google Colab

## Getting Started

### Option 1: Run in Google Colab (Recommended)
1. Click the **"Open in Colab"** badge at the top of `credit_risk_model.ipynb` in this repository.
2. Upload your dataset to the Colab session (`/content/dataset.csv`) or mount your Google Drive.
3. Enable GPU acceleration via **Runtime > Change runtime type > T4 GPU** (for PyTorch training).
4. Run all cells (`Runtime > Run all`).

### Option 2: Run Locally
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd credit-risk-model
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost torch joblib jupyter
   ```
3. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook credit_risk_model.ipynb
   ```

##  Repository Structure

```text
credit-risk-model/
├── credit_risk_model.ipynb   # Main notebook with EDA, preprocessing, and model training
└── README.md                 # Project documentation
```

##  Workflow Summary

1. **Exploratory Data Analysis (EDA):** Inspecting feature distributions, missing values, outliers, and class balance across borrower profiles.
2. **Data Preprocessing:** Handling missing values, encoding categorical features (`loan_intent`, `loan_grade`, `person_home_ownership`), and splitting data into training and testing sets.
3. **Model Training & Evaluation:** Training gradient boosted trees (**XGBoost**) and neural networks (**PyTorch**) and evaluating performance using classification accuracy and related metrics.
4. **Model Export:** Saving trained artifacts using `joblib` / PyTorch state dicts for future inference.
