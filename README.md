# credit-risk-modeling-calibration

## Overview

This project implements an end-to-end credit risk prediction pipeline using the German Credit dataset.  
It compares **Logistic Regression** and **Random Forest** models while incorporating industry-standard evaluation metrics and probability calibration techniques commonly used in financial risk modeling.

---

## Key Features

- Automated target detection and preprocessing  
- Feature engineering with Factor Analysis  
- Class imbalance handling using SMOTE  
- Hyperparameter tuning via GridSearchCV  
- Model comparison (Logistic Regression vs Random Forest)  
- KS-statistic-based threshold optimization  
- Finance metrics: AUC, Gini, KS, Average Precision  
- Confidence scoring relative to decision threshold  
- Custom implementation of isotonic regression (PAV algorithm)  
- Probability calibration mapping and CSV reporting  

---

## Why This Project?

Unlike basic ML classification examples, this pipeline simulates a **bank-grade credit scoring workflow** by:

- Using KS statistic for threshold selection  
- Computing Gini coefficient (industry standard)  
- Calibrating predicted probabilities  
- Handling class imbalance explicitly  

This makes the project relevant for:

- Credit risk analytics  
- Financial machine learning  
- Model validation studies  
- Risk scorecard development  

---

## Tech Stack

- Python  
- NumPy  
- Pandas  
- Scikit-learn  
- Imbalanced-learn (SMOTE)  
- Matplotlib  
- Seaborn  

---

## Output

The pipeline generates:

- Model performance metrics  
- ROC curves and confusion matrices  
- Feature importance visualization  
- Calibrated probability mappings  
- CSV reports with confidence analysis  

---

## Future Improvements

- Add gradient boosting models (XGBoost / LightGBM)  
- Implement cross-validated calibration  
- Add SHAP explainability visualization  
- Convert pipeline into modular production-ready package  

---


## References

- Yu et al., 2022 — Dynamic Programming for GNIO  
  https://arxiv.org/abs/2011.03305
