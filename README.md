# Planetary Defense Analytics
Classifying, Predicting, and Clustering Asteroids

**Planetary Defense Analytics — Asteroid Machine Learning & Streamlit App**

**Project Overview**:

This project performs data cleaning, exploratory data analysis (EDA), preprocessing, feature selection, machine learning modeling, explainable AI (SHAP), and interactive visualization on the asteroid dataset (`pha_dataset.csv`, 958,524 rows × 45 columns). It covers three core tasks—PHA classification, diameter regression, and orbital clustering (using K-Means)—and delivers an interactive Streamlit application.

**Dataset & Project Files**

The repository uses the primary dataset and includes the following notebooks, scripts, and artifacts:

1. pha_dataset.csv – Main asteroid dataset provided for the project (958,524 rows × 45 columns)  
2. pha_data_cleaning.ipynb – Dataset inspection, target non-null filtering, missing/duplicate/invalid record handling  
3. pha_dataPreprocessing.ipynb – Skewness/outlier treatment, feature scaling, encoding, and feature selection (RFE, tree importance, statistical tests)  
4. pha_EDA.ipynb – Univariate and bivariate plots, correlation heatmaps, and distribution/outlier analysis  
5. pha_model_pha.ipynb – Case 1 PHA classification (imbalance handling via class_weight/SMOTE, model comparison, SHAP) and Case 3 orbital clustering (K-Means, elbow/silhouette evaluation, cluster analysis)  
6. pha_model_diameter.ipynb – Case 2 diameter regression (model comparison, R², RMSE, MAE evaluation, SHAP explainability)  
7. pha_streamlit_app.py – Interactive Streamlit app for PHA prediction, diameter estimation, cluster assignment, and SHAP plots  

**Reference Benchmarks**

1. Case 1 — Classification (`pha`): Accuracy 98.9%, Precision 15.8%, Recall 89.4%, F1 26.9%  
2. Case 2 — Regression (`diameter`): R² 0.96, RMSE 0.43, MAE 0.28  
3. Case 3 — Clustering (`a`, `e`, `i`, `per`, `moid_ld` via K-Means): Silhouette ≈ 0.35  

**Python Libraries & Tools Used**  
1. Python  
2. from pathlib import Path  
3. import joblib  
4. import numpy as np  
5. import pandas as pd  
6. import matplotlib.pyplot as plt  
7. import seaborn as sns  
8. import plotly.express as px  
9. from sklearn.impute import SimpleImputer  
10. from sklearn.model_selection import train_test_split  
11. from sklearn.preprocessing import StandardScaler  
12. import xgboost as xgb  
13. import shap  
14. import streamlit as st  

**Data & App Configuration**

Dataset File: pha_dataset.csv  
App Entrypoint: pha_streamlit_app.py  
Saved Models Directory: models/ (serialized `.pkl` or `.joblib` models and preprocessing objects)  
Deployment Target: Streamlit Community Cloud  
Live App URL: `https://planetarydefenseanalytics-ey26znappwef64jxkghkmva.streamlit.app/`  

**Getting Started & Installation**

Clone or Download this repository into your local workspace:  
git clone `<your-github-repo-url>`  
cd `<your-repository-folder>`  

Place Dataset in Workspace:  
Ensure `pha_dataset.csv` is placed in the project root directory (or update the file path in the notebooks).  

Create and Activate Virtual Environment:  
python -m venv .venv  
.venv\Scripts\Activate.ps1  

Install Python Dependencies:  
Ensure you have Python installed and install the required packages:  
pip install -r requirements.txt  

Run the Notebooks & Modeling Pipeline:  
Open the `.ipynb` files in your IDE or Jupyter environment and run them in order:  
1. pha_data_cleaning.ipynb  
2. pha_EDA.ipynb  
3. pha_dataPreprocessing.ipynb  
4. pha_model_pha.ipynb  
5. pha_model_diameter.ipynb  

Run the Streamlit App Locally:  
streamlit run pha_streamlit_app.py