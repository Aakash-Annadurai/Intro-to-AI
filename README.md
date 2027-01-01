# INM701 Coursework – Online Shoppers Purchase Intention & Customer Segmentation

**Group 3:** Ashhad Anis & Aakash Annadurai  
**Module:** INM701 – Introduction to Artificial Intelligence (City St George's, University of London)

## Overview
This repository contains the code and outputs for our INM701 coursework using the [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar et al., 2019).

We focus on two tasks:
1. **Purchase intention prediction (`Revenue`):** Comparing Random Forest, Support Vector Machine (SVM), and a TensorFlow/Keras MLP on a shared stratified 80/20 split.
2. **Customer behaviour segmentation:** Applying PCA, K-Means, and Gaussian Mixture Models (GMM) to behavioural session features and analysing post-hoc conversion rates.

## Repository Contents
- `data/online_shoppers_intention.csv` – Original dataset from UCI.
- `shared_utils.py` – Shared data cleaning, stratified train/test split, preprocessing pipeline, and evaluation/plotting helpers used across notebooks.
- `01_EDA.ipynb` – Initial data audit, duplicate check, class imbalance baselines, skewness, and correlations.
- `02_RF_SVM.ipynb` – Random Forest and SVM baselines, 5-fold CV hyperparameter tuning, holdout test evaluation, permutation importance, and `PageValues` ablation.
- `03_MLP_Neural_Network.ipynb` – Keras MLP baseline, architecture/regularisation/class-weight tuning, and holdout test evaluation.
- `04_PCA_Kmeans_GMM.ipynb` – PCA variance analysis, K-Means (Elbow & Silhouette), GMM (AIC & BIC), and segment profiling.
- `05_Final_Comparison.ipynb` – Combined holdout test comparison table, ROC curves, confusion matrices, cross-model feature importance, and segment summaries.
- `outputs/` – Saved figures, trained models, test predictions, and CSV result tables.

## Running the Notebooks
Main packages used: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`, and `joblib`.  
Pleae run the notebooks in numerical order (`01` to `05`) from the repository root directory.