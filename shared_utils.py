# shared_utils.py
# Shared data loading and preprocessing for Group 3 (INM701)

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

RANDOM_STATE = 42

# Column groups based on 01_EDA.ipynb
SKEWED_COLS = [
    'Administrative', 'Administrative_Duration',
    'Informational', 'Informational_Duration',
    'ProductRelated', 'ProductRelated_Duration',
    'PageValues'
]
RATE_COLS = ['BounceRates', 'ExitRates', 'SpecialDay']
BOOL_COLS = ['Weekend']
CAT_COLS = ['Month', 'VisitorType', 'OperatingSystems', 'Browser', 'Region', 'TrafficType']
BEHAVIOURAL_COLS = SKEWED_COLS + RATE_COLS


def load_clean_data(folder="data", filename="online_shoppers_intention.csv"):
    """Loads the UCI Online shoppers dataset (Sakar et al., 2019) and performs basic cleaning of exact duplicate rows"""
    filepath = os.path.join(folder, filename)
    df = pd.read_csv(filepath)

    # Drop exact duplicate rows found in EDA before splitting
    n_dups = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)

    df['Weekend'] = df['Weekend'].astype(int)
    df['Revenue'] = df['Revenue'].astype(int)
    print(f"Loaded {len(df)} rows (dropped {n_dups} duplicates)")
    return df


def split_data(df):
    """Performs stratified 80/20 train-test split using the shared random state"""
    X = df.drop(columns=['Revenue'])
    y = df['Revenue']
    # Stratified 80/20 split to preserve class ratio across train and test
    return train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )


def make_preprocessor():
    """Builds a scikit-learn ColumnTransformer for scaling and encoding (Pedregosa et al.,2011)."""
    # Log-transform right-skewed columns before scaling, and group rare categories (<20 rows)
    skew_pipe = Pipeline([
        ('log1p', FunctionTransformer(np.log1p)),
        ('scaler', StandardScaler())
    ])

    return ColumnTransformer([
        ('skew', skew_pipe, SKEWED_COLS),
        ('rate', StandardScaler(), RATE_COLS),
        ('bool', 'passthrough', BOOL_COLS),
        ('cat', OneHotEncoder(
            min_frequency=20,
            handle_unknown='infrequent_if_exist',
            sparse_output=False
        ), CAT_COLS)
    ])

# function to evaluate and display the model metrics
def evaluate_model(y_true, y_pred, y_proba, model_name):
    """Evaluates and prints Accuracy, Precision, Recall, Buyer-F1 and ROC-AUC"""
    results = {
        'Model': model_name,
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision (Buy)': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'Recall (Buy)': round(recall_score(y_true, y_pred, zero_division=0), 4),
        'F1 (Buy)': round(f1_score(y_true, y_pred, zero_division=0), 4),
        'ROC-AUC': round(roc_auc_score(y_true, y_proba), 4)
    }
    print(f"\n{model_name}:")
    for k, v in results.items():
        if k != 'Model':
            print(f"  {k}: {v}")
    return results


# function to plot the confusion matrix
def plot_confusion_matrix(cm, names, title='Confusion Matrix', cmap=plt.cm.Blues, save_path=None):
    """Plots and optionally saves a labelled confusion matrix (adapted from INM701 lab material, Howe, 2026)"""
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar(fraction=0.05)
    tick_marks = np.arange(len(names))
    plt.xticks(tick_marks, names, rotation=45)
    plt.yticks(tick_marks, names)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text = f"{val:.2f}" if isinstance(val, (float, np.floating)) else f"{val:d}"
            plt.text(j, i, text, ha="center", va="center",
                     color="white" if val > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()