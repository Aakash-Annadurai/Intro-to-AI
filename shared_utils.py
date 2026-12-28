# shared_utils.py
# Shared data loading and preprocessing for Group 3 (INM701)

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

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
    X = df.drop(columns=['Revenue'])
    y = df['Revenue']
    # Stratified 80/20 split to preserve class ratio across train and test
    return train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )


def make_preprocessor():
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
