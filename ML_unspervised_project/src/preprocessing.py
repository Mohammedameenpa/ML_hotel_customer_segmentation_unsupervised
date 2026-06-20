import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer


def clean_data(df):

    df = df.copy()

    # remove leakage columns
    drop_cols = [
        "is_canceled",
        "reservation_status",
        "reservation_status_date"
    ]

    df.drop(columns=drop_cols, inplace=True)

    # remove duplicates
    df.drop_duplicates(inplace=True)

    return df


def handle_missing_values(df):

    df = df.copy()

    df["children"] = df["children"].fillna(
        df["children"].median()
    )

    df["country"] = df["country"].fillna(
        df["country"].mode()[0]
    )

    df["agent"] = df["agent"].fillna(
        "Unknown"
    )

    df["company"] = df["company"].fillna(
        "No_Company"
    )

    return df


def create_preprocessor(df):

    num_cols = df.select_dtypes(
        include=["int64","float64"]
    ).columns

    cat_cols = df.select_dtypes(
        include=["object"]
    ).columns
    for col in cat_cols:
           df[col] = df[col].astype(str)

    num_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",RobustScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encoder",OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num",num_pipeline,num_cols),
        ("cat",cat_pipeline,cat_cols)
    ])

    return preprocessor