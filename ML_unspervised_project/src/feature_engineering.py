import pandas as pd
import numpy as np

def create_total_stay(df):

    df = df.copy()

    df["total_stay"] = (
        df["stays_in_week_nights"]
        +
        df["stays_in_weekend_nights"]
    )

    return df
def create_total_guests(df):

    df = df.copy()

    df["total_guests"] = (
        df["adults"]
        +
        df["children"]
        +
        df["babies"]
    )

    return df

def create_estimated_revenue(df):

    df = df.copy()

    df["estimated_revenue"] = (
        df["adr"]
        *
        df["total_stay"]
    )

    return df
def create_arrival_season(df):

    df = df.copy()

    season_map = {

        "December":"Winter",
        "January":"Winter",
        "February":"Winter",

        "March":"Spring",
        "April":"Spring",
        "May":"Spring",

        "June":"Summer",
        "July":"Summer",
        "August":"Summer",

        "September":"Autumn",
        "October":"Autumn",
        "November":"Autumn"

    }

    df["arrival_season"] = (
        df["arrival_date_month"]
        .map(season_map)
    )

    return df

def create_lead_time_category(df):

    df = df.copy()

    df["lead_time_category"] = pd.cut(

        df["lead_time"],

        bins=[
            -1,
            30,
            90,
            np.inf
        ],

        labels=[
            "Short",
            "Medium",
            "Long"
        ]

    )

    return df

def feature_engineering(df):

    df = create_total_stay(df)

    df = create_total_guests(df)

    df = create_estimated_revenue(df)

    df = create_arrival_season(df)

    df = create_lead_time_category(df)

    return df

    