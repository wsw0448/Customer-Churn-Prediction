import pandas as pd


def preprocess_data(df):
    """
    Clean the Support Calls column by converting
    'none' values to 0 and ensuring numeric data type.
    """
    df = df.copy()

    df["Support Calls"] = df["Support Calls"].replace("none", "0")
    df["Support Calls"] = pd.to_numeric(
        df["Support Calls"],
        errors="coerce"
    )

    return df
