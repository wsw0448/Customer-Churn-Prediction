import pandas as pd

def preprocess_data(df):
    """
    Clean Support Calls and fill missing Payment Delay
    values using payment date information.
    """
    df = df.copy()

    # Convert "none" to 0 in Support Calls
    df["Support Calls"] = df["Support Calls"].replace("none", "0")
    df["Support Calls"] = pd.to_numeric(
        df["Support Calls"],
        errors="coerce"
    )

    # Calculate Payment Delay using date information
    due_dt = pd.to_datetime(
        "2024-" + df["Last Due Date"].astype("string"),
        errors="coerce"
    )

    pay_dt = pd.to_datetime(
        "2024-" + df["Last Payment Date"].astype("string"),
        errors="coerce"
    )

    computed_delay = (pay_dt - due_dt).dt.days

    df["Payment Delay"] = df["Payment Delay"].fillna(
        computed_delay
    )

    return df
