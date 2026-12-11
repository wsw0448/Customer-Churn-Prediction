import pandas as pd


def load_data(train_path, test_path):
    """
    Load the training and test datasets.

    Returns:
        train (DataFrame): Training dataset.
        test (DataFrame): Test dataset.
    """
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    return train, test
