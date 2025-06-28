import pandas as pd


def load_data(features_path, interactions_path):
    """
    Загрузка данных из CSV файлов.
    """

    features_df = pd.read_csv(features_path)
    interactions_df = pd.read_csv(interactions_path)
    return features_df, interactions_df
