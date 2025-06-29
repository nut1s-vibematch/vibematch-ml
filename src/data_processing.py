import pandas as pd
import os
import logging

def load_data(features_path, interactions_path):
    """
    Загрузка данных из CSV файлов.
    Если файл с интеракциями отсутствует, возвращает пустой DataFrame с нужными колонками.
    """
    features_df = pd.read_csv(features_path)

    if not os.path.exists(interactions_path):
        logging.warning(f"Файл интеракций не найден по пути {interactions_path}. Возвращается пустой DataFrame.")
        interactions_df = pd.DataFrame(columns=["user_id", "target_user_id", "liked"])
    else:
        interactions_df = pd.read_csv(interactions_path)

    return features_df, interactions_df