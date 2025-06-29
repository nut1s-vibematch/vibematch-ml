import pandas as pd
from src.utils import preprocess_features, create_user_pair


def create_pair_features(features_df, interactions_df):
    """
    Создание парного датасета с признаками для пар пользователей.
    """

    features_encoded, _ = preprocess_features(features_df)

    pair_features = []
    for _, row in interactions_df.iterrows():
        user1_id, user2_id, liked = row['user_id'], row['target_user_id'], row['liked']
        pair = create_user_pair(user1_id, user2_id, features_encoded, with_label=True, liked=liked)
        if pair is not None:
            pair_features.append(pair)

    return pd.concat(pair_features, ignore_index=True) if pair_features else pd.DataFrame()
