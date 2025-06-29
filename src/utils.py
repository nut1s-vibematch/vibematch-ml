import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from math import radians, sin, cos, sqrt, atan2


def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Вычисление расстояния между двумя точками по формуле Haversine (в километрах).
    """
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return r * c


def preprocess_features(features_df):
    """
    Преобразование категориальных признаков в числовые.
    """
    features_df = features_df.copy()
    features_df['genres'] = features_df['genres'].apply(lambda x: x.split(';'))
    features_df['artists'] = features_df['artists'].apply(lambda x: x.split(';'))
    features_df['tracks'] = features_df['tracks'].apply(lambda x: x.split(';'))

    mlb = MultiLabelBinarizer()
    genres_encoded = pd.DataFrame(mlb.fit_transform(features_df['genres']), columns=mlb.classes_,
                                  index=features_df.index, dtype=int)
    artists_encoded = pd.DataFrame(mlb.fit_transform(features_df['artists']), columns=mlb.classes_,
                                   index=features_df.index, dtype=int)
    tracks_encoded = pd.DataFrame(mlb.fit_transform(features_df['tracks']), columns=mlb.classes_,
                                  index=features_df.index, dtype=int)

    categorical_cols = ['city', 'gender', 'status', 'goal']
    encoded_cats = pd.get_dummies(features_df[categorical_cols], prefix=categorical_cols, dtype=int)

    features_encoded = pd.concat([features_df[['user_id', 'age', 'latitude', 'longitude']],
                                  genres_encoded, artists_encoded, tracks_encoded, encoded_cats], axis=1)
    return features_encoded, mlb


def create_user_pair(user1_id, user2_id, features_encoded, with_label=False, liked=None):
    """
    Создание признаков для одной пары пользователей.

    Parameters:
    - user1_id: ID первого пользователя
    - user2_id: ID второго пользователя
    - features_encoded: DataFrame с закодированными признаками
    - with_label: Если True, добавляется столбец 'liked'
    - liked: Значение метки (1 или 0), если with_label=True

    Returns:
    - DataFrame с признаками пары
    """
    user1 = features_encoded[features_encoded['user_id'] == user1_id].drop('user_id', axis=1)
    user2 = features_encoded[features_encoded['user_id'] == user2_id].drop('user_id', axis=1)

    if not user1.empty and not user2.empty:
        distance = calculate_distance(user1['latitude'].iloc[0], user1['longitude'].iloc[0],
                                      user2['latitude'].iloc[0], user2['longitude'].iloc[0])
        user1_features = user1.drop(['latitude', 'longitude'], axis=1).add_prefix('user1_')
        user2_features = user2.drop(['latitude', 'longitude'], axis=1).add_prefix('user2_')
        pair = pd.concat([user1_features, user2_features], axis=1)
        pair['distance'] = distance
        pair['user_id'] = user1_id
        pair['target_user_id'] = user2_id
        if with_label:
            pair['liked'] = liked
        return pair
    return None