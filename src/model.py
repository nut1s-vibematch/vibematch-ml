import lightgbm as lgb
import pandas as pd
from tqdm import tqdm

from src.utils import preprocess_features, create_user_pair, calculate_distance


def train_model(pair_df, params):
    """
    Обучение модели LightGBM.
    """
    x = pair_df.drop(['user_id', 'target_user_id', 'liked'], axis=1)
    y = pair_df['liked']

    train_data = lgb.Dataset(x, label=y)

    model = lgb.train(params, train_data, num_boost_round=100, callbacks=[lgb.log_evaluation(period=10)])
    return model


def predict_matches(model, features_df, top_n=5, max_distance_km=1000):
    """
    Предсказание топ-N мэтчей для каждого пользователя с фильтрацией по расстоянию.

    Parameters:
    - model: Обученная модель LightGBM
    - features_df: DataFrame с признаками пользователей
    - top_n: Количество рекомендаций для каждого пользователя
    - max_distance_km: Максимальное расстояние между пользователями (в км)

    Returns:
    - DataFrame с топ-N мэтчами
    """

    features_encoded, _ = preprocess_features(features_df)

    predictions = []
    total_pairs = sum(1 for user1_id in features_encoded['user_id'] for user2_id in features_encoded['user_id'] if
                      user1_id != user2_id)
    progress_bar = tqdm(total=total_pairs, desc="Processing pairs")

    for user1_id in features_encoded['user_id']:
        user1 = features_encoded[features_encoded['user_id'] == user1_id]
        for user2_id in features_encoded['user_id']:
            if user1_id != user2_id:
                user2 = features_encoded[features_encoded['user_id'] == user2_id]
                distance = calculate_distance(user1['latitude'].iloc[0], user1['longitude'].iloc[0],
                                              user2['latitude'].iloc[0], user2['longitude'].iloc[0])
                if distance <= max_distance_km:
                    pair = create_user_pair(user1_id, user2_id, features_encoded, with_label=False)
                    if pair is not None:
                        pair_features = pair.drop(['user_id', 'target_user_id'], axis=1)
                        pred = model.predict(pair_features)[0]
                        predictions.append({'user_id': user1_id, 'target_user_id': user2_id, 'score': pred})
                progress_bar.update(1)

    progress_bar.close()

    pred_df = pd.DataFrame(predictions)
    if pred_df.empty:
        return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])
    top_matches = pred_df.groupby('user_id').apply(lambda x: x.nlargest(top_n, 'score'),
                                                   include_groups=False).reset_index(drop=True)
    return top_matches