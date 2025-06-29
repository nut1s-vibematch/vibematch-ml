import logging

import pandas as pd
from sklearn.metrics import jaccard_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from src.config import MAX_DISTANCE_KM, N
from src.utils import preprocess_features, calculate_distance, create_user_pair


def predict_matches(model, features_df, user_id, top_n=N, max_distance_km=MAX_DISTANCE_KM):
    """
    Predict top-N matches for a single user with distance filtering.

    Parameters:
    - models: Trained LightGBM models
    - features_df: DataFrame with user features
    - user_id: ID of the user for prediction (required)
    - top_n: Number of recommendations per user
    - max_distance_km: Maximum distance between users (in km)

    Returns:
    - DataFrame with top-N matches in order of processing
    """

    features_encoded, _ = preprocess_features(features_df)

    if user_id not in features_encoded['user_id'].values:
        logging.error(f"User ID {user_id} not found in data")
        return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

    predictions = []
    user1 = features_encoded[features_encoded['user_id'] == user_id]
    total_pairs = sum(1 for user2_id in features_encoded['user_id'] if user2_id != user_id)

    with tqdm(total=total_pairs, desc=f"Processing pairs for user {user_id}") as progress_bar:
        for user2_id in features_encoded['user_id']:
            if user2_id != user_id:
                user2 = features_encoded[features_encoded['user_id'] == user2_id]
                distance = calculate_distance(user1['latitude'].iloc[0], user1['longitude'].iloc[0],
                                              user2['latitude'].iloc[0], user2['longitude'].iloc[0])
                if distance <= max_distance_km:
                    pair = create_user_pair(user_id, user2_id, features_encoded, with_label=False)
                    if pair is not None:
                        pair_features = pair.drop(['user_id', 'target_user_id'], axis=1)
                        pred = model.predict(pair_features)[0]
                        predictions.append({'user_id': user_id, 'target_user_id': user2_id, 'score': pred})
            progress_bar.update(1)

    if not predictions:
        logging.warning(f"No suitable matches found for user {user_id}")
        return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

    pred_df = pd.DataFrame(predictions)
    pred_df = pred_df.sort_values(by='score', ascending=False)
    top_matches = pred_df.head(top_n).reset_index(drop=True)
    return top_matches[['user_id', 'target_user_id', 'score']]


def predict_cosine_similarity(model, features_df, interactions_df, user_id, top_n=5, max_distance_km=MAX_DISTANCE_KM):
    """
    - Uses supervised LightGBM model if interactions exist for the user.
    - Uses unsupervised nearest neighbors based on features if no interactions exist.

    Args:
        model: trained LightGBM model
        features_df: DataFrame with user features
        interactions_df: DataFrame with interactions (user_id, target_user_id, liked)
        user_id: int - user identifier
        top_n: int - number of recommendations to return
        max_distance_km: int - maximum allowed distance in kilometers

    Returns:
        DataFrame with columns ['user_id', 'target_user_id', 'score']
    """

    user_interactions = interactions_df[interactions_df['user_id'] == user_id]

    features_encoded, _ = preprocess_features(features_df)

    if user_id not in features_encoded['user_id'].values:
        logging.error(f"User ID {user_id} not found in features")
        return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

    if not user_interactions.empty:
        logging.info(f"User {user_id} has interactions — using supervised model")
        return predict_matches(model, features_df, user_id, top_n, max_distance_km)
    else:
        logging.info(f"User {user_id} has NO interactions — using unsupervised similarity on music features")

        music_columns = [col for col in features_encoded.columns if (
            col.startswith('genres') or col.startswith('artists') or col.startswith('tracks')
        )]

        if not music_columns:
            logging.warning("Нет музыкальных признаков для рекомендаций.")
            return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

        user_vec = features_encoded.loc[features_encoded['user_id'] == user_id, music_columns].values

        others = features_encoded[features_encoded['user_id'] != user_id].copy()
        if others.empty:
            logging.warning("Нет других пользователей.")
            return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

        others_vec = others[music_columns].values

        if others_vec.shape[0] == 0:
            logging.warning("Нет векторов других пользователей.")
            return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

        sims = cosine_similarity(user_vec, others_vec)[0]

        filtered = []
        user_lat = features_encoded.loc[features_encoded['user_id'] == user_id, 'latitude'].iloc[0]
        user_lon = features_encoded.loc[features_encoded['user_id'] == user_id, 'longitude'].iloc[0]

        for idx, target_id in enumerate(others['user_id']):
            lat = others.iloc[idx]['latitude']
            lon = others.iloc[idx]['longitude']
            dist = calculate_distance(user_lat, user_lon, lat, lon)
            if dist <= max_distance_km:
                filtered.append((target_id, sims[idx]))

        if not filtered:
            logging.warning("Не найдено пользователей в пределах максимальной дистанции.")
            return pd.DataFrame(columns=['user_id', 'target_user_id', 'score'])

        filtered_sorted = sorted(filtered, key=lambda x: x[1], reverse=True)[:top_n]

        results = pd.DataFrame({
            'user_id': user_id,
            'target_user_id': [x[0] for x in filtered_sorted],
            'score': [x[1] for x in filtered_sorted]
        })
        return results


def predict(model, features_df, interactions_df, user_id, top_n=N, max_distance_km=MAX_DISTANCE_KM):
    user_interactions = interactions_df[interactions_df['user_id'] == user_id]
    features_encoded, _ = preprocess_features(features_df)

    if user_id not in features_encoded['user_id'].values:
        logging.error(f"User ID {user_id} not found in features")
        return pd.DataFrame(columns=['user_id', 'target_user_id', 'score', 'distance'])

    if not user_interactions.empty:
        logging.info(f"User {user_id} имеет взаимодействия — используем supervised модель.")
        df = predict_matches(model, features_df, user_id, top_n, max_distance_km)
        # Для supervised добавим вычисление расстояния (если надо)
        if not df.empty:
            user_lat = features_encoded.loc[features_encoded['user_id'] == user_id, 'latitude'].iloc[0]
            user_lon = features_encoded.loc[features_encoded['user_id'] == user_id, 'longitude'].iloc[0]
            distances = []
            for target_id in df['target_user_id']:
                lat = features_encoded.loc[features_encoded['user_id'] == target_id, 'latitude'].iloc[0]
                lon = features_encoded.loc[features_encoded['user_id'] == target_id, 'longitude'].iloc[0]
                distances.append(calculate_distance(user_lat, user_lon, lat, lon))
            df['distance'] = distances
        else:
            df['distance'] = []
        return df

    else:
        logging.info(f"User {user_id} не имеет взаимодействий — используем unsupervised метод Jaccard.")

        music_cols = [col for col in features_encoded.columns
                      if col not in ['user_id', 'age', 'latitude', 'longitude']
                      and not col.startswith(('city_', 'gender_', 'status_', 'goal_'))]

        user_vec = features_encoded[features_encoded['user_id'] == user_id][music_cols].values[0]
        others = features_encoded[features_encoded['user_id'] != user_id].copy()

        if others.empty:
            logging.warning("Нет других пользователей для рекомендации.")
            return pd.DataFrame(columns=['user_id', 'target_user_id', 'score', 'distance'])

        sims = []
        user_lat = features_encoded.loc[features_encoded['user_id'] == user_id, 'latitude'].iloc[0]
        user_lon = features_encoded.loc[features_encoded['user_id'] == user_id, 'longitude'].iloc[0]

        for idx, target_id in enumerate(others['user_id']):
            other_vec = others.iloc[idx][music_cols].values

            sim = jaccard_score(user_vec, other_vec)
            lat = others.iloc[idx]['latitude']
            lon = others.iloc[idx]['longitude']
            dist = calculate_distance(user_lat, user_lon, lat, lon)

            sims.append({
                'target_user_id': target_id,
                'score': sim,
                'distance': dist
            })

        sims_in_distance = [s for s in sims if s['distance'] <= max_distance_km]

        if not sims_in_distance:
            logging.warning("Не найдено пользователей в пределах дистанции")
            sims_sorted = []
        else:
            if all(s['score'] == 0 for s in sims_in_distance):
                logging.warning("Все Jaccard сходства равны 0. Используем ближайших пользователей.")
                sims_sorted = sorted(sims_in_distance, key=lambda x: x['distance'])[:top_n]
            else:
                sims_sorted = sorted(sims_in_distance, key=lambda x: x['score'], reverse=True)[:top_n]

        return pd.DataFrame({
            'user_id': user_id,
            'target_user_id': [s['target_user_id'] for s in sims_sorted],
            'score': [s['score'] for s in sims_sorted],
            'distance': [s['distance'] for s in sims_sorted]
        })