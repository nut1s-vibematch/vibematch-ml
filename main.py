import os
import argparse
import logging
import lightgbm as lgb
import pandas as pd

from src.config import MODEL_PARAMS, N, MAX_DISTANCE_KM, MODEL_PATH, FEATURES_PATH, INTERACTIONS_PATH, \
    PREDICTIONS_PATH
from src.data_processing import load_data
from src.feature_engineering import create_pair_features
from src.train import train_model
from src.predict import predict

logging.basicConfig(level=logging.INFO, format='%(message)s')


def main(user_id):
    """
    Main function to train a model and predict matches for a single user.
    Parameters:
    - user_id: ID of the user for prediction (required)
    """
    logging.info("Starting...")

    logging.info("Loading data...")
    features_df, interactions_df = load_data(FEATURES_PATH, INTERACTIONS_PATH)

    expected_cols = ["user_id", "target_user_id", "liked"]
    if interactions_df is None or interactions_df.empty:
        logging.warning("Interactions dataframe is empty or not loaded. Creating empty fallback dataframe.")
        interactions_df = pd.DataFrame(columns=expected_cols)
    else:
        actual_cols = set(interactions_df.columns)
        missing_cols = set(expected_cols) - actual_cols
        if missing_cols:
            raise ValueError(
                f"Interactions dataframe missing columns: {missing_cols}"
            )
        logging.info("Interactions dataframe loaded successfully with expected columns.")

    pair_df = create_pair_features(features_df, interactions_df)

    if os.path.exists(MODEL_PATH):
        logging.info("Loading model from file...")
        model = lgb.Booster(model_file=MODEL_PATH)
    else:
        logging.info("Training model")
        model = train_model(pair_df, MODEL_PARAMS)
        if model is not None:
            model.save_model(MODEL_PATH)
            logging.info(f"Model saved to {MODEL_PATH}")
        else:
            logging.warning("Модель не обучена, т.к. нет данных для обучения")

    predictions = predict(
        model=model,
        features_df=features_df,
        interactions_df=interactions_df,
        user_id=user_id,
        top_n=N,
        max_distance_km=MAX_DISTANCE_KM
    )

    logging.info(f"Получено предсказаний: {len(predictions)}")
    if predictions.empty:
        logging.warning("Предсказания пусты, ничего не сохраняем.")
    else:
        os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
        predictions.to_csv(PREDICTIONS_PATH, index=False)
        logging.info(f"Predictions saved to {PREDICTIONS_PATH}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict matches for a single user")
    parser.add_argument('--user_id', type=int, required=True, help='User ID for prediction')
    args = parser.parse_args()
    main(user_id=args.user_id)