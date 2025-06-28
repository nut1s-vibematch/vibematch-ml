from src.config import MODEL_PARAMS, TOP_N
from src.data_processing import load_data
from src.feature_engineering import create_pair_features
from src.model import train_model, predict_matches


def main():
    features_df, interactions_df = load_data('data/features.csv', 'data/interactions.csv')

    pair_df = create_pair_features(features_df, interactions_df)

    model = train_model(pair_df, MODEL_PARAMS)

    predictions = predict_matches(model, features_df, TOP_N)

    predictions.to_csv('predictions.csv', index=False)
    print("Предсказания сохранены в predictions.csv")


if __name__ == "__main__":
    main()