import os

from dotenv import load_dotenv

MODEL_PATH = './models/model.txt'
FEATURES_PATH = './data/features.csv'
INTERACTIONS_PATH = './data/interactions.csv'
PREDICTIONS_PATH = './data/predictions.csv'
GUID_MAPPING_PATH = './data/mapping.csv'

load_dotenv(dotenv_path="vibematch.env")

DATABASE_URL = os.getenv('DATABASE_URL')
SQL_DATABASE_URL = "sqlite:///./src/test.db"

MODEL_PARAMS = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 20,
    'learning_rate': 0.03,
    'feature_fraction': 0.8,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1
}

N = 5
MAX_DISTANCE_KM = 10