MODEL_PATH = './models/model.txt'
FEATURES_PATH = './data/features.csv'
INTERACTIONS_PATH = './data/interactions.csv'
PREDICTIONS_PATH = './data/predictions.csv'
GUID_MAPPING_PATH = './data/mapping.csv'
DATABASE_URL = 'postgresql://vibematch_dev_user:supersecurepassword@vibematch.orexi4.ru:5433/vibematch_dev_db'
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