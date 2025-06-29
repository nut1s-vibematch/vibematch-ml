import logging

import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format='%(message)s')


def train_model(pair_df, params):
    if pair_df.empty:
        logging.warning("pair_df пустой. Обучение модели пропущено.")
        return None

    required_cols = {'user_id', 'target_user_id', 'liked'}
    if not required_cols.issubset(pair_df.columns):
        missing = required_cols - set(pair_df.columns)
        raise ValueError(f"В pair_df отсутствуют колонки: {missing}")

    x = pair_df.drop(['user_id', 'target_user_id', 'liked'], axis=1)
    y = pair_df['liked']

    train_data = lgb.Dataset(x, label=y)

    model = lgb.train(params, train_data, num_boost_round=100, callbacks=[lgb.log_evaluation(period=10)])
    return model