import pandas as pd
import numpy as np
from geopy.distance import geodesic
from scipy.stats import skew, kurtosis

INTERACTIONS_FILE = "data/interactions.csv"
FEATURES_FILE = "data/features.csv"

MIN_INTERACTIONS = 1000
MIN_USERS = 100
LIKE_RATE_MIN = 0.2
LIKE_RATE_MAX = 0.8
AGE_SKEW_THRESHOLD = 1.0
AGE_KURT_THRESHOLD = 3.0
GENDER_BALANCE_MIN = 0.2
MAX_MEAN_DISTANCE = 3000
MIN_DENSITY = 0.001


def main():
    df_features = pd.read_csv(FEATURES_FILE)
    df_interactions = pd.read_csv(INTERACTIONS_FILE)

    print("✅ Данные загружены")

    criteria = []

    invalid_users = set(df_interactions["user_id"]) - set(df_features["user_id"])
    invalid_targets = set(df_interactions["target_user_id"]) - set(df_features["user_id"])
    if invalid_users or invalid_targets:
        criteria.append("Некорректные user_id в interactions")

    if len(df_interactions) < MIN_INTERACTIONS:
        criteria.append(f"Слишком мало взаимодействий (<{MIN_INTERACTIONS})")
    if df_features["user_id"].nunique() < MIN_USERS:
        criteria.append(f"Слишком мало уникальных пользователей (<{MIN_USERS})")

    like_rate = df_interactions["liked"].mean()
    if like_rate < LIKE_RATE_MIN or like_rate > LIKE_RATE_MAX:
        criteria.append(f"Слишком дисбалансированные классы лайков (like_rate={like_rate:.2f}, норма [{LIKE_RATE_MIN}, {LIKE_RATE_MAX}])")

    age_skew = skew(df_features["age"])
    age_kurt = kurtosis(df_features["age"])
    if abs(age_skew) > AGE_SKEW_THRESHOLD:
        criteria.append(f"Сильная асимметрия распределения возраста (skew={age_skew:.2f}, порог ±{AGE_SKEW_THRESHOLD})")
    if age_kurt > AGE_KURT_THRESHOLD:
        criteria.append(f"Слишком вытянутое распределение возраста (kurtosis={age_kurt:.2f}, порог ≤{AGE_KURT_THRESHOLD})")

    gender_counts = df_features["gender"].value_counts(normalize=True)
    male_p = gender_counts.get("Male", 0)
    female_p = gender_counts.get("Female", 0)
    if min(male_p, female_p) < GENDER_BALANCE_MIN:
        criteria.append(f"Сильный дисбаланс полов (минимум половины ≥{GENDER_BALANCE_MIN:.2f})")

    distances = []
    sample_size = min(500, len(df_interactions))
    for _, row in df_interactions.sample(sample_size).iterrows():
        u = df_features[df_features["user_id"] == row["user_id"]].iloc[0]
        t = df_features[df_features["user_id"] == row["target_user_id"]].iloc[0]
        coord_u = (u["latitude"], u["longitude"])
        coord_t = (t["latitude"], t["longitude"])
        dist_km = geodesic(coord_u, coord_t).km
        distances.append(dist_km)
    distances = np.array(distances)

    if np.mean(distances) > MAX_MEAN_DISTANCE:
        criteria.append(f"Среднее расстояние слишком большое (> {MAX_MEAN_DISTANCE} км)")

    n_users = df_features["user_id"].nunique()
    density = len(df_interactions) / (n_users ** 2)
    if density < MIN_DENSITY:
        criteria.append(f"Слишком низкая плотность взаимодействий (<{MIN_DENSITY:.5f})")

    print("\n📊 Основные характеристики датасета (релевантные значения в скобках):")
    print(f" - Кол-во пользователей: {n_users} (≥ {MIN_USERS})")
    print(f" - Кол-во взаимодействий: {len(df_interactions)} (≥ {MIN_INTERACTIONS})")
    print(f" - Доля лайков (like_rate): {like_rate:.3f} (от {LIKE_RATE_MIN} до {LIKE_RATE_MAX})")
    print(f" - Возраст: среднее = {df_features['age'].mean():.2f}, медиана = {df_features['age'].median():.2f}, "
          f"skew = {age_skew:.2f} (±{AGE_SKEW_THRESHOLD}), kurtosis = {age_kurt:.2f} (≤{AGE_KURT_THRESHOLD})")
    print(f" - Распределение по полу: Male = {male_p:.2f}, Female = {female_p:.2f} (минимум ≥ {GENDER_BALANCE_MIN:.2f})")
    print(f" - Среднее гео-расстояние между пользователями: {np.mean(distances):.2f} км (≤ {MAX_MEAN_DISTANCE} км)")
    print(f" - Плотность взаимодействий: {density:.5f} (≥ {MIN_DENSITY})")

    print("\n📋 Результаты оценки датасета:\n")
    if criteria:
        for c in criteria:
            print(f"⚠️ {c}")
        print("\n❌ Dataset is NOT NORMAL")
    else:
        print("✅ Dataset is NORMAL")


if __name__ == "__main__":
    main()