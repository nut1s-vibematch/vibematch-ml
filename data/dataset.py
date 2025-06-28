import pandas as pd
import random
import numpy as np
from geopy.distance import geodesic

num_users = 200
genres = ['rock', 'pop', 'jazz', 'classical', 'hiphop']
artists = [f'artist_{i}' for i in range(1, 51)]
tracks = [f'track_{i}' for i in range(1, 101)]
cities = {
    'Moscow': (55.7558, 37.6173),
    'Saint-Peterburg': (59.9343, 30.3351),
    'Novosibirsk': (55.0084, 82.9357),
    'Kazan': (55.8304, 49.0661)
}
genders = ['Male', 'Female']
statuses = ['Single', 'Taken', 'Open', 'Complicated']
goals = ['Friendship', 'Relationship', 'Casual', 'Chat']

random.seed(42)
np.random.seed(42)

features = []
user_profiles = {}

for user_id in range(num_users):
    user_genres = random.sample(genres, k=2)
    user_artists = random.sample(artists, k=3)
    user_tracks = random.sample(tracks, k=3)
    city = random.choice(list(cities.keys()))
    base_lat, base_lon = cities[city]
    latitude = base_lat + random.uniform(-0.02, 0.02)
    longitude = base_lon + random.uniform(-0.02, 0.02)
    gender = random.choice(genders)
    age = random.randint(18, 50)
    status = random.choice(statuses)
    goal = random.choice(goals)

    features.append({
        'user_id': user_id,
        'genres': ';'.join(user_genres),
        'artists': ';'.join(user_artists),
        'tracks': ';'.join(user_tracks),
        'city': city,
        'latitude': latitude,
        'longitude': longitude,
        'gender': gender,
        'age': age,
        'status': status,
        'goal': goal
    })

    user_profiles[user_id] = {
        'genres': set(user_genres),
        'artists': set(user_artists),
        'tracks': set(user_tracks),
        'coords': (latitude, longitude),
        'gender': gender,
        'age': age,
        'status': status,
        'goal': goal
    }

df_features = pd.DataFrame(features)
df_features.to_csv('data/features.csv', index=False)

interactions = []

for user_id in range(num_users):
    num_interactions = np.random.poisson(lam=8)
    if num_interactions == 0:
        continue

    possible_targets = [i for i in range(num_users) if i != user_id]
    target_ids = random.sample(possible_targets, k=min(len(possible_targets), num_interactions))

    for target_id in target_ids:
        u = user_profiles[user_id]
        t = user_profiles[target_id]

        genres_common = len(u['genres'] & t['genres'])
        genre_score = 0.1 * genres_common

        artists_common = len(u['artists'] & t['artists'])
        artist_score = 0.1 * artists_common

        tracks_common = len(u['tracks'] & t['tracks'])
        track_score = 0.1 * tracks_common

        distance_km = geodesic(u['coords'], t['coords']).km
        if distance_km < 20:
            geo_score = 0.2
        elif distance_km < 100:
            geo_score = 0.1
        else:
            geo_score = 0

        if u['gender'] != t['gender']:
            gender_score = 0.2
        else:
            gender_score = 0

        age_diff = abs(u['age'] - t['age'])
        if age_diff <= 5:
            age_score = 0.2
        elif age_diff <= 10:
            age_score = 0.1
        else:
            age_score = 0

        if t['status'] == 'Single':
            status_score = 0.1
        elif t['status'] == 'Open':
            status_score = 0.05
        elif t['status'] == 'Taken':
            status_score = -0.05
        elif t['status'] == 'Complicated':
            status_score = 0.0
        else:
            status_score = 0

        if u['goal'] == t['goal']:
            goal_score = 0.1
        else:
            goal_score = 0

        prob_like = (
                0.1
                + genre_score
                + artist_score
                + track_score
                + geo_score
                + gender_score
                + age_score
                + status_score
                + goal_score
        )
        prob_like = min(max(prob_like, 0.05), 0.95)

        liked = np.random.choice([0, 1], p=[1 - prob_like, prob_like])

        interactions.append({
            'user_id': user_id,
            'target_user_id': target_id,
            'liked': liked
        })

df_interactions = pd.DataFrame(interactions)
df_interactions.to_csv('data/interactions.csv', index=False)

print("✅ Датасет с фиктивными даннами создан!")