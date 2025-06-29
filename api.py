import logging
import os
import pickle
import uuid
from contextlib import asynccontextmanager

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config import N, MODEL_PATH, GUID_MAPPING_PATH, DATABASE_URL, MAX_DISTANCE_KM, SQL_DATABASE_URL
from src.models import User
from src.predict import predict

logging.basicConfig(level=logging.INFO, format='%(levelname)s:     %(message)s')

_features_df = None
_interactions_df = None
_model = None
_guid_to_int = None
_int_to_guid = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _features_df, _interactions_df, _model, _guid_to_int, _int_to_guid
    logging.info("Starting VibeMatch ML API")

    try:
        engine = create_engine(SQL_DATABASE_URL)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        session = SessionLocal()

        logging.info("Loading users from database")
        try:
            users = session.query(User).all()
        except Exception as e:
            logging.error(f"Failed to load users from database: {e}")
            raise

        _guid_to_int = {}
        _int_to_guid = {}
        features_data = []
        for idx, user in enumerate(users):
            guid = str(user.Id)
            _guid_to_int[guid] = idx
            _int_to_guid[idx] = guid

            genres = []
            artists = []
            tracks = []
            if user.MusicProfile:
                genres = [g.Name for g in user.MusicProfile.Genres]
                artists = [a.Name for a in user.MusicProfile.TopArtists]
                tracks = [t.Title for t in user.MusicProfile.TopTracks]

            features_data.append({
                'user_id': idx,
                'genres': ';'.join(genres),
                'artists': ';'.join(artists),
                'tracks': ';'.join(tracks),
                'city': user.City or '',
                'latitude': user.Latitude,
                'longitude': user.Longitude,
                'gender': user.Gender.value if user.Gender else None,
                'age': user.Age,
                'status': user.Status.value if user.Status else None,
                'goal': user.MatchIntent.value if user.MatchIntent else None
            })

        _features_df = pd.DataFrame(features_data)
        logging.info(f"Loaded {_features_df.shape[0]} users into features dataframe")

        try:
            with open(GUID_MAPPING_PATH, 'wb') as f:
                pickle.dump({'guid_to_int': _guid_to_int, 'int_to_guid': _int_to_guid}, f)
        except Exception as e:
            logging.error(f"Failed to write GUID mapping file: {e}")
            raise

        interactions_path = './data/interactions.csv'
        try:
            if os.path.exists(interactions_path):
                _interactions_df = pd.read_csv(interactions_path)
                logging.info(f"Loaded {_interactions_df.shape[0]} interactions")
            else:
                _interactions_df = pd.DataFrame(columns=["user_id", "target_user_id", "liked"])
                logging.warning("Interactions file not found, using empty dataframe")
        except Exception as e:
            logging.error(f"Failed to load interactions file: {e}")
            raise

        if not os.path.exists(MODEL_PATH):
            logging.warning(
                f"Model file {MODEL_PATH} not found. Model will be initialized as None. "
                "Training is required before usage."
            )
            _model = None
        else:
            try:
                logging.info("Loading model from file")
                _model = lgb.Booster(model_file=MODEL_PATH)
            except Exception as e:
                logging.error(f"Failed to load model from {MODEL_PATH}: {e}")
                _model = None

        yield

        session.close()
        engine.dispose()

    except Exception as e:
        logging.error(f"Failed to initialize API: {e}")
        raise


app = FastAPI(title="VibeMatch ML API", lifespan=lifespan)


class MatchResponse(BaseModel):
    id: str
    score: float
    distance: int


@app.get("/api/matches", response_model=list[MatchResponse])
async def get_matches(user_id: str, distance_km: int = MAX_DISTANCE_KM):
    user_id_int = _guid_to_int.get(user_id)
    if user_id_int is None:
        logging.error(f"User ID {user_id} not found in GUID mapping")
        raise HTTPException(status_code=404, detail=f"User ID {user_id} not found")

    logging.info(f"Predicting matches for user {user_id} (int: {user_id_int}) with max distance {distance_km} km")

    try:
        predictions = predict(
            model=_model,
            features_df=_features_df,
            interactions_df=_interactions_df,
            user_id=user_id_int,
            top_n=N,
            max_distance_km=distance_km
        )
    except Exception as e:
        logging.error(f"Prediction failed for user {user_id}: {e}")
        raise HTTPException(status_code=500, detail="Prediction error")

    if predictions.empty:
        logging.warning(f"No matches found for user {user_id}")
        return []

    matches = [
        MatchResponse(
            id=_int_to_guid.get(row['target_user_id'], str(uuid.uuid4())),
            score=row['score'],
            distance=round(row['distance'], 0)
        )
        for _, row in predictions.iterrows()
    ]

    logging.info(f"Returning {len(matches)} matches for user {user_id}")
    return matches