from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.test_features_data import features_data
from src.models import Base, User, MusicProfile, Genre, Artist, Track, Gender, Status, MatchIntent

GENDER_MAP = {
    "male": Gender.Male,
    "female": Gender.Female
}
STATUS_MAP = {
    "single": Status.Single,
    "taken": Status.Taken,
    "complicated": Status.Complicated,
    "open": Status.Open
}
GOAL_MAP = {
    "relationship": MatchIntent.Relationship,
    "casual": MatchIntent.Casual,
    "friendship": MatchIntent.Friendship,
    "chat": MatchIntent.Chat
}

def get_or_create(session, model, name_field, name_value):
    instance = session.query(model).filter(getattr(model, name_field) == name_value).first()
    if instance:
        return instance
    instance = model(**{name_field: name_value})
    session.add(instance)
    session.flush()
    return instance

def create_test_db():
    engine = create_engine("sqlite:///test.db", echo=True)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine)
    session = Session()

    for item in features_data:
        user = User(
            Id=item["user_id"],
            Latitude=item["latitude"],
            Longitude=item["longitude"],
            City=item["city"],
            Age=item["age"],
            Gender=GENDER_MAP[item["gender"].lower()],
            Status=STATUS_MAP[item["status"].lower()],
            MatchIntent=GOAL_MAP[item["goal"].lower()]
        )
        session.add(user)
        session.flush()

        profile = MusicProfile()
        profile.User = user

        # Genres
        for genre_name in item["genres"].split(";"):
            genre = get_or_create(session, Genre, "Name", genre_name.strip())
            profile.Genres.append(genre)

        # Artists
        for artist_name in item["artists"].split(";"):
            artist = get_or_create(session, Artist, "Name", artist_name.strip())
            profile.TopArtists.append(artist)

        # Tracks
        for track_title in item["tracks"].split(";"):
            track = get_or_create(session, Track, "Title", track_title.strip())
            profile.TopTracks.append(track)

        session.add(profile)

    session.commit()
    session.close()

if __name__ == "__main__":
    create_test_db()