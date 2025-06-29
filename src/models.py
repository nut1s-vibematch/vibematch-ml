from sqlalchemy import Column, Integer, String, Float, Enum, ForeignKey, Table
from sqlalchemy.orm import relationship, declarative_base
import enum

Base = declarative_base()


class Gender(enum.Enum):
    Male = "Male"
    Female = "Female"


class Status(enum.Enum):
    Single = "Single"
    Taken = "Taken"
    Open = "Open"
    Complicated = "Complicated"


class MatchIntent(enum.Enum):
    Friendship = "Friendship"
    Relationship = "Relationship"
    Casual = "Casual"
    Chat = "Chat"


music_profile_genres = Table(
    'MusicProfileGenre',
    Base.metadata,
    Column('MusicProfileId', Integer, ForeignKey('MusicProfiles.Id'), primary_key=True),
    Column('GenreId', Integer, ForeignKey('Genres.Id'), primary_key=True)
)

music_profile_artists = Table(
    'MusicProfileArtist',
    Base.metadata,
    Column('MusicProfileId', Integer, ForeignKey('MusicProfiles.Id'), primary_key=True),
    Column('ArtistId', Integer, ForeignKey('Artists.Id'), primary_key=True)
)

music_profile_tracks = Table(
    'MusicProfileTrack',
    Base.metadata,
    Column('MusicProfileId', Integer, ForeignKey('MusicProfiles.Id'), primary_key=True),
    Column('TrackId', Integer, ForeignKey('Tracks.Id'), primary_key=True)
)


class User(Base):
    __tablename__ = 'Users'

    Id = Column(String(36), primary_key=True)
    Latitude = Column(Float, nullable=False)
    Longitude = Column(Float, nullable=False)
    City = Column(String(128))
    Age = Column(Integer)
    Gender = Column(Enum(Gender))
    Status = Column(Enum(Status))
    MatchIntent = Column(Enum(MatchIntent))

    MusicProfile = relationship("MusicProfile", back_populates="User", uselist=False)


class MusicProfile(Base):
    __tablename__ = 'MusicProfiles'

    Id = Column(Integer, primary_key=True)
    UserId = Column(Integer, ForeignKey('Users.Id'), nullable=False)

    User = relationship("User", back_populates="MusicProfile")
    Genres = relationship("Genre", secondary=music_profile_genres, back_populates="Profiles")
    TopArtists = relationship("Artist", secondary=music_profile_artists, back_populates="Profiles")
    TopTracks = relationship("Track", secondary=music_profile_tracks, back_populates="Profiles")


class Genre(Base):
    __tablename__ = 'Genres'

    Id = Column(Integer, primary_key=True)
    Name = Column(String, nullable=False)

    Profiles = relationship("MusicProfile", secondary=music_profile_genres, back_populates="Genres")


class Artist(Base):
    __tablename__ = 'Artists'

    Id = Column(Integer, primary_key=True)
    Name = Column(String, nullable=False)

    Profiles = relationship("MusicProfile", secondary=music_profile_artists, back_populates="TopArtists")


class Track(Base):
    __tablename__ = 'Tracks'

    Id = Column(Integer, primary_key=True)
    Title = Column(String, nullable=False)

    Profiles = relationship("MusicProfile", secondary=music_profile_tracks, back_populates="TopTracks")