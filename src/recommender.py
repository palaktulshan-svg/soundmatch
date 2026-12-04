from __future__ import annotations

from ast import literal_eval
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SONG_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"
GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"

AUDIO_FEATURES = [
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "liveness", "loudness", "tempo"
]

FEATURE_WEIGHTS = {
    "danceability": 2.0,
    "energy": 2.0,
    "valence": 1.5,
    "acousticness": 1.0,
    "instrumentalness": 0.5,
    "speechiness": 1.0,
    "liveness": 1.0,
    "loudness": 1.0,
    "tempo": 1.5,
}

AUDIO_WEIGHT = 0.70
GENRE_WEIGHT = 0.30
MAX_PER_ARTIST = 2


def _parse_list(value):
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    try:
        parsed = literal_eval(str(value))
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


def _artist_key(value):
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


class SongRecommender:
    """Loads the Spotify dataset once and serves hybrid recommendations."""

    def __init__(self):
        if not SONG_PATH.exists():
            raise FileNotFoundError(f"Song dataset not found: {SONG_PATH}")
        if not GENRE_PATH.exists():
            raise FileNotFoundError(f"Artist genre dataset not found: {GENRE_PATH}")

        self.df = pd.read_csv(SONG_PATH)
        required = {"name", "artists", *AUDIO_FEATURES}
        missing = required.difference(self.df.columns)
        if missing:
            raise ValueError(f"selected_tracks.csv is missing columns: {sorted(missing)}")

        self.df = self.df.dropna(subset=["name", "artists"] + AUDIO_FEATURES).reset_index(drop=True)
        self.artist_lists = self.df["artists"].apply(_parse_list)
        self.artist_keys = [
            {_artist_key(a) for a in artists if str(a).strip()}
            for artists in self.artist_lists
        ]
        self.name_keys = self.df["name"].astype(str).str.strip().str.casefold()

        genre_df = pd.read_csv(GENRE_PATH)
        if not {"artists", "genres"}.issubset(genre_df.columns):
            raise ValueError("data_w_genres.csv must contain 'artists' and 'genres'.")

        genre_map = {}
        for row in genre_df[["artists", "genres"]].itertuples(index=False, name=None):
            artist, genres = row
            if pd.notna(artist):
                genre_map[_artist_key(artist)] = _parse_list(genres)

        song_genres = []
        for artists in self.artist_lists:
            # Keep the original project's primary-artist mapping convention.
            primary = _artist_key(artists[0]) if artists else ""
            song_genres.append(sorted(set(genre_map.get(primary, []))))

        frequency = {}
        for genres in song_genres:
            for genre in genres:
                frequency[genre] = frequency.get(genre, 0) + 1

        common_genres = {g for g, count in frequency.items() if count >= 10}
        self.song_genres = [
            [g for g in genres if g in common_genres] for genres in song_genres
        ]

        self.mlb = MultiLabelBinarizer(sparse_output=True)
        self.genre_matrix = self.mlb.fit_transform(self.song_genres).tocsr()

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(self.df[AUDIO_FEATURES].astype(np.float32))
        weights = np.array([FEATURE_WEIGHTS[f] for f in AUDIO_FEATURES], dtype=np.float32)
        self.audio_matrix = np.asarray(scaled * weights, dtype=np.float32)

    def search_song(self, song_name: str, artist_name: str):
        name = str(song_name).strip().casefold()
        artist = _artist_key(artist_name)
        mask = self.name_keys.eq(name).to_numpy()
        matches = [
            i for i, found in enumerate(mask)
            if found and artist in self.artist_keys[i]
        ]
        return matches

    def recommend(self, song_name: str, artist_name: str, n: int = 5) -> pd.DataFrame:
        if not isinstance(n, int) or not 1 <= n <= 20:
            raise ValueError("Number of recommendations must be between 1 and 20.")

        matches = self.search_song(song_name, artist_name)
        if not matches:
            raise ValueError(
                f"Couldn't find '{song_name}' by '{artist_name}' in this dataset. "
                "Check the spelling or try another track."
            )

        target = matches[0]
        query_audio = self.audio_matrix[target].reshape(1, -1)
        audio_scores = cosine_similarity(query_audio, self.audio_matrix).ravel()

        query_genre = self.genre_matrix[target]
        if query_genre.nnz:
            genre_scores = cosine_similarity(query_genre, self.genre_matrix).ravel()
        else:
            genre_scores = np.zeros(len(self.df), dtype=np.float32)

        # Use the actual cosine scores (not artificial rank scores), so genre
        # similarity can influence the ordering across the full catalogue.
        combined = AUDIO_WEIGHT * audio_scores + GENRE_WEIGHT * genre_scores

        selected_artists = self.artist_keys[target]
        order = np.argsort(combined)[::-1]

        results = []
        seen = set()
        artist_counts = {}

        for idx in order:
            if idx == target:
                continue
            candidate_artists = self.artist_keys[idx]
            if not candidate_artists or selected_artists.intersection(candidate_artists):
                continue

            title = str(self.df.iloc[idx]["name"])
            artist_text = str(self.df.iloc[idx]["artists"])
            song_key = (title.strip().casefold(), tuple(sorted(candidate_artists)))
            if song_key in seen:
                continue
            if any(artist_counts.get(a, 0) >= MAX_PER_ARTIST for a in candidate_artists):
                continue

            seen.add(song_key)
            for artist in candidate_artists:
                artist_counts[artist] = artist_counts.get(artist, 0) + 1

            has_genre = bool(self.song_genres[idx]) and bool(self.song_genres[target])
            results.append({
                "Song": title,
                "Artist": artist_text,
                "Genres": ", ".join(self.song_genres[idx]) if self.song_genres[idx] else "Not available",
                "Audio similarity": float(audio_scores[idx]),
                "Genre similarity": float(genre_scores[idx]) if has_genre else None,
                "Hybrid score": float(combined[idx]),
            })
            if len(results) >= n:
                break

        return pd.DataFrame(results)

    def find_matches(self, query: str, limit: int = 8) -> list[dict]:
        """Return title/artist suggestions for a simple search box."""
        q = str(query).strip().casefold()
        if len(q) < 2:
            return []
        mask = self.name_keys.str.contains(q, regex=False, na=False)
        indices = np.flatnonzero(mask.to_numpy())[:limit]
        return [
            {"song": str(self.df.iloc[i]["name"]), "artist": str(self.df.iloc[i]["artists"])}
            for i in indices
        ]
