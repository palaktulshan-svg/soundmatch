import pandas as pd
import numpy as np

from pathlib import Path
from ast import literal_eval

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity

# Import the existing audio model.
# Run this file from the project root with:
# python src/hybrid_model.py
from knn_model import df, X_weighted


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"

AUDIO_WEIGHT = 0.90
GENRE_WEIGHT = 0.10
MAX_SONGS_PER_ARTIST = 2


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def parse_list(value):
    """Convert a string representation of a Python list into a list."""
    if isinstance(value, list):
        return value

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    try:
        parsed_value = literal_eval(value)
        return parsed_value if isinstance(parsed_value, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


def normalize_artist(artist):
    """Create a consistent lookup key for an artist name."""
    return str(artist).strip().casefold()


def load_artist_genres():
    """Load the artist-to-genre mapping from data_w_genres.csv."""
    if not GENRE_PATH.exists():
        raise FileNotFoundError(
            f"Genre dataset was not found at: {GENRE_PATH}"
        )

    genre_df = pd.read_csv(GENRE_PATH)

    required_columns = {"artists", "genres"}
    if not required_columns.issubset(genre_df.columns):
        raise ValueError(
            "data_w_genres.csv must contain 'artists' and 'genres' columns."
        )

    genre_df["genres"] = genre_df["genres"].apply(parse_list)

    artist_genre_map = {
        normalize_artist(row["artists"]): row["genres"]
        for _, row in genre_df.iterrows()
        if pd.notna(row["artists"])
    }

    return genre_df, artist_genre_map


def parse_artists(value):
    """Parse the artists column from the song dataset."""
    return parse_list(value)


# ==================================================
# 3. LOAD GENRE DATA AND MAP PRIMARY ARTIST GENRES
# ==================================================

genre_df, artist_genre_map = load_artist_genres()

artist_lists = df["artists"].apply(parse_artists)


def get_song_genres(artists):
    """
    Assign genres using only the primary artist.
    Featured artists are intentionally not used.
    """
    if not artists:
        return []

    primary_artist = artists[0]
    genres = artist_genre_map.get(normalize_artist(primary_artist), [])

    return sorted(set(genres))


songs_genres = artist_lists.apply(get_song_genres)


# ==================================================
# 4. FILTER RARE GENRES
# ==================================================

genre_frequency = {}

for genres in songs_genres:
    for genre in genres:
        genre_frequency[genre] = genre_frequency.get(genre, 0) + 1

# Keep genres that appear in at least 10 songs.
common_genres = {
    genre
    for genre, count in genre_frequency.items()
    if count >= 10
}

filtered_genres = songs_genres.apply(
    lambda genres: [genre for genre in genres if genre in common_genres]
)


# ==================================================
# 5. CREATE SPARSE GENRE MATRIX
# ==================================================

mlb = MultiLabelBinarizer(sparse_output=True)
genre_matrix = mlb.fit_transform(filtered_genres)

# Number of retained genre labels for each song.
genre_counts = np.diff(genre_matrix.indptr)


print("\nHYBRID MODEL INITIALIZED")
print("=" * 55)
print("Total songs:", len(df))
print("Audio feature dimensions:", X_weighted.shape[1])
print("Genre feature dimensions:", genre_matrix.shape[1])
print("Songs with genre information:", int(np.count_nonzero(genre_counts)))
print("Songs without genre information:", int(np.sum(genre_counts == 0)))
print("Audio weight:", AUDIO_WEIGHT)
print("Genre weight:", GENRE_WEIGHT)


# ==================================================
# 6. HYBRID RECOMMENDATION FUNCTION
# ==================================================

def recommend_hybrid(
    song_name,
    artist_name,
    top_n=5,
    audio_weight=AUDIO_WEIGHT,
    genre_weight=GENRE_WEIGHT,
    max_per_artist=MAX_SONGS_PER_ARTIST
):
    """
    Recommend songs using audio similarity and genre similarity.

    If a candidate has no genre metadata, its ranking falls back to
    audio similarity instead of excluding that candidate.

    Returns a list of dictionaries containing recommendation details.
    """

    # ----------------------------------------------
    # VALIDATE INPUTS
    # ----------------------------------------------

    if not np.isfinite(audio_weight) or not np.isfinite(genre_weight):
        print("Weights must be valid finite numbers.")
        return []

    if audio_weight < 0 or genre_weight < 0:
        print("Weights cannot be negative!")
        return []

    if not np.isclose(audio_weight + genre_weight, 1.0):
        print("Audio and genre weights must add up to 1!")
        return []

    if not isinstance(top_n, int) or top_n <= 0:
        print("top_n must be a positive integer!")
        return []

    if not isinstance(max_per_artist, int) or max_per_artist <= 0:
        print("max_per_artist must be a positive integer!")
        return []

    # ----------------------------------------------
    # FIND THE SELECTED SONG
    # ----------------------------------------------

    target_name = song_name.strip().casefold()
    target_artist = normalize_artist(artist_name)

    matching_indices = []

    for position in range(len(df)):
        current_name = str(df.iloc[position]["name"]).strip().casefold()
        current_artists = artist_lists.iloc[position]

        artist_keys = {
            normalize_artist(artist)
            for artist in current_artists
        }

        if current_name == target_name and target_artist in artist_keys:
            matching_indices.append(position)

    if not matching_indices:
        print(f"Song not found: {song_name} - {artist_name}")
        return []

    song_index = matching_indices[0]

    # ----------------------------------------------
    # AUDIO SIMILARITY
    # ----------------------------------------------

    query_audio = X_weighted[song_index].reshape(1, -1)

    audio_scores = cosine_similarity(
        query_audio,
        X_weighted
    ).flatten()

    # ----------------------------------------------
    # GENRE SIMILARITY
    # ----------------------------------------------

    query_genre = genre_matrix[song_index]

    if query_genre.nnz > 0:
        genre_scores = cosine_similarity(
            query_genre,
            genre_matrix
        ).flatten()
    else:
        genre_scores = np.zeros(len(df))

    
    
    # ----------------------------------------------
    # COMBINE SIMILARITY SCORES
    # ----------------------------------------------

    # Consider only the top 1000 songs by audio similarity.
    candidate_pool_size = min(1000, len(df))

    audio_candidate_indices = np.argpartition(
        audio_scores,
        -candidate_pool_size
    )[-candidate_pool_size:]

    # Sort candidates by audio similarity.
    audio_candidate_indices = audio_candidate_indices[
        np.argsort(audio_scores[audio_candidate_indices])[::-1]
    ]

    # Convert audio ranking into scores between 0 and 1.
    audio_rank_scores = np.zeros(len(df))

    for rank, index in enumerate(audio_candidate_indices):
        if candidate_pool_size > 1:
            audio_rank_scores[index] = (
                1 - rank / (candidate_pool_size - 1)
            )
        else:
            audio_rank_scores[index] = 1.0

    # Exclude songs outside the candidate pool.
    combined_scores = np.full(len(df), -1.0)

    # If genre information is unavailable for the selected song,
    # use audio-only recommendations.
    if genre_weight == 0 or query_genre.nnz == 0:

        combined_scores[audio_candidate_indices] = (
            audio_rank_scores[audio_candidate_indices]
        )

    else:

        # Audio similarity forms the base score.
        combined_scores[audio_candidate_indices] = (
            audio_weight * audio_rank_scores[audio_candidate_indices]
        )

        # Add a genre bonus only when the candidate has
        # retained genre information.
        has_genre = genre_counts[audio_candidate_indices] > 0

        candidates_with_genre = audio_candidate_indices[has_genre]

        combined_scores[candidates_with_genre] += (
            genre_weight * genre_scores[candidates_with_genre]
        )


    # ----------------------------------------------
    # DISPLAY THE SELECTED SONG
    # ----------------------------------------------

    selected_song = df.iloc[song_index]
    selected_artists = {
        normalize_artist(artist)
        for artist in artist_lists.iloc[song_index]
    }

    print("\nSelected Song:")
    print("Song:", selected_song["name"])
    print("Artist:", selected_song["artists"])
    print("Genres:", songs_genres.iloc[song_index])

    # ----------------------------------------------
    # RANK RECOMMENDATIONS
    # ----------------------------------------------

    sorted_indices = np.argsort(combined_scores)[::-1]

    recommendations = []
    seen_songs = set()
    artist_recommendation_counts = {}

    for index in sorted_indices:

        # Skip the selected song itself.
        if index == song_index:
            continue

        # Skip invalid scores.
        if not np.isfinite(combined_scores[index]) or combined_scores[index] < 0:
            continue

        candidate_artists_list = artist_lists.iloc[index]

        if not candidate_artists_list:
            continue

        candidate_artist_keys = {
            normalize_artist(artist)
            for artist in candidate_artists_list
        }

        # Do not recommend songs involving any of the selected song's artists.
        if selected_artists.intersection(candidate_artist_keys):
            continue

        candidate = df.iloc[index]

        # ------------------------------------------
        # AVOID DUPLICATE SONGS
        # ------------------------------------------

        song_key = (
            str(candidate["name"]).strip().casefold(),
            tuple(sorted(candidate_artist_keys))
        )

        if song_key in seen_songs:
            continue

        # ------------------------------------------
        # LIMIT RECOMMENDATIONS PER ARTIST
        # ------------------------------------------

        exceeds_artist_limit = any(
            artist_recommendation_counts.get(artist, 0) >= max_per_artist
            for artist in candidate_artist_keys
        )

        if exceeds_artist_limit:
            continue

        # Accept this recommendation.
        seen_songs.add(song_key)
        recommendations.append(index)

        # Count every credited artist on the recommended track.
        for artist in candidate_artist_keys:
            artist_recommendation_counts[artist] = (
                artist_recommendation_counts.get(artist, 0) + 1
            )

        if len(recommendations) == top_n:
            break

    # ----------------------------------------------
    # DISPLAY RECOMMENDATIONS
    # ----------------------------------------------

    print("\nHybrid Recommendations")
    print("=" * 55)

    if not recommendations:
        print("No recommendations found!")
        return []

    recommendation_details = []

    for rank, index in enumerate(recommendations, start=1):
        candidate = df.iloc[index]
        has_genre = genre_counts[index] > 0 and query_genre.nnz > 0

        details = {
            "rank": rank,
            "song": candidate["name"],
            "artists": candidate["artists"],
            "audio_similarity": float(audio_scores[index]),
            "genre_similarity": (
                float(genre_scores[index]) if has_genre else None
            ),
            "combined_similarity": float(combined_scores[index]),
            "genres": songs_genres.iloc[index],
            "genre_fallback": not has_genre
        }

        recommendation_details.append(details)

        print(f"\n{rank}. {candidate['name']}")
        print("Artist:", candidate["artists"])
        print("Audio Similarity:", round(audio_scores[index], 4))

        if has_genre:
            print("Genre Similarity:", round(genre_scores[index], 4))
        else:
            print("Genre Similarity: N/A (audio fallback)")

        print("Combined Similarity:", round(combined_scores[index], 4))
        print("Genres:", songs_genres.iloc[index])

    return recommendation_details


# ==================================================
# 7. GENRE MAPPING DIAGNOSTIC
# ==================================================

def check_genre_mapping():
    artists_to_check = [
        "Waka Flocka Flame",
        "Cap",
        "Ed Sheeran",
        "The Weeknd",
        "Billie Eilish",
        "Imagine Dragons"
    ]

    print("\n" + "=" * 65)
    print("ARTIST GENRE MAPPING DIAGNOSTIC")
    print("=" * 65)

    for artist in artists_to_check:
        print(f"\nArtist: {artist}")
        print("Mapped genres:", artist_genre_map.get(normalize_artist(artist)))

        matching_rows = genre_df[
            genre_df["artists"].astype(str).str.strip().str.casefold()
            == artist.casefold()
        ]

        print("Matching records:", len(matching_rows))


# ==================================================
# 8. TEST THE HYBRID MODEL
# ==================================================

if __name__ == "__main__":

    test_songs = [
        ("Shape of You", "Ed Sheeran"),
        ("Believer", "Imagine Dragons"),
        ("Blinding Lights", "The Weeknd"),
        ("Bad Guy", "Billie Eilish"),
        ("Perfect", "Ed Sheeran")
    ]

    configurations = [
        ("AUDIO ONLY", 1.0, 0.0),
        ("HYBRID 90:10", 0.90, 0.10)
    ]

    for song, artist in test_songs:
        for config_name, audio_w, genre_w in configurations:

            print("\n" + "=" * 70)
            print(f"TESTING: {song} - {artist}")
            print(f"CONFIGURATION: {config_name}")
            print("=" * 70)

            recommend_hybrid(
                song,
                artist,
                top_n=5,
                audio_weight=audio_w,
                genre_weight=genre_w,
                max_per_artist=2
            )

    check_genre_mapping()
