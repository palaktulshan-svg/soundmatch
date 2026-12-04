
import pandas as pd
import numpy as np
from pathlib import Path
from ast import literal_eval

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SONG_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"
GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"


# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

songs_df = pd.read_csv(SONG_PATH)
genre_df = pd.read_csv(GENRE_PATH)


# --------------------------------------------------
# 2. CREATE ARTIST-TO-GENRE MAPPING
# --------------------------------------------------

genre_df["genres"] = genre_df["genres"].apply(
    lambda x: literal_eval(x) if pd.notna(x) else []
)

artist_genre_map = dict(
    zip(genre_df["artists"], genre_df["genres"])
)


# --------------------------------------------------
# 3. GET GENRES FOR EACH SONG
# --------------------------------------------------

def get_song_genres(artists):

    artist_list = literal_eval(artists)
    song_genres = set()

    for artist in artist_list:
        song_genres.update(
            artist_genre_map.get(artist, [])
        )

    return sorted(song_genres)


songs_df["genres"] = songs_df["artists"].apply(
    get_song_genres
)


# --------------------------------------------------
# 4. FILTER RARE GENRES
# --------------------------------------------------

genre_frequency = {}

for genres in songs_df["genres"]:
    for genre in genres:
        genre_frequency[genre] = (
            genre_frequency.get(genre, 0) + 1
        )

common_genres = [
    genre
    for genre, count in genre_frequency.items()
    if count >= 10
]

songs_df["filtered_genres"] = songs_df["genres"].apply(
    lambda genres: [
        genre for genre in genres
        if genre in common_genres
    ]
)


# --------------------------------------------------
# 5. MULTI-HOT ENCODING
# --------------------------------------------------

mlb = MultiLabelBinarizer(sparse_output=True)

genre_matrix = mlb.fit_transform(
    songs_df["filtered_genres"]
)

print("Genre matrix shape:", genre_matrix.shape)


# --------------------------------------------------
# 6. FIND SIMILAR SONGS
# --------------------------------------------------

def recommend_by_genre(song_name, artist_name, top_n=5):

    # Find the selected song
    matching_indices = []

    for index, row in songs_df.iterrows():

        artists = literal_eval(row["artists"])

        if (
            str(row["name"]).strip().casefold()
            == song_name.strip().casefold()
            and artist_name.strip().casefold()
            in [artist.strip().casefold() for artist in artists]
        ):
            matching_indices.append(index)

    if not matching_indices:
        print("Song not found!")
        return

    song_index = matching_indices[0]

    # Get the genre vector
    query_vector = genre_matrix[song_index]

    if query_vector.nnz == 0:
        print("This song has no usable genre information.")
        return

    # Calculate cosine similarity against all songs
    similarities = cosine_similarity(
        query_vector,
        genre_matrix
    ).flatten()

    # Sort songs by similarity
    similar_indices = np.argsort(similarities)[::-1]

    print("\nSelected Song:")
    print("Song:", songs_df.iloc[song_index]["name"])
    print("Artist:", songs_df.iloc[song_index]["artists"])
    print("Genres:", songs_df.iloc[song_index]["genres"])

    print("\nGenre-Based Recommendations:")
    print("--------------------------------")

    recommendations = []
    seen_songs = set()

    for index in similar_indices:

        # Skip the selected song
        if index == song_index:
            continue

        # Exclude songs by the selected artist
        selected_artists = [
            artist.casefold()
            for artist in literal_eval(
                songs_df.iloc[song_index]["artists"]
            )
        ]

        candidate_artists = [
            artist.casefold()
            for artist in literal_eval(
                songs_df.iloc[index]["artists"]
            )
        ]

        if set(selected_artists) & set(candidate_artists):
            continue

        similarity_score = similarities[index]

        # Skip songs without shared genres
        if similarity_score <= 0:
            continue

        song = songs_df.iloc[index]

        song_title = song["name"]
        song_artist = song["artists"]

        song_key = (
            song_title.casefold(),
            song_artist
        )

        if song_key in seen_songs:
            continue

        seen_songs.add(song_key)

        recommendations.append(
            (song_title, song_artist, similarity_score)
        )

        if len(recommendations) == top_n:
            break

    if not recommendations:
        print("No similar songs found.")
        return

    for i, (title, artist, score) in enumerate(
        recommendations, start=1
    ):
        print(f"\n{i}. {title}")
        print("Artist:", artist)
        print("Genres:", songs_df.iloc[
            songs_df[
                (songs_df["name"] == title) &
                (songs_df["artists"] == artist)
            ].index[0]
        ]["genres"])
        print(f"Genre Similarity: {score:.4f}")


# --------------------------------------------------
# 7. TEST THE RECOMMENDATION SYSTEM
# --------------------------------------------------

recommend_by_genre(
    "Blinding Lights",
    "The Weeknd",
    top_n=5
)
