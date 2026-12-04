
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"

# Load selected song data
df = pd.read_csv(DATA_PATH)

# Select audio features
audio_features = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
    "tempo"
]

X = df[audio_features]

# Scale features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Apply feature weights
feature_weights = {
    "danceability": 2.0,
    "energy": 2.0,
    "valence": 1.5,
    "acousticness": 1.0,
    "instrumentalness": 0.5,
    "speechiness": 1.0,
    "liveness": 1.0,
    "loudness": 1.0,
    "tempo": 1.5
}

weights = [feature_weights[feature] for feature in audio_features]

X_weighted = X_scaled * weights
# Initialize KNN
knn_model = NearestNeighbors(
    n_neighbors=20,
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
)

# Fit the model
knn_model.fit(X_weighted)

print("KNN model trained successfully!")
print("Total songs indexed:", len(df))
print("Number of audio features:", len(audio_features))

euclidean_model = NearestNeighbors(
    n_neighbors=20,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

euclidean_model.fit(X_weighted)

print("Euclidean model trained successfully!")




def recommend_songs(song_name, artist_name, model=knn_model, metric="cosine"):

    # Find song using both title and artist
    song_indices = df[
        (df["name"].str.lower() == song_name.lower()) &
        (df["artists"].str.contains(artist_name, case=False, regex=False))
    ].index

    if len(song_indices) == 0:
        print("Song not found!")
        return

    song_index = song_indices[0]

    song_features = X_weighted[song_index].reshape(1, -1)

    distances, indices = model.kneighbors(song_features)

    print("\nSelected Song:")
    print(df.iloc[song_index][["name", "artists"]])

    print(f"\nRecommended Songs ({metric}):")

    count = 0
    seen_songs = set()

    for distance, index in zip(distances[0], indices[0]):

        candidate = df.iloc[index]

        # Skip selected song and duplicate title-artist combinations
        if (
            candidate["name"].lower() == song_name.lower()
            and candidate["artists"] == df.iloc[song_index]["artists"]
        ):
            continue

        song_key = (
            candidate["name"].lower(),
            candidate["artists"].lower()
        )

        if song_key in seen_songs:
            continue

        seen_songs.add(song_key)

        print("\nSong:", candidate["name"])
        print("Artist:", candidate["artists"])

        if metric == "cosine":
            print("Similarity:", round(1 - distance, 4))
        else:
            print("Distance:", round(distance, 4))

        count += 1

        if count == 5:
            break




def compare_song_features(song_artist_pairs):

    columns = ["name", "artists"] + audio_features

    for song_name, artist_name in song_artist_pairs:

        result = df[
            (df["name"].str.lower() == song_name.lower()) &
            (df["artists"].str.contains(
                artist_name,
                case=False,
                regex=False,
                na=False
            ))
        ][columns]

        print("\n", song_name, "-", artist_name)
        print(result.to_string(index=False))


if __name__ == "__main__":
  test_songs = [
    ("Shape of You", "Ed Sheeran"),
    ("Blinding Lights", "The Weeknd"),
    ("Believer", "Imagine Dragons"),
    ("Perfect", "Ed Sheeran"),
    ("Memories", "Maroon 5")
]

  for song, artist in test_songs:

    print("\n" + "=" * 60)
    print("Testing:", song, "-", artist)
    print("=" * 60)

    recommend_songs(song, artist, knn_model, "cosine")


  compare_song_features([
    ("Blinding Lights", "The Weeknd"),
    ("POP/STARS", "K/DA"),
    ("Be Happy - Remix", "Dixie D’Amelio")
])
