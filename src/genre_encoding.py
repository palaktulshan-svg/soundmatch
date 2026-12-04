
import pandas as pd
from pathlib import Path
from ast import literal_eval
from sklearn.preprocessing import MultiLabelBinarizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SONG_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"
GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"


# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

songs_df = pd.read_csv(SONG_PATH)
genre_df = pd.read_csv(GENRE_PATH)


# --------------------------------------------------
# 2. CONVERT GENRE STRINGS INTO LISTS
# --------------------------------------------------

genre_df["genres"] = genre_df["genres"].apply(
    lambda x: literal_eval(x) if pd.notna(x) else []
)


# --------------------------------------------------
# 3. CREATE ARTIST-TO-GENRE MAPPING
# --------------------------------------------------

artist_genre_map = dict(
    zip(genre_df["artists"], genre_df["genres"])
)


# --------------------------------------------------
# 4. GET GENRES FOR EACH SONG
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
# 5. COUNT GENRE FREQUENCIES
# --------------------------------------------------

genre_frequency = {}

for genres in songs_df["genres"]:
    for genre in genres:
        genre_frequency[genre] = (
            genre_frequency.get(genre, 0) + 1
        )


# --------------------------------------------------
# 6. FILTER RARE GENRES
# --------------------------------------------------

common_genres = [
    genre
    for genre, count in genre_frequency.items()
    if count >= 10
]

print("\nGENRE FILTERING")
print("------------------------------")
print("Total genres:", len(genre_frequency))
print("Genres retained:", len(common_genres))
print("Genres removed:", len(genre_frequency) - len(common_genres))


songs_df["filtered_genres"] = songs_df["genres"].apply(
    lambda genres: [
        genre for genre in genres
        if genre in common_genres
    ]
)


# --------------------------------------------------
# 7. MULTI-HOT ENCODING (SPARSE)
# --------------------------------------------------

mlb = MultiLabelBinarizer(sparse_output=True)

genre_encoded = mlb.fit_transform(
    songs_df["filtered_genres"]
)


print("\nSPARSE ENCODING RESULTS")
print("------------------------------")
print("Encoded dataset shape:", genre_encoded.shape)
print("Number of encoded genres:", len(mlb.classes_))
print("Matrix type:", type(genre_encoded))
print("Matrix format:", genre_encoded.format)
print("Non-zero values:", genre_encoded.nnz)


# --------------------------------------------------
# 8. GENRE FREQUENCY ANALYSIS
# --------------------------------------------------

# Count how many songs belong to each retained genre
retained_frequency = pd.Series({
    genre: genre_frequency[genre]
    for genre in mlb.classes_
})

retained_frequency = retained_frequency.sort_values(
    ascending=False
)


print("\nTop 20 most common genres:")
print(retained_frequency.head(20))


print("\nBottom 20 least common genres:")
print(retained_frequency.tail(20))


print("\nGenre frequency statistics:")
print(retained_frequency.describe())


print("\nGenres appearing in only 1 song:",
      (retained_frequency == 1).sum())

print("Genres appearing in fewer than 10 songs:",
      (retained_frequency < 10).sum())

print("Genres appearing in more than 1000 songs:",
      (retained_frequency > 1000).sum())


# --------------------------------------------------
# 9. SAMPLE GENRE VOCABULARY
# --------------------------------------------------

print("\nSample genre vocabulary:")
print(mlb.classes_[:30])


# --------------------------------------------------
# 10. SAMPLE ENCODED ROWS
# --------------------------------------------------

# Convert only a tiny sample to dense format for display
sample_encoded = genre_encoded[:5, :10].toarray()

print("\nFirst 5 songs, first 10 genre columns:")
print(sample_encoded)
