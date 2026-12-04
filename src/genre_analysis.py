import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"

genre_df = pd.read_csv(GENRE_PATH)

print("Dataset shape:", genre_df.shape)

print("\nColumns:")
print(genre_df.columns.tolist())

print("\nFirst five rows:")
print(genre_df.head())


# Check missing and empty genres
empty_genres = genre_df["genres"].apply(
    lambda x: x == "[]" or pd.isna(x)
)

print("Artists with empty genres:", empty_genres.sum())

print(
    "Artists with genre information:",
    (~empty_genres).sum()
)

print("\nSample artists with genres:")

print(
    genre_df.loc[
        ~empty_genres,
        ["artists", "genres"]
    ].head(15).to_string(index=False)
)

# Count the most common genres
from ast import literal_eval
from collections import Counter

all_genres = []

for genres in genre_df["genres"].dropna():
    parsed_genres = literal_eval(genres)
    all_genres.extend(parsed_genres)

genre_counts = Counter(all_genres)

print("\nTop 20 genres:")
print(genre_counts.most_common(20))


from ast import literal_eval

# Convert genre strings into actual Python lists
genre_df["genres"] = genre_df["genres"].apply(
    lambda x: literal_eval(x) if pd.notna(x) else []
)

# Create artist-to-genre mapping
artist_genre_map = dict(
    zip(genre_df["artists"], genre_df["genres"])
)

# Test the mapping
test_artists = [
    "Ed Sheeran",
    "The Weeknd",
    "Imagine Dragons",
    "Maroon 5"
]

for artist in test_artists:

    genres = artist_genre_map.get(artist, [])

    print("\nArtist:", artist)
    print("Genres:", genres)


    import pandas as pd
from pathlib import Path
from ast import literal_eval

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SONG_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"
GENRE_PATH = PROJECT_ROOT / "data" / "data_w_genres.csv"

# Load datasets
songs_df = pd.read_csv(SONG_PATH)
genre_df = pd.read_csv(GENRE_PATH)

# Convert genre strings into lists
genre_df["genres"] = genre_df["genres"].apply(
    lambda x: literal_eval(x) if pd.notna(x) else []
)

# Create artist-to-genre mapping
artist_genre_map = dict(
    zip(genre_df["artists"], genre_df["genres"])
)

# Extract genres for each song
def get_song_genres(artists):

    artist_list = literal_eval(artists)

    song_genres = set()

    for artist in artist_list:

        genres = artist_genre_map.get(artist, [])

        song_genres.update(genres)

    return sorted(song_genres)


# Apply genre mapping
songs_df["genres"] = songs_df["artists"].apply(get_song_genres)

# Display sample results
print(
    songs_df[["name", "artists", "genres"]]
    .head(15)
    .to_string(index=False)
)

# Check genre coverage
with_genres = (songs_df["genres"].str.len() > 0).sum()

print("\nTotal songs:", len(songs_df))
print("Songs with genres:", with_genres)
print("Songs without genres:", len(songs_df) - with_genres)