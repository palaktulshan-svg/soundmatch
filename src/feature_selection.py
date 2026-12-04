
# ==========================================
# SPOTIFY MUSIC RECOMMENDATION SYSTEM
# Stage 3: Feature Selection
# ==========================================

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed_tracks.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"

# 1. Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# 2. Select audio features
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


# 3. Verify selected features
print("\nSelected features:")

for feature in audio_features:
    print(feature)


# 4. Create selected dataset
metadata = ["id", "name", "artists"]

selected_df = df[metadata + audio_features].copy()


# 5. Check selected dataset
print("\nSelected dataset shape:")
print(selected_df.shape)

print("\nMissing values:")
print(selected_df.isnull().sum().sum())

print("\nFeature statistics:")
print(selected_df[audio_features].describe())


# 6. Save selected dataset
selected_df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature selection completed!")
print("Saved at:", OUTPUT_PATH)
