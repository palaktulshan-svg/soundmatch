
# ==========================================
# SPOTIFY MUSIC RECOMMENDATION SYSTEM
# Stage 4: Feature Scaling
# ==========================================

import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "selected_tracks.csv"

# Load selected dataset
df = pd.read_csv(DATA_PATH)

# Audio features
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

# Extract numerical features
X = df[audio_features]

# MinMax Scaling
minmax_scaler = MinMaxScaler()

X_minmax = minmax_scaler.fit_transform(X)

minmax_df = pd.DataFrame(
    X_minmax,
    columns=audio_features
)

# Standard Scaling
standard_scaler = StandardScaler()

X_standard = standard_scaler.fit_transform(X)

standard_df = pd.DataFrame(
    X_standard,
    columns=audio_features
)

# Compare original and scaled data
print("\n========== ORIGINAL DATA ==========")
print(X.describe())

print("\n========== MINMAX SCALED DATA ==========")
print(minmax_df.describe())

print("\n========== STANDARD SCALED DATA ==========")
print(standard_df.describe())

print("\nFeature scaling experiments completed!")
