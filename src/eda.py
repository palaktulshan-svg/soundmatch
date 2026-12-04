
# ==========================================
# SPOTIFY MUSIC RECOMMENDATION SYSTEM
# Stage 1: Exploratory Data Analysis
# ==========================================

import pandas as pd
from pathlib import Path

# Locate the dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"

# Load the dataset
df = pd.read_csv(DATA_PATH)

# 1. Dataset dimensions
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 2. First five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 3. Column information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 4. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 5. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# 7. Column data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 8. Unique values
print("\n========== UNIQUE VALUES ==========")
print(df.nunique())

print("\nEDA basic inspection completed!")



# ==========================================
# STAGE 1.2: FEATURE ANALYSIS
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Check zero values in numerical columns

numeric_cols = df.select_dtypes(include="number").columns

print("\n========== ZERO VALUE COUNTS ==========")

print((df[numeric_cols] == 0).sum().sort_values(ascending=False))


# 2. Distribution of important audio features

audio_features = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness"
]

df[audio_features].hist(
    bins=30,
    figsize=(14, 10)
)

plt.suptitle("Distribution of Spotify Audio Features")
plt.tight_layout()
plt.show()


# 3. Popularity distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="popularity",
    bins=30,
    kde=True
)

plt.title("Distribution of Song Popularity")
plt.xlabel("Popularity")
plt.ylabel("Number of Songs")

plt.show()


# 4. Correlation heatmap

correlation = df[numeric_cols].corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Numerical Features")
plt.show()


# ==========================================
# INVESTIGATING ZERO TEMPO VALUES
# ==========================================

print("\n========== SONGS WITH ZERO TEMPO ==========")

zero_tempo_songs = df[df["tempo"] == 0]

print("Number of songs:", len(zero_tempo_songs))

print(
    zero_tempo_songs[
        ["name", "artists", "year", "tempo", "duration_ms"]
    ].head(20)
)


# ==========================================
# ZERO TEMPO INVESTIGATION
# ==========================================

zero_tempo = df[df["tempo"] == 0]

print("\nZero tempo percentage:")
print(round((len(zero_tempo) / len(df)) * 100, 4), "%")

print("\nAverage audio features of zero-tempo tracks:")

features = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "valence"
]

print(zero_tempo[features].describe())

print("\nComparison with the complete dataset:")

print(df[features].mean().round(3))
