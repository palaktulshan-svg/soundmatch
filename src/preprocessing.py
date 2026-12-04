
# ==========================================
# SPOTIFY MUSIC RECOMMENDATION SYSTEM
# Stage 2: Data Preprocessing
# ==========================================

import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "data.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed_tracks.csv"


# 1. Load original dataset
df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# 2. Identify suspicious records
invalid_tempo = df[df["tempo"] == 0]

print("\nZero tempo records:", len(invalid_tempo))


# 3. Create a separate cleaned dataset
cleaned_df = df[df["tempo"] > 0].copy()

print("\nCleaned dataset shape:", cleaned_df.shape)


# 4. Verify cleaning
print("\nRemaining zero tempo records:")
print((cleaned_df["tempo"] == 0).sum())


# 5. Check missing values
print("\nMissing values:")
print(cleaned_df.isnull().sum().sum())


# 6. Save cleaned dataset
cleaned_df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset successfully saved!")
print("Saved at:", OUTPUT_PATH)
