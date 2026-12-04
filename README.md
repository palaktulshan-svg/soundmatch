# SoundMatch — Hybrid Song Recommendation

SoundMatch recommends tracks using a weighted combination of Spotify audio-feature cosine similarity and artist-genre cosine similarity.

## Run locally

Use Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Required data files

The app uses only:

- `data/selected_tracks.csv`
- `data/data_w_genres.csv`

Keep these two files in the `data/` folder. Other exploratory/training CSVs are not needed by the app.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Deploy. The app uses `requirements.txt` and `runtime.txt`.

## Model notes

- Audio features: danceability, energy, valence, acousticness, instrumentalness, speechiness, liveness, loudness and tempo.
- Existing feature weights are retained.
- Hybrid score: 70% audio cosine similarity + 30% genre cosine similarity.
- Genre labels are mapped using the primary artist, matching the existing project convention.
- If the selected track has no usable genre metadata, genre similarity is zero and recommendations fall back to audio similarity.
- Results are similarity-based suggestions, not user-preference predictions.
