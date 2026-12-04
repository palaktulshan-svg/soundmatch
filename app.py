from __future__ import annotations

from ast import literal_eval
import base64
import hashlib
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from src.recommender import SongRecommender


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
HERO_IMAGE_PATH = ASSETS_DIR / "hero_music.jpg"

SAMPLE_TRACKS = [
    ("Shape of You", "Ed Sheeran", "Pop Groove", "#22d3ee"),
    ("Blinding Lights", "The Weeknd", "Synthwave", "#ec4899"),
    ("Bohemian Rhapsody", "Queen", "Classic Rock", "#fbbf24"),
    ("bad guy", "Billie Eilish", "Alt Pop", "#a855f7"),
    ("Smells Like Teen Spirit", "Nirvana", "Grunge", "#f43f5e"),
    ("Someone Like You", "Adele", "Soul Ballad", "#34d399"),
]

PALETTES = [
    ("#22d3ee", "#8b5cf6", "#0f172a"),
    ("#f43f5e", "#fb923c", "#1e1b2e"),
    ("#34d399", "#06b6d4", "#0d2329"),
    ("#a855f7", "#ec4899", "#1d1128"),
    ("#fbbf24", "#f43f5e", "#25161a"),
    ("#38bdf8", "#818cf8", "#0f172a"),
    ("#4ade80", "#a855f7", "#121f24"),
    ("#fb7185", "#c084fc", "#1f1224"),
]

# Crisp inline SVG icons (16x16 / 20x20, inherit currentColor)
ICONS = {
    "headphones": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 18v-6a9 9 0 0 1 18 0v6"/>'
        '<path d="M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3z"/>'
        '<path d="M3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z"/>'
        "</svg>"
    ),
    "sparkles": (
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>'
        "</svg>"
    ),
    "music": (
        '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9 18V5l12-2v13"/>'
        '<circle cx="6" cy="18" r="3"/>'
        '<circle cx="18" cy="16" r="3"/>'
        "</svg>"
    ),
    "mic": (
        '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<line x1="12" x2="12" y1="19" y2="22"/>'
        "</svg>"
    ),
    "disc": (
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<circle cx="12" cy="12" r="3"/>'
        "</svg>"
    ),
    "sliders": (
        '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" x2="4" y1="21" y2="14"/>'
        '<line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/>'
        '<line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/>'
        '<line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/>'
        '<line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/>'
        "</svg>"
    ),
    "bolt": (
        '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>'
        "</svg>"
    ),
    "heart": (
        '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
        "</svg>"
    ),
    "wave": (
        '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M2 12h3l2-6 4 12 4-9 2 3h5"/>'
        "</svg>"
    ),
    "tempo": (
        '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/>'
        '<polyline points="12 7 12 12 15.5 14"/>'
        "</svg>"
    ),
    "tag": (
        '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/>'
        '<path d="M7 7h.01"/>'
        "</svg>"
    ),
    "external": (
        '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M15 3h6v6"/>'
        '<path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
        "</svg>"
    ),
    "compass": (
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>'
        "</svg>"
    ),
}


st.set_page_config(
    page_title="SoundMatch | Hybrid Music Discovery",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_global_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --bg-deep: #090b16;
    --bg-card: rgba(18, 23, 42, 0.78);
    --bg-card-solid: #12172a;
    --border-subtle: rgba(148, 163, 184, 0.16);
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
    --cyan: #22d3ee;
    --mint: #34d399;
    --violet: #8b5cf6;
    --pink: #ec4899;
    --amber: #fbbf24;
}

.stApp {
    background:
        radial-gradient(900px circle at 10% -5%, rgba(34, 211, 238, 0.14), transparent 55%),
        radial-gradient(850px circle at 92% 4%, rgba(139, 92, 246, 0.18), transparent 52%),
        radial-gradient(700px circle at 50% 95%, rgba(236, 72, 153, 0.10), transparent 60%),
        #090b16;
    color: var(--text-primary);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(9, 11, 22, 0);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.02em;
}

/* Inputs & Selectbox */
div[data-testid="stTextInput"] label p,
div[data-testid="stSelectbox"] label p {
    color: #cbd5e1 !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
}

div[data-testid="stTextInput"] input {
    background: rgba(15, 20, 38, 0.9) !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 12px !important;
    color: #f8fafc !important;
    padding: 0.65rem 0.9rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="stTextInput"] input:focus {
    border-color: #22d3ee !important;
    box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.18) !important;
}

div[data-testid="stSelectbox"] > div > div {
    background: rgba(15, 20, 38, 0.9) !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 12px !important;
    color: #f8fafc !important;
}

/* Primary & Secondary Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #06b6d4 0%, #8b5cf6 52%, #ec4899 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 3.1rem !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    color: #ffffff !important;
    box-shadow: 0 10px 28px -8px rgba(139, 92, 246, 0.6) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    filter: brightness(1.08);
    box-shadow: 0 14px 32px -6px rgba(34, 211, 238, 0.5) !important;
}

div.stButton > button[kind="secondary"] {
    background: rgba(25, 33, 60, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 999px !important;
    color: #e2e8f0 !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    min-height: 2.35rem !important;
    padding: 0.25rem 0.9rem !important;
    transition: all 0.18s ease !important;
}

div.stButton > button[kind="secondary"]:hover {
    border-color: #22d3ee !important;
    background: rgba(34, 211, 238, 0.14) !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}

/* Search Card Container */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(165deg, rgba(22, 29, 53, 0.85), rgba(13, 17, 32, 0.92)) !important;
    border: 1px solid rgba(139, 92, 246, 0.26) !important;
    border-radius: 20px !important;
    box-shadow: 0 20px 50px -24px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
}

/* Expander styling */
details[data-testid="stExpander"] {
    background: rgba(16, 21, 40, 0.68) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 14px !important;
}

/* Custom Hero & Card Classes */
.sm-hero {
    display: grid;
    grid-template-columns: 1.25fr 0.95fr;
    gap: 2rem;
    align-items: center;
    padding: 1.75rem 2rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(20, 27, 52, 0.88) 0%, rgba(13, 17, 33, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: 0 24px 60px -25px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    margin-bottom: 1.25rem;
    position: relative;
    overflow: hidden;
}

.sm-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.38rem 0.85rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #a5f3fc;
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.16), rgba(139, 92, 246, 0.18));
    border: 1px solid rgba(34, 211, 238, 0.34);
    margin-bottom: 0.9rem;
}

.sm-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.1rem, 4.1vw, 3.35rem);
    line-height: 1.07;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.75rem 0;
}

.sm-grad-text {
    background: linear-gradient(92deg, #34d399 0%, #22d3ee 38%, #a855f7 72%, #fb7185 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sm-hero-sub {
    color: #94a3b8;
    font-size: 1.02rem;
    line-height: 1.55;
    margin: 0 0 1.2rem 0;
    max-width: 560px;
}

.sm-stat-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
}

.sm-stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.45rem 0.85rem;
    border-radius: 12px;
    font-size: 0.83rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.2);
    color: #e2e8f0;
}

.sm-hero-art-wrap {
    position: relative;
    border-radius: 20px;
    padding: 4px;
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.55), rgba(139, 92, 246, 0.55), rgba(236, 72, 153, 0.55));
    box-shadow: 0 20px 45px -15px rgba(139, 92, 246, 0.45);
}

.sm-hero-art-inner {
    border-radius: 17px;
    overflow: hidden;
    background: #0b0f1e;
    position: relative;
}

.sm-hero-art-inner img {
    width: 100%;
    height: auto;
    display: block;
    object-fit: cover;
}

.sm-art-caption {
    position: absolute;
    bottom: 10px;
    left: 10px;
    right: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0.75rem;
    border-radius: 10px;
    background: rgba(9, 11, 22, 0.76);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    font-size: 0.75rem;
    font-weight: 600;
    color: #e2e8f0;
}

.sm-section-head {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.25rem;
}

.sm-icon-box {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 10px;
    color: #ffffff;
}

/* Seed Spotlight Card */
.sm-seed-card {
    display: grid;
    grid-template-columns: 112px 1fr 1.15fr;
    gap: 1.35rem;
    align-items: center;
    padding: 1.3rem 1.5rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.10) 0%, rgba(139, 92, 246, 0.14) 55%, rgba(236, 72, 153, 0.10) 100%);
    border: 1px solid rgba(34, 211, 238, 0.34);
    box-shadow: 0 18px 40px -20px rgba(34, 211, 238, 0.35);
    margin: 1.15rem 0 1.4rem 0;
}

.sm-cover-img {
    width: 112px;
    height: 112px;
    border-radius: 16px;
    box-shadow: 0 12px 26px -8px rgba(0, 0, 0, 0.75);
    border: 1px solid rgba(255, 255, 255, 0.16);
    display: block;
}

.sm-seed-label {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #67e8f9;
    margin-bottom: 0.35rem;
}

.sm-song-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.32rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0 0 0.25rem 0;
    line-height: 1.2;
}

.sm-artist-line {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    color: #cbd5e1;
    font-size: 0.94rem;
    font-weight: 500;
    margin-bottom: 0.55rem;
}

.sm-dna-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.55rem 1rem;
}

.sm-dna-item {
    display: flex;
    flex-direction: column;
    gap: 0.24rem;
}

.sm-dna-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    font-weight: 600;
    color: #cbd5e1;
}

.sm-bar-track {
    height: 7px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.06);
}

.sm-bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Recommendation Cards */
.sm-rec-card {
    display: grid;
    grid-template-columns: 44px 92px 1fr 220px;
    gap: 1.15rem;
    align-items: center;
    padding: 1.05rem 1.25rem;
    border-radius: 18px;
    background: linear-gradient(145deg, rgba(20, 26, 48, 0.88), rgba(14, 18, 35, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 0.85rem;
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}

.sm-rec-card:hover {
    border-color: rgba(34, 211, 238, 0.42);
    box-shadow: 0 14px 36px -18px rgba(34, 211, 238, 0.35);
    transform: translateY(-1px);
}

.sm-rank {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1rem;
}

.sm-rec-cover {
    width: 92px;
    height: 92px;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 10px 22px -8px rgba(0, 0, 0, 0.75);
    display: block;
}

.sm-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.4rem;
}

.sm-genre-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    background: rgba(139, 92, 246, 0.16);
    border: 1px solid rgba(168, 85, 247, 0.34);
    color: #e9d5ff;
}

.sm-feat-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.2rem 0.55rem;
    border-radius: 8px;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
    color: #cbd5e1;
}

.sm-score-box {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
    padding: 0.75rem 0.9rem;
    border-radius: 14px;
    background: rgba(9, 13, 27, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14);
}

.sm-score-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
}

.sm-score-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 700;
    background: linear-gradient(90deg, #34d399, #22d3ee);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sm-score-tag {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94a3b8;
}

.sm-spotify-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.35rem;
    padding: 0.3rem 0.7rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    text-decoration: none !important;
    color: #052e16 !important;
    background: linear-gradient(90deg, #4ade80, #22d3ee);
    transition: filter 0.15s ease;
    margin-top: 0.2rem;
}

.sm-spotify-btn:hover {
    filter: brightness(1.08);
}

/* Info / Feature Cards */
.sm-feature-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 1.5rem 0 1rem 0;
}

.sm-feature-card {
    padding: 1.15rem 1.25rem;
    border-radius: 18px;
    background: rgba(17, 23, 42, 0.74);
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.sm-feature-card h4 {
    margin: 0.55rem 0 0.3rem 0;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    color: #f8fafc;
}

.sm-feature-card p {
    margin: 0;
    font-size: 0.85rem;
    line-height: 1.5;
    color: #94a3b8;
}

@media (max-width: 900px) {
    .sm-hero { grid-template-columns: 1fr; padding: 1.35rem; }
    .sm-seed-card { grid-template-columns: 1fr; }
    .sm-rec-card { grid-template-columns: 1fr; }
    .sm-feature-grid { grid-template-columns: 1fr; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Tuning SoundMatch · Loading 170k+ tracks & genre graph...")
def load_recommender() -> SongRecommender:
    return SongRecommender()


@st.cache_data(show_spinner=False)
def load_hero_image_data_uri() -> str | None:
    if not HERO_IMAGE_PATH.exists():
        return None
    encoded = base64.b64encode(HERO_IMAGE_PATH.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def format_artists(raw_artists: str) -> str:
    """Turn raw stringified artist list like \"['Ed Sheeran']\" into 'Ed Sheeran'."""
    text = str(raw_artists).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = literal_eval(text)
            if isinstance(parsed, list) and parsed:
                return ", ".join(str(a).strip() for a in parsed if str(a).strip())
        except (ValueError, SyntaxError):
            pass
    return text


def first_artist_name(raw_artists: str) -> str:
    formatted = format_artists(raw_artists)
    return formatted.split(",")[0].strip()


def make_album_art_uri(title: str, artist: str, energy: float = 0.6, valence: float = 0.5) -> str:
    """Generate a unique colorful SVG album-cover + vinyl illustration for a track."""
    digest = hashlib.sha256(f"{title}|{artist}".encode("utf-8")).digest()
    palette_idx = digest[0] % len(PALETTES)
    c1, c2, bg = PALETTES[palette_idx]

    # Subtle wave geometry driven by track hash and energy
    ring_r = 26 + (digest[1] % 10)
    bar_heights = [12 + ((digest[i] + int(energy * 30)) % 34) for i in range(2, 9)]
    cx1 = 22 + (digest[9] % 35)
    cy1 = 24 + (digest[10] % 35)
    mood_shift = int(valence * 18)

    bars_svg = "".join(
        f'<rect x="{16 + idx * 9}" y="{76 - h}" width="5" height="{h}" rx="2.5" '
        f'fill="url(#g2)" opacity="0.88"/>'
        for idx, h in enumerate(bar_heights)
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">'
        f"<defs>"
        f'<linearGradient id="g1" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{c1}"/>'
        f'<stop offset="100%" stop-color="{c2}"/>'
        f"</linearGradient>"
        f'<linearGradient id="g2" x1="0%" y1="100%" x2="0%" y2="0%">'
        f'<stop offset="0%" stop-color="{c1}"/>'
        f'<stop offset="100%" stop-color="#ffffff" stop-opacity="0.95"/>'
        f"</linearGradient>"
        f"</defs>"
        f'<rect width="120" height="120" rx="18" fill="{bg}"/>'
        f'<circle cx="{cx1}" cy="{cy1}" r="52" fill="{c1}" opacity="0.24"/>'
        f'<circle cx="{95 - mood_shift}" cy="92" r="46" fill="{c2}" opacity="0.28"/>'
        f'<circle cx="60" cy="54" r="{ring_r}" fill="none" stroke="url(#g1)" stroke-width="2.5" opacity="0.72"/>'
        f'<circle cx="60" cy="54" r="14" fill="url(#g1)" opacity="0.9"/>'
        f'<circle cx="60" cy="54" r="4.5" fill="{bg}"/>'
        f"{bars_svg}"
        f'<rect x="1.5" y="1.5" width="117" height="117" rx="17" fill="none" stroke="url(#g1)" stroke-opacity="0.5" stroke-width="2"/>'
        f"</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def fallback_hero_svg_uri() -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 300">'
        "<defs>"
        '<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e1b4b"/>'
        "</linearGradient>"
        '<linearGradient id="disc" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#22d3ee"/><stop offset="50%" stop-color="#a855f7"/><stop offset="100%" stop-color="#f43f5e"/>'
        "</linearGradient>"
        "</defs>"
        '<rect width="420" height="300" rx="22" fill="url(#bg)"/>'
        '<circle cx="245" cy="148" r="92" fill="url(#disc)" opacity="0.9"/>'
        '<circle cx="245" cy="148" r="68" fill="none" stroke="#090b16" stroke-width="3" opacity="0.45"/>'
        '<circle cx="245" cy="148" r="46" fill="none" stroke="#090b16" stroke-width="2.5" opacity="0.45"/>'
        '<circle cx="245" cy="148" r="24" fill="#090b16"/>'
        '<circle cx="245" cy="148" r="7" fill="#22d3ee"/>'
        '<rect x="65" y="60" width="160" height="175" rx="14" fill="#17203a" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="2"/>'
        '<path d="M25 185 Q 90 115, 160 175 T 310 155 T 395 170" fill="none" stroke="#34d399" stroke-width="5" stroke-linecap="round" opacity="0.85"/>'
        "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def lookup_track_metadata(recommender: SongRecommender, song_title: str, raw_artists: str) -> dict:
    """Retrieve audio features, Spotify track ID, and genres for a track safely."""
    artist_query = first_artist_name(raw_artists)
    matches = recommender.search_song(song_title, artist_query)
    if not matches:
        return {}
    idx = matches[0]
    row = recommender.df.iloc[idx]
    return {
        "id": str(row["id"]) if "id" in recommender.df.columns and pd.notna(row["id"]) else "",
        "song": str(row["name"]),
        "artist": format_artists(row["artists"]),
        "genres": recommender.song_genres[idx],
        "danceability": float(row["danceability"]),
        "energy": float(row["energy"]),
        "valence": float(row["valence"]),
        "acousticness": float(row["acousticness"]),
        "tempo": float(row["tempo"]),
    }


def render_hero(recommender: SongRecommender | None) -> None:
    art_uri = load_hero_image_data_uri() or fallback_hero_svg_uri()
    total_tracks = f"{len(recommender.df):,}" if recommender is not None else "170,510"
    total_genres = f"{len(recommender.mlb.classes_):,}" if recommender is not None else "1,578"

    hero_html = f"""
<div class="sm-hero">
    <div>
        <div class="sm-badge">{ICONS['sparkles']} Hybrid Audio + Genre Engine</div>
        <h1 class="sm-hero-title">Find your <span class="sm-grad-text">next obsession.</span></h1>
        <p class="sm-hero-sub">
            Drop in any track you love. SoundMatch maps its sonic DNA—tempo, energy, danceability, and mood—alongside artist genres to surface hidden gems with the same vibe.
        </p>
        <div class="sm-stat-row">
            <div class="sm-stat-pill" style="border-color: rgba(34,211,238,0.35);">
                <span style="color:#22d3ee;">{ICONS['music']}</span> {total_tracks} Tracks
            </div>
            <div class="sm-stat-pill" style="border-color: rgba(168,85,247,0.35);">
                <span style="color:#c084fc;">{ICONS['sliders']}</span> 9 Audio Dimensions
            </div>
            <div class="sm-stat-pill" style="border-color: rgba(52,211,153,0.35);">
                <span style="color:#34d399;">{ICONS['tag']}</span> {total_genres} Genres
            </div>
        </div>
    </div>
    <div class="sm-hero-art-wrap">
        <div class="sm-hero-art-inner">
            <img src="{art_uri}" alt="SoundMatch iridescent vinyl and neon headphones illustration" />
            <div class="sm-art-caption">
                <span style="display:inline-flex;align-items:center;gap:6px;color:#67e8f9;">
                    {ICONS['wave']} Sonic DNA Matching
                </span>
                <span style="color:#e2e8f0;">70% Audio · 30% Genre</span>
            </div>
        </div>
    </div>
</div>
"""
    st.html(hero_html)


def render_seed_spotlight(seed_meta: dict, fallback_song: str, fallback_artist: str) -> None:
    title = html.escape(seed_meta.get("song") or fallback_song.strip())
    artist = html.escape(seed_meta.get("artist") or fallback_artist.strip())
    energy = seed_meta.get("energy", 0.6)
    valence = seed_meta.get("valence", 0.5)
    dance = seed_meta.get("danceability", 0.6)
    acoustic = seed_meta.get("acousticness", 0.2)
    tempo = seed_meta.get("tempo", 120.0)
    track_id = seed_meta.get("id", "")
    genres = seed_meta.get("genres") or []

    cover_uri = make_album_art_uri(title, artist, energy=energy, valence=valence)
    genre_pills = "".join(
        f'<span class="sm-genre-pill">{ICONS["tag"]} {html.escape(g)}</span>'
        for g in genres[:4]
    ) or '<span class="sm-feat-pill">Audio-only profile</span>'

    spotify_html = ""
    if track_id:
        spotify_url = f"https://open.spotify.com/track/{html.escape(track_id)}"
        spotify_html = (
            f'<a class="sm-spotify-btn" href="{spotify_url}" target="_blank" rel="noopener noreferrer">'
            f"{ICONS['external']} Open in Spotify</a>"
        )

    def dna_bar(label: str, pct: int, gradient: str) -> str:
        return (
            f'<div class="sm-dna-item">'
            f'<div class="sm-dna-top"><span>{label}</span><span style="color:#f8fafc;">{pct}%</span></div>'
            f'<div class="sm-bar-track"><div class="sm-bar-fill" style="width:{pct}%;background:{gradient};"></div></div>'
            f"</div>"
        )

    tempo_pct = max(10, min(100, int((tempo / 200.0) * 100)))
    bars_html = (
        dna_bar("Danceability", int(dance * 100), "linear-gradient(90deg, #22d3ee, #38bdf8)")
        + dna_bar("Energy", int(energy * 100), "linear-gradient(90deg, #fb923c, #f43f5e)")
        + dna_bar("Mood (Valence)", int(valence * 100), "linear-gradient(90deg, #34d399, #a3e635)")
        + dna_bar("Acousticness", int(acoustic * 100), "linear-gradient(90deg, #a855f7, #ec4899)")
    )

    spotlight_html = f"""
<div class="sm-seed-card">
    <img class="sm-cover-img" src="{cover_uri}" alt="Cover art for {title}" />
    <div>
        <div class="sm-seed-label">{ICONS['disc']} Now Matching Against</div>
        <div class="sm-song-title">{title}</div>
        <div class="sm-artist-line">{ICONS['mic']} {artist}</div>
        <div class="sm-pill-row">
            {genre_pills}
            <span class="sm-feat-pill" style="border-color:rgba(251,191,36,0.35);color:#fde68a;">
                {ICONS['tempo']} {tempo:.0f} BPM
            </span>
        </div>
        <div style="margin-top:0.65rem;">{spotify_html}</div>
    </div>
    <div class="sm-dna-grid">
        {bars_html}
        <div class="sm-dna-item" style="grid-column: span 2;">
            <div class="sm-dna-top"><span>Tempo Groove</span><span style="color:#fde68a;">{tempo:.0f} BPM</span></div>
            <div class="sm-bar-track"><div class="sm-bar-fill" style="width:{tempo_pct}%;background:linear-gradient(90deg, #fbbf24, #f43f5e);"></div></div>
        </div>
    </div>
</div>
"""
    st.html(spotlight_html)


def rank_style(rank: int) -> str:
    if rank == 1:
        return "background:linear-gradient(135deg,#fbbf24,#f59e0b);color:#1f1600;box-shadow:0 6px 18px rgba(251,191,36,0.35);"
    if rank == 2:
        return "background:linear-gradient(135deg,#22d3ee,#3b82f6);color:#041627;box-shadow:0 6px 18px rgba(34,211,238,0.3);"
    if rank == 3:
        return "background:linear-gradient(135deg,#ec4899,#8b5cf6);color:#ffffff;box-shadow:0 6px 18px rgba(236,72,153,0.3);"
    return "background:rgba(30,41,59,0.9);color:#cbd5e1;border:1px solid rgba(148,163,184,0.24);"


def render_recommendation_card(rank: int, row: pd.Series, meta: dict) -> None:
    song = html.escape(str(row["Song"]))
    artist = html.escape(format_artists(str(row["Artist"])))
    raw_genres = str(row["Genres"])
    genres = [g.strip() for g in raw_genres.split(",") if g.strip() and g.strip() != "Not available"]

    energy = meta.get("energy", 0.6)
    valence = meta.get("valence", 0.5)
    dance = meta.get("danceability", 0.6)
    tempo = meta.get("tempo", 0.0)
    track_id = meta.get("id", "")

    cover_uri = make_album_art_uri(song, artist, energy=energy, valence=valence)
    hybrid_pct = max(0, min(100, row["Hybrid score"] * 100))
    audio_pct = max(0, min(100, row["Audio similarity"] * 100))
    genre_val = row["Genre similarity"]
    genre_pct = None if genre_val is None or pd.isna(genre_val) else max(0, min(100, float(genre_val) * 100))

    genre_pills = "".join(
        f'<span class="sm-genre-pill">{ICONS["tag"]} {html.escape(g)}</span>'
        for g in genres[:3]
    )
    if len(genres) > 3:
        genre_pills += f'<span class="sm-feat-pill">+{len(genres) - 3} more</span>'
    if not genre_pills:
        genre_pills = '<span class="sm-feat-pill">Genre unavailable</span>'

    feature_chips = ""
    if meta:
        feature_chips = (
            f'<span class="sm-feat-pill" style="color:#67e8f9;">{ICONS["wave"]} Dance {int(dance * 100)}%</span>'
            f'<span class="sm-feat-pill" style="color:#fda4af;">{ICONS["bolt"]} Energy {int(energy * 100)}%</span>'
            f'<span class="sm-feat-pill" style="color:#6ee7b7;">{ICONS["heart"]} Mood {int(valence * 100)}%</span>'
            f'<span class="sm-feat-pill" style="color:#fde68a;">{ICONS["tempo"]} {tempo:.0f} BPM</span>'
        )

    if genre_pct is not None:
        genre_bar_html = (
            f'<div class="sm-dna-item">'
            f'<div class="sm-dna-top"><span>Genre</span><span style="color:#e9d5ff;">{genre_pct:.0f}%</span></div>'
            f'<div class="sm-bar-track"><div class="sm-bar-fill" style="width:{genre_pct:.1f}%;background:linear-gradient(90deg,#a855f7,#ec4899);"></div></div>'
            f"</div>"
        )
    else:
        genre_bar_html = (
            '<div class="sm-dna-top"><span>Genre</span><span style="color:#64748b;">N/A</span></div>'
        )

    spotify_btn = ""
    if track_id:
        url = f"https://open.spotify.com/track/{html.escape(track_id)}"
        spotify_btn = (
            f'<a class="sm-spotify-btn" href="{url}" target="_blank" rel="noopener noreferrer">'
            f"{ICONS['external']} Listen on Spotify</a>"
        )

    card_html = f"""
<div class="sm-rec-card">
    <div class="sm-rank" style="{rank_style(rank)}">#{rank}</div>
    <img class="sm-rec-cover" src="{cover_uri}" alt="Artwork for {song}" />
    <div>
        <div class="sm-song-title" style="font-size:1.15rem;">{song}</div>
        <div class="sm-artist-line">{ICONS['mic']} {artist}</div>
        <div class="sm-pill-row">{genre_pills}</div>
        <div class="sm-pill-row">{feature_chips}</div>
    </div>
    <div class="sm-score-box">
        <div class="sm-score-header">
            <span class="sm-score-tag">Hybrid Match</span>
            <span class="sm-score-num">{hybrid_pct:.1f}%</span>
        </div>
        <div class="sm-dna-item">
            <div class="sm-dna-top"><span>Audio</span><span style="color:#67e8f9;">{audio_pct:.0f}%</span></div>
            <div class="sm-bar-track"><div class="sm-bar-fill" style="width:{audio_pct:.1f}%;background:linear-gradient(90deg,#22d3ee,#34d399);"></div></div>
        </div>
        {genre_bar_html}
        {spotify_btn}
    </div>
</div>
"""
    st.html(card_html)


def select_track_callback(song: str, artist: str) -> None:
    st.session_state["song_input"] = song
    st.session_state["artist_input"] = artist
    st.session_state["run_search"] = True


def init_session_state() -> None:
    st.session_state.setdefault("song_input", "")
    st.session_state.setdefault("artist_input", "")
    st.session_state.setdefault("run_search", False)


def main() -> None:
    inject_global_styles()
    init_session_state()

    try:
        recommender = load_recommender()
    except Exception as exc:
        render_hero(None)
        st.error(f"The recommendation engine couldn't load: {exc}")
        st.stop()

    render_hero(recommender)

    # Search & Discovery Studio Card
    with st.container(border=True):
        st.html(
            f'<div class="sm-section-head">'
            f'<span class="sm-icon-box" style="background:linear-gradient(135deg,#06b6d4,#8b5cf6);">{ICONS["headphones"]}</span>'
            f"Start with a song you love"
            f"</div>"
            f'<p style="color:#94a3b8;font-size:0.9rem;margin:0 0 0.75rem 0;">'
            f"Enter a track and artist below, or tap a curated vibe to preview recommendations instantly."
            f"</p>"
        )

        # Quick-pick trending song chips
        chip_cols = st.columns(len(SAMPLE_TRACKS))
        for col, (s_title, s_artist, s_tag, _) in zip(chip_cols, SAMPLE_TRACKS):
            with col:
                st.button(
                    f"🎵 {s_title}",
                    key=f"sample_{s_title}",
                    help=f"{s_title} by {s_artist} ({s_tag})",
                    use_container_width=True,
                    on_click=select_track_callback,
                    args=(s_title, s_artist),
                )

        col1, col2, col3 = st.columns([2.2, 2.0, 1.0])
        with col1:
            song_name = st.text_input(
                "Song title",
                key="song_input",
                placeholder="e.g. Shape of You",
            )
        with col2:
            artist_name = st.text_input(
                "Artist",
                key="artist_input",
                placeholder="e.g. Ed Sheeran",
            )
        with col3:
            count = st.selectbox("Results", [5, 8, 10, 15, 20], index=0)

        recommend_clicked = st.button(
            "✨  Find Matching Tracks  →",
            type="primary",
            use_container_width=True,
        )

        # Smart catalog lookup helper using SongRecommender.find_matches
        with st.expander("🔎 Can't remember the exact spelling? Search the 170k+ track catalog"):
            lookup_query = st.text_input(
                "Type part of a song title",
                key="catalog_lookup_query",
                placeholder="e.g. Blinding, Bohemian, Hotel California...",
            )
            if lookup_query.strip():
                matches = recommender.find_matches(lookup_query, limit=8)
                if not matches:
                    st.caption("No matching titles found yet—try fewer words or another spelling.")
                else:
                    st.caption("Click any match below to fill it in and generate recommendations:")
                    match_cols = st.columns(2)
                    for idx, item in enumerate(matches):
                        clean_artist = format_artists(item["artist"])
                        first_artist = first_artist_name(item["artist"])
                        with match_cols[idx % 2]:
                            st.button(
                                f"▶ {item['song']} — {clean_artist}",
                                key=f"lookup_pick_{idx}_{item['song']}",
                                use_container_width=True,
                                on_click=select_track_callback,
                                args=(item["song"], first_artist),
                            )

    should_run = recommend_clicked or st.session_state.pop("run_search", False)

    if should_run:
        if not song_name.strip() or not artist_name.strip():
            st.warning("Enter both a song title and an artist (or tap one of the quick-pick tracks above).")
        else:
            try:
                with st.spinner("Analyzing audio DNA & genre overlap..."):
                    recommendations = recommender.recommend(song_name, artist_name, n=count)
                    seed_meta = lookup_track_metadata(recommender, song_name, artist_name)

                render_seed_spotlight(seed_meta, song_name, artist_name)

                if recommendations.empty:
                    st.info("No recommendations were found for this song.")
                else:
                    avg_score = recommendations["Hybrid score"].mean() * 100
                    st.html(
                        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;margin:0.5rem 0 0.85rem 0;">'
                        f'<div class="sm-section-head" style="margin:0;">'
                        f'<span class="sm-icon-box" style="background:linear-gradient(135deg,#34d399,#22d3ee);">{ICONS["sparkles"]}</span>'
                        f"Top {len(recommendations)} Sonic Matches"
                        f"</div>"
                        f'<div style="display:flex;gap:0.5rem;align-items:center;">'
                        f'<span class="sm-feat-pill" style="border-color:rgba(52,211,153,0.4);color:#6ee7b7;">Avg Match: {avg_score:.1f}%</span>'
                        f'<span class="sm-feat-pill" style="border-color:rgba(34,211,238,0.35);color:#67e8f9;">Audio 70%</span>'
                        f'<span class="sm-feat-pill" style="border-color:rgba(168,85,247,0.35);color:#e9d5ff;">Genre 30%</span>'
                        f"</div></div>"
                    )

                    for i, row in recommendations.iterrows():
                        rec_meta = lookup_track_metadata(recommender, str(row["Song"]), str(row["Artist"]))
                        render_recommendation_card(i + 1, row, rec_meta)

            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Something went wrong while generating recommendations: {exc}")

    # Visual "How SoundMatch Works" Cards
    st.html(
        f"""
<div class="sm-feature-grid">
    <div class="sm-feature-card" style="border-color:rgba(34,211,238,0.26);">
        <span class="sm-icon-box" style="background:linear-gradient(135deg,#06b6d4,#3b82f6);">{ICONS['wave']}</span>
        <h4>Weighted Audio DNA (70%)</h4>
        <p>Compares 9 normalized Spotify sonic features—prioritizing danceability, energy, tempo, and mood.</p>
    </div>
    <div class="sm-feature-card" style="border-color:rgba(168,85,247,0.26);">
        <span class="sm-icon-box" style="background:linear-gradient(135deg,#8b5cf6,#ec4899);">{ICONS['tag']}</span>
        <h4>Genre Affinity (30%)</h4>
        <p>Blends cosine similarity across 1,500+ artist genre tags so recommendations stay stylistically cohesive.</p>
    </div>
    <div class="sm-feature-card" style="border-color:rgba(52,211,153,0.26);">
        <span class="sm-icon-box" style="background:linear-gradient(135deg,#10b981,#22d3ee);">{ICONS['compass']}</span>
        <h4>Fresh Artist Discovery</h4>
        <p>Automatically excludes the seed artist and caps repeats to surface diverse voices you may not have heard.</p>
    </div>
</div>
"""
    )

    with st.expander("About SoundMatch & Dataset Notes"):
        st.write(
            "SoundMatch combines weighted Spotify audio features with artist-level genre "
            "similarity across a static research catalog of 170,510 tracks. Because genre labels "
            "come from primary artist metadata, some tracks fall back to pure audio similarity. "
            "Match scores reflect mathematical cosine similarity—not a guarantee of personal taste."
        )

    st.html(
        '<div style="text-align:center;color:#64748b;font-size:0.82rem;padding-top:0.8rem;border-top:1px solid rgba(148,163,184,0.14);">'
        "SoundMatch · Hybrid Music Discovery · Built with Python, scikit-learn & Streamlit"
        "</div>"
    )


if __name__ == "__main__":
    main()
