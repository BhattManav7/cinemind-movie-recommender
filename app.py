"""FastAPI application serving CineMind (pure-NumPy serverless runtime for Vercel & local dev)."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml.inference_lite import LiteHybridRecommender
from tmdb_service import fetch_tmdb_live_details, format_image_urls, get_tmdb_api_key

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
FALLBACK_LITE_DIR = Path(r"e:\System_External\resume_sources\cinemind_artifacts\artifacts_lite")

STATE: dict[str, Any] = {
    "engine": None,
    "metrics": {},
}

FEATURED_HERO_IDS = [
    27205,   # Inception
    157336,  # Interstellar
    155,     # The Dark Knight
    324857,  # Spider-Man: Into the Spider-Verse
    438631,  # Dune
    335984,  # Blade Runner 2049
]

TASTE_PRESETS = [
    {
        "id": "scifi_mindbenders",
        "label": "Cerebral Sci-Fi",
        "subtitle": "Inception • Interstellar • The Matrix • Arrival",
        "ratings": {"27205": 5.0, "157336": 5.0, "603": 5.0, "329865": 4.5},
    },
    {
        "id": "dark_crime_noir",
        "label": "Dark Crime & Noir",
        "subtitle": "The Dark Knight • Se7en • Prisoners • Zodiac",
        "ratings": {"155": 5.0, "807": 5.0, "146233": 4.5, "1949": 4.5},
    },
    {
        "id": "animated_worlds",
        "label": "Animated Worlds",
        "subtitle": "Spider-Verse • Spirited Away • Coco • WALL·E",
        "ratings": {"324857": 5.0, "129": 5.0, "354912": 4.5, "10681": 5.0},
    },
    {
        "id": "indian_cinema",
        "label": "Indian Cinema Gems",
        "subtitle": "3 Idiots • Dangal • Taare Zameen Par • Andhadhun",
        "ratings": {"20453": 5.0, "360814": 4.5, "7508": 5.0, "534780": 5.0},
    },
]


def _resolve_lite_dir() -> Path:
    local_lite = BASE_DIR / "artifacts_lite"
    if (local_lite / "catalog_slim.json.gz").exists():
        return local_lite
    if (FALLBACK_LITE_DIR / "catalog_slim.json.gz").exists():
        return FALLBACK_LITE_DIR
    # Offline local fallback: train & export once if missing
    from ml.export_vercel_bundle import export_lite_bundle
    from ml.train_pipeline import run_full_pipeline

    run_full_pipeline()
    return export_lite_bundle()


def _load_engine() -> None:
    if STATE["engine"] is not None:
        return
    lite_dir = _resolve_lite_dir()
    STATE["engine"] = LiteHybridRecommender.load(lite_dir)
    for candidate in (lite_dir / "hybrid_meta.json", BASE_DIR / "metrics_report.json"):
        if candidate.exists():
            STATE["metrics"] = json.loads(candidate.read_text(encoding="utf-8"))
            break


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_engine()
    yield


app = FastAPI(
    title="CineMind Hybrid Movie Recommender API",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SessionRecRequest(BaseModel):
    ratings: dict[str, float] = Field(default_factory=dict)
    n: int = Field(default=16, ge=4, le=40)
    cf_weight: float = Field(default=0.62, ge=0.0, le=1.0)
    cbf_weight: float = Field(default=0.30, ge=0.0, le=1.0)
    include_cold_start: bool = True


def _engine() -> LiteHybridRecommender:
    if STATE["engine"] is None:
        _load_engine()
    return STATE["engine"]


def _decorate_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for idx, raw in enumerate(cards):
        c = format_image_urls(dict(raw))
        h = float(c.get("hybrid_score") or 0.0)
        if h > 0:
            pct = int(round(min(99.0, max(76.0, 78.0 + 21.0 * min(h / 0.96, 1.0) - idx * 0.35))))
            c["match_pct"] = pct
        else:
            wr = float(c.get("weighted_rating") or 6.5)
            c["match_pct"] = int(round(min(98.0, max(72.0, wr * 10.5))))
        out.append(c)
    return out


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
@app.get("/app.py", response_class=HTMLResponse, include_in_schema=False)
@app.get("/api/index.py", response_class=HTMLResponse, include_in_schema=False)
def serve_spa() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    eng = _engine()
    return {
        "status": "ok",
        "runtime": "lite-numpy-serverless",
        "catalog_size": eng.catalog_size,
        "tmdb_api_configured": bool(get_tmdb_api_key()),
        "metrics": STATE.get("metrics", {}),
    }


@app.get("/api/home")
def home_feed() -> dict[str, Any]:
    eng = _engine()

    featured = []
    for mid in FEATURED_HERO_IDS:
        cidx = eng.id_to_cat_idx.get(mid)
        if cidx is not None:
            card = eng.format_card(cidx, hybrid_score=0.95, cf_star=4.8, cbf_sim=0.9)
            featured.append(format_image_urls(card))

    if not featured:
        featured = _decorate_cards(eng.curated_row(min_votes=8000, limit=5))

    rows = [
        {
            "id": "trending_blockbusters",
            "title": "Acclaimed Modern Blockbusters",
            "subtitle": "Bayesian top-weighted cinema since 2010",
            "movies": _decorate_cards(eng.curated_row(min_year=2010, min_votes=6000, limit=18)),
        },
        {
            "id": "scifi_futures",
            "title": "Mind-Bending Sci-Fi & Futures",
            "subtitle": "Alternate realities, space odysseys & cybernetic worlds",
            "movies": _decorate_cards(
                eng.curated_row(genre_terms=("science fiction",), min_votes=3000, limit=18)
            ),
        },
        {
            "id": "crime_noir",
            "title": "Dark Crime, Heists & Neo-Noir",
            "subtitle": "High-stakes investigations and underworld classics",
            "movies": _decorate_cards(eng.curated_row(genre_terms=("crime",), min_votes=3000, limit=18)),
        },
        {
            "id": "thriller_mystery",
            "title": "Edge-of-Your-Seat Thrillers & Mystery",
            "subtitle": "Psychological twists and relentless tension",
            "movies": _decorate_cards(
                eng.curated_row(
                    genre_terms=("mystery", "thriller"), min_year=2000, min_votes=3500, limit=18
                )
            ),
        },
        {
            "id": "animation_gems",
            "title": "Animation & Visual Masterpieces",
            "subtitle": "Iconic storytelling across studios & eras",
            "movies": _decorate_cards(
                eng.curated_row(genre_terms=("animation",), min_votes=2500, limit=18)
            ),
        },
        {
            "id": "indian_cinema",
            "title": "Indian Cinema Standouts",
            "subtitle": "Top-rated Hindi & Indian feature films in the TMDB catalog",
            "movies": _decorate_cards(eng.curated_row(lang="hi", min_votes=180, limit=18)),
        },
    ]

    enriched_presets = []
    for p in TASTE_PRESETS:
        seed_movies = []
        for mid_str, stars in p["ratings"].items():
            cidx = eng.id_to_cat_idx.get(int(mid_str))
            if cidx is not None:
                c = format_image_urls(eng.format_card(cidx))
                seed_movies.append(
                    {
                        "movie_id": c["movie_id"],
                        "title": c["title"],
                        "poster_url": c["poster_url"],
                        "rating": stars,
                    }
                )
        enriched_presets.append({**p, "seed_movies": seed_movies})

    return {
        "featured": featured,
        "presets": enriched_presets,
        "rows": rows,
        "metrics": STATE.get("metrics", {}),
    }


@app.get("/api/search")
def search_movies(
    q: str = Query(default="", max_length=120),
    genre: str = Query(default="", max_length=50),
    limit: int = Query(default=30, ge=1, le=60),
) -> dict[str, Any]:
    eng = _engine()
    cards = eng.search_catalog(query=q, genre=genre, limit=limit)
    return {"query": q, "genre": genre, "count": len(cards), "results": _decorate_cards(cards)}


@app.get("/api/movies/{movie_id}")
def movie_detail(movie_id: int) -> dict[str, Any]:
    eng = _engine()
    cidx = eng.id_to_cat_idx.get(int(movie_id))
    if cidx is None:
        raise HTTPException(status_code=404, detail=f"Movie ID {movie_id} not in catalog")

    base_card = format_image_urls(eng.format_card(cidx))
    live_info = fetch_tmdb_live_details(int(movie_id))

    for key in ("director", "cast", "trailer_youtube_key", "budget", "revenue", "homepage"):
        if key in live_info:
            base_card[key] = live_info[key]
    if not base_card.get("poster_url") and live_info.get("poster_url"):
        base_card["poster_url"] = live_info["poster_url"]
    if not base_card.get("backdrop_url") and live_info.get("backdrop_url"):
        base_card["backdrop_url"] = live_info["backdrop_url"]

    similar_hybrid = _decorate_cards(eng.recommend_similar_hybrid(int(movie_id), n=12))
    for item in similar_hybrid:
        item["shared_features"] = item["genres"][:3]

    return {
        "movie": base_card,
        "similar": similar_hybrid,
    }


@app.post("/api/recommend/session")
def recommend_for_session(payload: SessionRecRequest) -> dict[str, Any]:
    eng = _engine()
    parsed_ratings: dict[int, float] = {}
    rated_details = []

    for mid_str, stars in payload.ratings.items():
        try:
            mid = int(mid_str)
            val = max(0.5, min(5.0, float(stars)))
        except ValueError:
            continue
        if mid in eng.id_to_cat_idx:
            parsed_ratings[mid] = val
            card = format_image_urls(eng.format_card(eng.id_to_cat_idx[mid]))
            rated_details.append(
                {
                    "movie_id": mid,
                    "title": card["title"],
                    "poster_url": card["poster_url"],
                    "rating": val,
                }
            )

    if not parsed_ratings:
        raise HTTPException(status_code=400, detail="Provide at least 1 valid rated movie.")

    recs = eng.recommend_from_session(
        session_ratings=parsed_ratings,
        n=payload.n,
        include_cold_start=payload.include_cold_start,
        cf_weight=payload.cf_weight,
        cbf_weight=payload.cbf_weight,
    )
    return {
        "rated_count": len(parsed_ratings),
        "rated_movies": rated_details,
        "weights_used": {
            "cf_weight": payload.cf_weight,
            "cbf_weight": payload.cbf_weight,
            "include_cold_start": payload.include_cold_start,
        },
        "recommendations": _decorate_cards(recs),
    }


@app.get("/api/recommend/user/{user_id}")
def recommend_for_benchmark_user(
    user_id: int,
    n: int = Query(default=14, ge=4, le=30),
    include_cold_start: bool = True,
) -> dict[str, Any]:
    eng = _engine()
    res = eng.recommend_for_benchmark_user(int(user_id), n=n, include_cold_start=include_cold_start)
    if res is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found (valid: 1..1200)")

    fav_cards = [format_image_urls(dict(f)) for f in res["top_favorites"]]
    return {
        "user_id": user_id,
        "history_size": res["history_size"],
        "top_favorites": fav_cards,
        "recommendations": _decorate_cards(res["recommendations"]),
    }
