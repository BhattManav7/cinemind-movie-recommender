"""Live TMDB v3 API enrichment client (trailers, cast, director, HD artwork) with LRU caching."""
from __future__ import annotations

import os
import ssl
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

TMDB_IMAGE_W500 = "https://image.tmdb.org/t/p/w500"
TMDB_IMAGE_ORIGINAL = "https://image.tmdb.org/t/p/original"
TMDB_PROFILE_W185 = "https://image.tmdb.org/t/p/w185"
TMDB_API_BASE = "https://api.themoviedb.org/3"


def get_tmdb_api_key() -> str:
    return os.getenv("TMDB_API_KEY", "").strip()


def format_image_urls(card: dict[str, Any]) -> dict[str, Any]:
    """Attach full CDN URLs for poster and backdrop paths."""
    poster_path = card.get("poster_path") or ""
    backdrop_path = card.get("backdrop_path") or ""
    card["poster_url"] = f"{TMDB_IMAGE_W500}{poster_path}" if poster_path.startswith("/") else ""
    card["backdrop_url"] = (
        f"{TMDB_IMAGE_ORIGINAL}{backdrop_path}"
        if backdrop_path.startswith("/")
        else card["poster_url"]
    )
    return card


@lru_cache(maxsize=512)
def fetch_tmdb_live_details(movie_id: int) -> dict[str, Any]:
    """
    Fetch live cast, director, YouTube trailer, and fresh artwork from TMDB v3 API.
    Gracefully degrades to empty dict if offline or rate-limited so the app never crashes.
    """
    api_key = get_tmdb_api_key()
    if not api_key:
        return {}

    url = f"{TMDB_API_BASE}/movie/{int(movie_id)}"
    params = {
        "api_key": api_key,
        "append_to_response": "videos,credits",
        "language": "en-US",
    }

    data: dict[str, Any] | None = None
    for verify_ssl in (True, False):
        try:
            with httpx.Client(timeout=3.5, verify=verify_ssl) as client:
                resp = client.get(url, params=params)
                if resp.status_code == 200:
                    data = resp.json()
                    break
                if resp.status_code in (401, 404):
                    return {}
        except httpx.ConnectError as exc:
            if "SSL" not in str(exc) and "certificate" not in str(exc).lower():
                break
        except (httpx.HTTPError, ssl.SSLError):
            continue

    if not data:
        return {}

    # Extract official YouTube Trailer (or Teaser fallback)
    videos = (data.get("videos") or {}).get("results") or []
    yt_videos = [v for v in videos if v.get("site") == "YouTube" and v.get("key")]
    trailer_key = ""
    for pref_type in ("Trailer", "Teaser", "Clip"):
        match = next((v for v in yt_videos if v.get("type") == pref_type), None)
        if match:
            trailer_key = str(match["key"])
            break
    if not trailer_key and yt_videos:
        trailer_key = str(yt_videos[0]["key"])

    # Extract top 8 cast members & director
    credits = data.get("credits") or {}
    raw_cast = credits.get("cast") or []
    cast = []
    for member in raw_cast[:8]:
        prof = member.get("profile_path") or ""
        cast.append(
            {
                "name": member.get("name", ""),
                "character": member.get("character", ""),
                "profile_url": f"{TMDB_PROFILE_W185}{prof}" if prof.startswith("/") else "",
            }
        )

    crew = credits.get("crew") or []
    directors = [c.get("name") for c in crew if c.get("job") == "Director" and c.get("name")]

    result: dict[str, Any] = {
        "director": ", ".join(directors[:2]),
        "cast": cast,
        "trailer_youtube_key": trailer_key,
        "budget": int(data.get("budget") or 0),
        "revenue": int(data.get("revenue") or 0),
        "homepage": str(data.get("homepage") or ""),
    }
    if data.get("poster_path"):
        result["poster_url"] = f"{TMDB_IMAGE_W500}{data['poster_path']}"
    if data.get("backdrop_path"):
        result["backdrop_url"] = f"{TMDB_IMAGE_ORIGINAL}{data['backdrop_path']}"
    return result
