from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any
import requests

BASE_URL = "https://www.googleapis.com/youtube/v3"


@dataclass
class CommentItem:
    video_id: str
    video_title: str
    author: str
    like_count: int
    published_at: str
    text: str
    comment_url: str


class YouTubeAPIError(RuntimeError):
    """błąd komunikacji :/"""


def _get_api_key(api_key: str | None = None) -> str:
    key = (api_key or os.getenv("YOUTUBE_API_KEY") or "").strip()
    if not key:
        raise YouTubeAPIError(
            "brak klucza YOUTUBE_API_KEY :((( ustaw zmienną środowiskową lub wpisz klucz w panelu bocznym."
        )
    return key


def extract_video_id(url_or_id: str) -> str | None:
    """wyciąga 11-znakowe ID filmu z linku yt lub zwraca samo ID"""
    s = (url_or_id or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    patterns = [
        r"(?:v=|/v/|/embed/|/shorts/|youtu\.be/)([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, s)
        if m:
            return m.group(1)
    return None


def search_videos(
    query: str,
    *,
    api_key: str | None = None,
    max_results: int = 5,
    relevance_language: str = "pl",
    timeout: float = 15.0,
) -> list[dict[str, str]]:
    """wyszukuje filmy po frazie"""
    key = _get_api_key(api_key)
    resp = requests.get(
        f"{BASE_URL}/search",
        params={
            "part": "snippet",
            "type": "video",
            "q": query,
            "maxResults": max(1, min(max_results, 15)),
            "relevanceLanguage": relevance_language,
            "key": key,
        },
        timeout=timeout,
    )
    if not resp.ok:
        raise YouTubeAPIError(f"search.list {resp.status_code}: {resp.text[:300]}")

    out: list[dict[str, str]] = []
    for item in resp.json().get("items", []):
        vid = (item.get("id") or {}).get("videoId")
        snip = item.get("snippet") or {}
        if vid:
            out.append(
                {
                    "video_id": vid,
                    "title": snip.get("title", vid),
                    "channel": snip.get("channelTitle", ""),
                }
            )
    return out


def fetch_video_title(
    video_id: str,
    *,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> str:
    """pobiera tytuł filmu"""
    key = _get_api_key(api_key)
    resp = requests.get(
        f"{BASE_URL}/videos",
        params={"part": "snippet", "id": video_id, "key": key},
        timeout=timeout,
    )
    if not resp.ok:
        return video_id
    items = resp.json().get("items", [])
    if not items:
        return video_id
    return (items[0].get("snippet") or {}).get("title", video_id)


def fetch_comments(
    video_id: str,
    *,
    api_key: str | None = None,
    max_comments: int = 80,
    order: str = "relevance",  # "relevance" lub "time"
    video_title: str | None = None,
    timeout: float = 15.0,
) -> list[CommentItem]:
    """pobiera komentarze najwyższego poziomu z wybranego filmu"""
    key = _get_api_key(api_key)
    title = video_title or fetch_video_title(video_id, api_key=key, timeout=timeout)

    items: list[CommentItem] = []
    page_token: str | None = None

    while len(items) < max_comments:
        batch_size = min(100, max_comments - len(items))
        params: dict[str, Any] = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": batch_size,
            "order": order,
            "textFormat": "plainText",
            "key": key,
        }
        if page_token:
            params["pageToken"] = page_token

        resp = requests.get(f"{BASE_URL}/commentThreads", params=params, timeout=timeout)
        if not resp.ok:
            raise YouTubeAPIError(f"commentThreads {resp.status_code}: {resp.text[:350]}")

        data = resp.json()
        for entry in data.get("items", []):
            top = ((entry.get("snippet") or {}).get("topLevelComment") or {})
            cid = top.get("id", "")
            snip = top.get("snippet") or {}
            text = (snip.get("textDisplay") or snip.get("textOriginal") or "").strip()
            if not text:
                continue
            items.append(
                CommentItem(
                    video_id=video_id,
                    video_title=title,
                    author=snip.get("authorDisplayName", "Anonim"),
                    like_count=int(snip.get("likeCount", 0)),
                    published_at=snip.get("publishedAt", ""),
                    text=text,
                    comment_url=f"https://www.youtube.com/watch?v={video_id}&lc={cid}",
                )
            )
            if len(items) >= max_comments:
                break

        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return items