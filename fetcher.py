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


def _looks_non_polish_script(text: str) -> bool:
    # odrzuce ewidentne śmieci
    for ch in text:
        code = ord(ch)
        if (
            0x0400 <= code <= 0x052F  # cyrylica
            or 0x0600 <= code <= 0x06FF  # arabski
            or 0x4E00 <= code <= 0x9FFF  # CJK
            or 0x3040 <= code <= 0x30FF  # kana
        ):
            return True
    return False


def search_videos(
    query: str,
    *,
    api_key: str | None = None,
    max_results: int = 5,
    relevance_language: str = "pl",
    region_code: str = "PL",
    filter_comments: bool = False,
    timeout: float = 15.0,
) -> list[dict[str, str]]:
    """wyszukuje filmy po frazie (z preferencją PL i opcjonalnym odfiltrowaniem braku komentarzy)"""
    key = _get_api_key(api_key)
    target = max(1, min(max_results, 15))
    fetch_limit = min(15, target * 2 + 2) if filter_comments else target

    resp = requests.get(
        f"{BASE_URL}/search",
        params={
            "part": "snippet",
            "type": "video",
            "q": query,
            "maxResults": fetch_limit,
            "relevanceLanguage": relevance_language,
            "regionCode": region_code,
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
        if not vid:
            continue

        title = snip.get("title", vid)
        desc = snip.get("description", "")
        if relevance_language == "pl" and (_looks_non_polish_script(title) or _looks_non_polish_script(desc)):
            continue

        if filter_comments:
            check = requests.get(
                f"{BASE_URL}/commentThreads",
                params={
                    "part": "snippet",
                    "videoId": vid,
                    "maxResults": 1,
                    "textFormat": "plainText",
                    "key": key,
                },
                timeout=timeout,
            )
            if check.status_code == 403:
                continue
            if check.ok and not (check.json().get("items") or []):
                continue

        out.append(
            {
                "video_id": vid,
                "title": title,
                "channel": snip.get("channelTitle", ""),
            }
        )
        if len(out) >= target:
            break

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
    safe_order = order if order in {"relevance", "time"} else "relevance"

    while len(items) < max_comments:
        batch_size = min(100, max_comments - len(items))
        params: dict[str, Any] = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": batch_size,
            "order": safe_order,
            "textFormat": "plainText",
            "key": key,
        }
        if page_token:
            params["pageToken"] = page_token

        resp = requests.get(f"{BASE_URL}/commentThreads", params=params, timeout=timeout)
        if resp.status_code == 403 and "commentsDisabled" in resp.text:
            return []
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
