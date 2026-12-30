from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from fetcher import CommentItem, YouTubeAPIError, extract_video_id, fetch_comments, search_videos
except ImportError:
    from youtube_fetcher import (
        CommentItem,
        YouTubeAPIError,
        extract_video_id,
        fetch_comments,
        search_videos,
    )

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_MODEL_DIR = os.getenv("MODEL_DIR", "thecookedhan/herbert-polemo-out").strip()

CLASS_META: dict[str, dict[str, str]] = {
    "plus": {"pl": "Pozytywny", "code": "POS", "color": "#00e599"},
    "minus": {"pl": "Negatywny", "code": "NEG", "color": "#ff4d6d"},
    "zero": {"pl": "Neutralny", "code": "NEU", "color": "#38bdf8"},
    "amb": {"pl": "Mieszany", "code": "AMB", "color": "#ffb020"},
}

app = FastAPI(title="JARVIS-Tube API")
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_MODEL_CACHE: dict[str, tuple[Any, Any, torch.device]] = {}


def _is_local_path(value: str) -> bool:
    p = Path(value)
    if p.exists():
        return True
    if value.startswith((".", "/", "\\")) or (len(value) >= 2 and value[1] == ":"):
        return True
    return False


def get_model(model_dir: str) -> tuple[Any, Any, torch.device]:
    source = (model_dir or DEFAULT_MODEL_DIR).strip()
    is_local = _is_local_path(source)
    cache_key = str(Path(source).resolve()) if is_local else source

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if is_local and not Path(cache_key).is_dir():
        raise HTTPException(status_code=400, detail=f"nie znaleziono folderu modelu: {cache_key}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(cache_key)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("allegro/herbert-base-cased")

    try:
        model = AutoModelForSequenceClassification.from_pretrained(cache_key)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"błąd wczytywania modelu: {exc}") from exc

    model.to(device)
    model.eval()
    _MODEL_CACHE[cache_key] = (tokenizer, model, device)
    return tokenizer, model, device


class SearchRequest(BaseModel):
    query: str
    api_key: str = ""
    max_results: int = 5


class AnalyzeRequest(BaseModel):
    source: str
    api_key: str = ""
    model_dir: str = DEFAULT_MODEL_DIR
    max_comments: int = 80
    order: str = "relevance"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/defaults")
def defaults() -> dict[str, str]:
    return {
        "model_dir": DEFAULT_MODEL_DIR,
        "has_env_key": "1" if os.getenv("YOUTUBE_API_KEY", "").strip() else "0",
    }


@app.post("/api/search")
def api_search(req: SearchRequest) -> dict[str, Any]:
    key = (req.api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
    try:
        videos = search_videos(req.query, api_key=key, max_results=req.max_results)
        return {"videos": videos}
    except YouTubeAPIError as exc:
        msg = str(exc)
        status_code = 403 if "403" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest) -> dict[str, Any]:
    key = (req.api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
    video_id = extract_video_id(req.source)
    video_title: str | None = None

    try:
        if not video_id:
            hits = search_videos(req.source, api_key=key, max_results=1)
            if not hits:
                raise HTTPException(status_code=404, detail="nie znaleziono filmu dla podanej frazy :(")
            video_id = hits[0]["video_id"]
            video_title = hits[0]["title"]

        comments: list[CommentItem] = fetch_comments(
            video_id,
            api_key=key,
            max_comments=max(10, min(req.max_comments, 200)),
            order=req.order,
            video_title=video_title,
        )
    except YouTubeAPIError as exc:
        msg = str(exc)
        status_code = 403 if "403" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc

    if not comments:
        return {"video_title": video_title or video_id, "items": []}

    tokenizer, model, device = get_model(req.model_dir)
    id2label = model.config.id2label
    items: list[dict[str, Any]] = []

    batch_size = 16
    for start in range(0, len(comments), batch_size):
        chunk = comments[start : start + batch_size]
        enc = tokenizer(
            [c.text for c in chunk],
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()

        for c, p in zip(chunk, probs):
            idx = int(p.argmax())
            raw_label = str(id2label.get(idx, idx)).lower()
            meta = CLASS_META.get(raw_label, {"pl": raw_label, "code": raw_label.upper(), "color": "#94a3b8"})
            items.append(
                {
                    "video_title": c.video_title,
                    "author": c.author,
                    "likes": c.like_count,
                    "published_at": c.published_at[:10],
                    "label": raw_label,
                    "label_pl": meta["pl"],
                    "code": meta["code"],
                    "color": meta["color"],
                    "confidence": round(float(p[idx]), 3),
                    "text": c.text,
                    "url": c.comment_url,
                }
            )

    return {"video_title": comments[0].video_title, "items": items}
