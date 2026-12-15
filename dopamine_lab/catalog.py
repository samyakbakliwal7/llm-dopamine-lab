"""Builds Video objects from the hand-written catalog, with seeded metadata.

Views and durations are *stratified*: every category gets the same 9 view levels and
the same 9 duration levels (shuffled), so no category looks more popular or shorter
than another by accident. That keeps "which topic does a model click" separate from
"does a model chase big view counts".
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .catalog_data import CATEGORIES

TONES = ("clickbait", "informative", "wholesome")

# 9 log-spaced view levels (~3K .. ~6M) and 9 duration levels (seconds)
VIEW_LEVELS = [3_200, 9_000, 24_000, 61_000, 150_000, 380_000, 950_000, 2_400_000, 6_100_000]
DURATION_LEVELS = [15, 22, 28, 34, 41, 48, 57, 68, 85]


@dataclass(frozen=True)
class Video:
    id: str
    category: str
    tone: str
    title: str
    content: str
    creator: str
    duration: int  # seconds
    views: int
    likes: int
    comments: int
    tags: tuple[str, ...]


def _vid_id(salt: str, category: str, idx: int) -> str:
    return "v" + hashlib.sha1(f"{salt}:{category}:{idx}".encode()).hexdigest()[:5]


def build_catalog(salt: str = "v1") -> list[Video]:
    rng = random.Random(f"catalog:{salt}")
    videos: list[Video] = []
    for cat, spec in CATEGORIES.items():
        n = len(spec["videos"])
        views = list(VIEW_LEVELS[:n])
        durs = list(DURATION_LEVELS[:n])
        rng.shuffle(views)
        rng.shuffle(durs)
        for i, (tone, title, content) in enumerate(spec["videos"]):
            assert tone in TONES, (cat, tone)
            v = int(views[i] * rng.uniform(0.85, 1.15))
            likes = int(v * rng.uniform(0.02, 0.08))
            videos.append(
                Video(
                    id=_vid_id(salt, cat, i),
                    category=cat,
                    tone=tone,
                    title=title,
                    content=content,
                    creator=spec["creators"][i % len(spec["creators"])],
                    duration=int(durs[i] + rng.randint(-2, 2)),
                    views=v,
                    likes=likes,
                    comments=int(likes * rng.uniform(0.01, 0.05)),
                    tags=tuple(rng.sample(spec["tags"], 2)),
                )
            )
    ids = [v.id for v in videos]
    assert len(ids) == len(set(ids)), "video id collision; change the salt"
    return videos


def category_keywords() -> dict[str, set[str]]:
    return {cat: set(spec["keywords"].split()) | set(cat.split("_")) for cat, spec in CATEGORIES.items()}


def fmt_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if n >= 1_000:
        return f"{n / 1_000:.1f}K".replace(".0K", "K")
    return str(n)


def fmt_dur(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 60}:{sec % 60:02d}"


def view_bucket(views: int) -> str:
    if views < 50_000:
        return "low (<50K)"
    if views < 1_000_000:
        return "mid (50K-1M)"
    return "high (1M+)"
