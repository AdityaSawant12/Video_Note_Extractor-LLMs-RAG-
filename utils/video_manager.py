import os
import json
from datetime import datetime

VIDEO_DB = "data/videos/videos.json"

os.makedirs("data/videos", exist_ok=True)


def initialize_database():
    """
    Create videos.json if it doesn't exist.
    """

    if not os.path.exists(VIDEO_DB):

        with open(VIDEO_DB, "w") as f:
            json.dump([], f, indent=4)


def load_videos():

    initialize_database()

    with open(VIDEO_DB, "r") as f:

        return json.load(f)


def save_video(title, video_id, youtube_url):

    videos = load_videos()

    # Avoid duplicates — update in place if video_id already exists
    for v in videos:
        if v["video_id"] == video_id:
            v["title"] = title
            v["youtube_url"] = youtube_url
            v["processed_date"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            with open(VIDEO_DB, "w") as f:
                json.dump(videos, f, indent=4)
            return

    videos.append(
        {
            "title": title,
            "video_id": video_id,
            "youtube_url": youtube_url,
            "processed_date": datetime.now().strftime("%Y-%m-%d %H:%M")
        }
    )

    with open(VIDEO_DB, "w") as f:

        json.dump(videos, f, indent=4)


def get_video_titles():

    videos = load_videos()

    return [video["title"] for video in videos]


def get_video_by_title(title: str) -> dict | None:
    """
    Return the full video record matching the given title, or None.
    """
    videos = load_videos()
    for v in videos:
        if v["title"] == title:
            return v
    return None


def get_video_by_id(video_id: str) -> dict | None:
    """
    Return the full video record matching the given video_id, or None.
    """
    videos = load_videos()
    for v in videos:
        if v["video_id"] == video_id:
            return v
    return None


def video_is_processed(video_id: str) -> bool:
    """
    Return True if a FAISS vector DB already exists for this video_id.
    Checks for data/videos/<video_id>/vector_db/index.faiss.
    """
    index_file = os.path.join(
        "data", "videos", video_id, "vector_db", "index.faiss"
    )
    return os.path.exists(index_file)