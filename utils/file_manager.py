import os
import re


BASE_FOLDER = "data/videos"


def sanitize_filename(name):

    name = re.sub(r'[\\/*?:"<>|]', "", name)

    return name.strip()


def create_video_folder(video_id):

    folder = os.path.join(
        BASE_FOLDER,
        video_id
    )

    os.makedirs(folder, exist_ok=True)

    return folder


def transcript_path(video_id):

    return os.path.join(
        BASE_FOLDER,
        video_id,
        "transcript.txt"
    )


def notes_path(video_id):

    return os.path.join(
        BASE_FOLDER,
        video_id,
        "notes.txt"
    )


def vector_db_path(video_id):

    return os.path.join(
        BASE_FOLDER,
        video_id
    )


def metadata_path(video_id):

    return os.path.join(
        BASE_FOLDER,
        video_id,
        "metadata.json"
    )