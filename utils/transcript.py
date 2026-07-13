from youtube_transcript_api import YouTubeTranscriptApi
import re


def extract_video_id(url):
    """
    Extract the YouTube video ID from different URL formats.
    """
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11})"
    match = re.search(pattern, url)

    if match:
        return match.group(1)

    return None


def get_transcript(url):
    video_id = extract_video_id(url)

    if video_id is None:
        raise Exception("Invalid YouTube URL")

    api = YouTubeTranscriptApi()

    transcript = api.fetch(video_id)

    text = " ".join([snippet.text for snippet in transcript])

    return text