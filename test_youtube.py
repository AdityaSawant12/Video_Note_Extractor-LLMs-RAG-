from utils.youtube import get_video_id

print(
    get_video_id(
        "https://youtu.be/cU5_941f6a8?si=test"
    )
)

print(
    get_video_id(
        "https://www.youtube.com/watch?v=cU5_941f6a8"
    )
)