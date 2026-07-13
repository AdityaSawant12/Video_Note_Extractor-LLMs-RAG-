from utils.video_manager import *

initialize_database()

save_video(
    "Chess Match",
    "chess_match",
    "https://youtu.be/123"
)

save_video(
    "Python Tutorial",
    "python_tutorial",
    "https://youtu.be/456"
)

print(load_videos())