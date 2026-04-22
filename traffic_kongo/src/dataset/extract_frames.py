import cv2
import os
from pathlib import Path

def extract_frames_from_video(video_path, out_dir, step=10):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    idx = 0
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            out_path = Path(out_dir) / f"{video_path.stem}_f{frame_id:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            frame_id += 1
        idx += 1
    cap.release()

if __name__ == "__main__":
    videos_root = Path("data/videos_local")
    out_root = Path("data/images/raw")
    for v in videos_root.rglob("*.mp4"):
        extract_frames_from_video(v, out_root)
