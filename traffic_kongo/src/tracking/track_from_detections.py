from ultralytics import YOLO
import cv2
from .tracker_deepsort import TrackerWrapper

def run_tracked_pipeline(weights, video_path):
    model = YOLO(weights)
    tracker = TrackerWrapper()
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.4)[0]
        dets = []
        for b in results.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0])
            cls = int(b.cls[0])
            dets.append([x1, y1, x2, y2, conf, cls])

        tracks = tracker.update(dets)

        for t in tracks:
            x1, y1, x2, y2 = map(int, t["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'ID {t["track_id"]}', (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        cv2.imshow("tracked", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
