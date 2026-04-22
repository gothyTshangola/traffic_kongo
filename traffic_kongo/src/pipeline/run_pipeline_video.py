from ultralytics import YOLO
import cv2
from src.tracking.tracker_deepsort import TrackerWrapper
from src.rules import RuleEngine
import uuid
import time

def run_pipeline(weights, rules_path, video_path):
    model = YOLO(weights)
    tracker = TrackerWrapper()
    engine = RuleEngine(rules_path)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp_ms = int((frame_idx / fps) * 1000)

        results = model(frame, conf=0.4)[0]
        dets = []
        for b in results.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0])
            cls = int(b.cls[0])
            dets.append([x1, y1, x2, y2, conf, cls])

        tracks = tracker.update(dets)

        # Exemple simplifié de faits (à enrichir avec stop-line, signal, vitesse…)
        for t in tracks:
            facts = {
                "traffic_signal.state": "red",  # placeholder: à détecter
                "object.crossed_stop_line": False,  # placeholder: à calculer
                "object.speed_kmh": 0.0,  # placeholder: à estimer
                "object.class": "car",    # map class_id -> label
                "object.entry_time": timestamp_ms
            }
            violations = engine.evaluate(facts)
            for v in violations:
                event = {
                    "event_id": f"VIOL-{uuid.uuid4()}",
                    "timestamp": time.time(),
                    "object": {
                        "tracking_id": t["track_id"],
                        "class": facts["object.class"],
                        "confidence": t["conf"]
                    },
                    "violation": {
                        "type": v["name"],
                        "rule_id": v["rule_id"],
                        "severity": v["severity"]
                    }
                }
                print("VIOLATION:", event)

        frame_idx += 1

    cap.release()
